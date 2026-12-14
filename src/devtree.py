# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The tree of the far pass on a CUDA device: the steps up, across and
down of ``mlfmm.Operator._far_sorted`` done with CuPy, between the two
leaf steps, which stay on the host with the patterns they read.

A third implementation of those steps, held like the compiled kernels
(src/matvec.f90) to the NumPy code in mlfmm.py
(``validation/validate_devtree.py``). It is used through
:class:`mlfmm._Compiled`, which keeps the leaf steps, and whatever part
of the tree does not go to the device, with the kernels.

What goes to the device (:class:`Tree`)
---------------------------------------
The level arrays of the tree are small beside the leaf patterns and the
near matrix: what every box radiates and what it receives, on its
level's rule. The device takes them from a level ``first`` up, with the
translators, pair lists, shifts and matrices of those levels, and works
in them from one product to the next:

``first = -1``
    everything between the leaf steps: the boxes' patterns on the STORED
    rule cross to the device, are lifted to the leaf rule there, and what
    the leaf boxes received comes back on the stored rule;
``first = l >= 0``
    the host does the steps below level ``l`` with the kernels, the
    patterns of level ``l`` cross, and what level ``l`` received comes
    back.

``first`` is the lowest that fits the memory the device may use
(:func:`backend.budget`: ``GLINT_GPU_MEM`` megabytes, or six tenths of
what is free): the levels shrink going up, so with little memory the
upper levels still go. The steps up and down need room to work in,
which is one array (the arena) sized to what is left, and they go
through it in batches of boxes if a level does not fit at once (in
sixteen at most: with less room than that the level stays on the host).

The steps
---------
across  One kernel: a thread for each direction of each box sums over
        the box's far pairs, both components at once.
up      By parity, as the compiled kernels do (``Resampler.tables``),
        with the two matrix steps given to the device's BLAS as two
        products of one matrix each, for each parity. A kernel before
        them takes the two halves of every ring to their sum and their
        difference, real and imaginary parts apart, laid out with the
        rings outermost and the samples round a ring innermost, which
        is the one layout both products can take without anything
        being turned over between them: the matrix in phi multiplies
        from the right and the matrix in theta from the left. A kernel
        after them puts the parities together, shifts to the parent's
        centre and sums a parent's children.
down    The transpose, the same four parts in reverse.

The rings are not taken in mirrored pairs here: on a device the passes
over memory cost more than the arithmetic.
"""
import time

import numpy as np

import backend

_SOURCE = r'''
typedef REAL T;

// recv[b] = sum over the pairs p of box b of trans[vec[p]] * pats[src[p]],
// direction by direction: a thread for each (box, direction), the two
// components together
extern "C" __global__ void translate(
        const long long nb, const long long kk, const T* trans,
        const long long* first, const int* src, const int* vec,
        const T* pin, T* pout)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= nb * kk) return;
    const long long b = at / kk, k = at - b * kk;
    T a0r = 0, a0i = 0, a1r = 0, a1i = 0;
    for (long long p = first[b]; p < first[b + 1]; ++p) {
        const T* t = trans + 2 * ((long long)vec[p] * kk + k);
        const T* x = pin + 2 * ((long long)src[p] * 2 * kk + k);
        const T tr = t[0], ti = t[1];
        T xr = x[0], xi = x[1];
        a0r += tr * xr - ti * xi;
        a0i += tr * xi + ti * xr;
        xr = x[2 * kk];
        xi = x[2 * kk + 1];
        a1r += tr * xr - ti * xi;
        a1i += tr * xi + ti * xr;
    }
    T* y = pout + 2 * (b * 2 * kk + k);
    y[0] = a0r;
    y[1] = a0i;
    y[2 * kk] = a1r;
    y[2 * kk + 1] = a1i;
}

// The two parities of the children child[k0 : k0 + nbat]:
// s[par][i][n][cmp][re/im][j], the sum (par 0) and the difference of the
// two halves of ring i of pin[child][cmp][i][0 : 2 ts]
extern "C" __global__ void split_up(
        const long long nbat, const long long k0, const long long ts,
        const int* child, const T* pin, T* s)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= ts * nbat * 2 * ts) return;
    const long long j = at % ts;
    long long r = at / ts;
    const long long cmp = r % 2;
    r /= 2;
    const long long n = r % nbat, i = r / nbat;
    const long long c = child[k0 + n];
    const T* x = pin + 2 * (((c * 2 + cmp) * ts + i) * 2 * ts + j);
    const T ar = x[0], ai = x[1], br = x[2 * ts], bi = x[2 * ts + 1];
    const long long block = ts * nbat * 4 * ts;
    const long long q = ((i * nbat + n) * 2 + cmp) * 2 * ts + j;
    s[q] = ar + br;
    s[q + ts] = ai + bi;
    s[block + q] = ar - br;
    s[block + q + ts] = ai - bi;
}

// pout[o][cmp][a][0 : 2 td] for the parents o0 : o0 + nobat: the sum over
// the children k in cstart[o] : cstart[o + 1] of the two parities
// h[par][a][k - k0][cmp][re/im][b] put together, times the shift of the
// child's octant if shifted
extern "C" __global__ void join_up(
        const long long o0, const long long nobat, const long long k0,
        const long long nbat, const long long td, const int shifted,
        const long long* cstart, const int* child, const unsigned char* oct,
        const T* sh, const T* h, T* pout)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= nobat * 2 * td * td) return;
    const long long b = at % td;
    long long r = at / td;
    const long long a = r % td;
    r /= td;
    const long long cmp = r % 2, o = o0 + r / 2;
    const long long block = td * nbat * 4 * td;
    T s1r = 0, s1i = 0, s2r = 0, s2i = 0;
    for (long long k = cstart[o]; k < cstart[o + 1]; ++k) {
        const long long q = ((a * nbat + (k - k0)) * 2 + cmp) * 2 * td + b;
        const T er = h[q], ei = h[q + td];
        const T dr = h[block + q], di = h[block + q + td];
        const T ur = er + dr, ui = ei + di, vr = er - dr, vi = ei - di;
        if (shifted) {
            const T* w = sh + 2 * (((long long)oct[child[k]] * td + a)
                                   * 2 * td + b);
            T wr = w[0], wi = w[1];
            s1r += wr * ur - wi * ui;
            s1i += wr * ui + wi * ur;
            wr = w[2 * td];
            wi = w[2 * td + 1];
            s2r += wr * vr - wi * vi;
            s2i += wr * vi + wi * vr;
        } else {
            s1r += ur;
            s1i += ui;
            s2r += vr;
            s2i += vi;
        }
    }
    T* y = pout + 2 * (((o * 2 + cmp) * td + a) * 2 * td + b);
    y[0] = s1r;
    y[1] = s1i;
    y[2 * td] = s2r;
    y[2 * td + 1] = s2i;
}

// The two parities of what the children c0 : c0 + nbat are sent by their
// parents: t[par][a][n][cmp][re/im][b], from pin[parent[c]][cmp][a] times
// the conjugate of the shift of the child's octant if shifted
extern "C" __global__ void split_down(
        const long long c0, const long long nbat, const long long td,
        const int shifted, const int* parent, const unsigned char* oct,
        const T* sh, const T* pin, T* t)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= td * nbat * 2 * td) return;
    const long long b = at % td;
    long long r = at / td;
    const long long cmp = r % 2;
    r /= 2;
    const long long n = r % nbat, a = r / nbat;
    const long long c = c0 + n, o = parent[c];
    const T* x = pin + 2 * (((o * 2 + cmp) * td + a) * 2 * td + b);
    T ar = x[0], ai = x[1], br = x[2 * td], bi = x[2 * td + 1];
    if (shifted) {
        const T* w = sh + 2 * (((long long)oct[c] * td + a) * 2 * td + b);
        T wr = w[0], wi = w[1];
        T pr = wr * ar + wi * ai, pi = wr * ai - wi * ar;
        ar = pr;
        ai = pi;
        wr = w[2 * td];
        wi = w[2 * td + 1];
        pr = wr * br + wi * bi;
        pi = wr * bi - wi * br;
        br = pr;
        bi = pi;
    }
    const long long block = td * nbat * 4 * td;
    const long long q = ((a * nbat + n) * 2 + cmp) * 2 * td + b;
    t[q] = ar + br;
    t[q + td] = ai + bi;
    t[block + q] = ar - br;
    t[block + q + td] = ai - bi;
}

// pout[c0 + n][cmp][i][0 : 2 ts], added to or set: the two parities
// y[par][i][n][cmp][re/im][j] put together
extern "C" __global__ void join_down(
        const long long c0, const long long nbat, const long long ts,
        const int accumulate, const T* y, T* pout)
{
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= nbat * 2 * ts * ts) return;
    const long long j = at % ts;
    long long r = at / ts;
    const long long i = r % ts;
    r /= ts;
    const long long cmp = r % 2, n = r / 2;
    const long long block = ts * nbat * 4 * ts;
    const long long q = ((i * nbat + n) * 2 + cmp) * 2 * ts + j;
    const T er = y[q], ei = y[q + ts];
    const T dr = y[block + q], di = y[block + q + ts];
    T* z = pout + 2 * ((((c0 + n) * 2 + cmp) * ts + i) * 2 * ts + j);
    if (accumulate) {
        z[0] += er + dr;
        z[1] += ei + di;
        z[2 * ts] += er - dr;
        z[2 * ts + 1] += ei - di;
    } else {
        z[0] = er + dr;
        z[1] = ei + di;
        z[2 * ts] = er - dr;
        z[2 * ts + 1] = ei - di;
    }
}
'''

_BLOCK = 256                    # threads to a block
_modules = {}


def _kernels(xp, ctype):
    """The device kernels compiled for the precision of ``ctype``."""
    real = 'float' if np.dtype(ctype) == np.complex64 else 'double'
    if real not in _modules:
        mod = xp.RawModule(code=_SOURCE.replace('REAL', real))
        _modules[real] = {name: mod.get_function(name) for name in (
            'translate', 'split_up', 'join_up', 'split_down', 'join_down')}
    return _modules[real]


def _launch(kern, total, args):
    kern((int((total + _BLOCK - 1) // _BLOCK),), (_BLOCK,), args)


def step_reals(ts, td):
    """Reals of the arena a step between rules of ``ts`` and ``td`` rings
    needs for each child box: the two parities before, between and after
    the two products, of which the first and the last share their room."""
    return 8 * (max(ts, td) ** 2 + ts * td)


class Steps(object):
    """The steps of the tree for arrays that are on the device, in the
    precision of ``ctype``. ``arena`` is a real array they work in; a
    step takes as many boxes at a time as fit in it."""

    def __init__(self, xp, ctype, arena):
        self.xp, self.ctype = xp, np.dtype(ctype)
        self.real = np.dtype(np.float32 if self.ctype == np.complex64
                             else np.float64)
        self.kern = _kernels(xp, ctype)
        self.arena = arena

    def translate(self, trans, first, src, vec, pin, pout):
        """``pout[d] = sum of trans[vec[p]] * pin[src[p]]`` over ``p`` in
        ``first[d]:first[d + 1]``; ``trans`` is ``(translators, K)``."""
        nb, kk = len(pin), pin[0, 0].size
        if len(src) == 0:
            pout[...] = 0
            return
        _launch(self.kern['translate'], nb * kk,
                (np.int64(nb), np.int64(kk), trans, first, src, vec, pin,
                 pout))

    def _rooms(self, ts, td, nbat):
        """The arena cut for ``nbat`` children: the room of the child's
        rule and of the parent's (they share), and the room between."""
        big = 8 * max(ts, td) ** 2 * nbat
        mid = 8 * ts * td * nbat
        a = self.arena
        return (a[:8 * ts * ts * nbat].reshape(2, ts * nbat * 4, ts),
                a[big:big + mid].reshape(2, ts * nbat * 4 * td),
                a[:8 * td * td * nbat].reshape(2, td, nbat * 4 * td))

    def most(self, ts, td):
        """How many children of a step fit in the arena at once."""
        return int(self.arena.size // step_reals(ts, td))

    def up(self, tables, cstart, host_cstart, child, octant, shift, pin,
           pout):
        """``pout[o]`` is the sum over the boxes ``c`` in
        ``child[cstart[o]:cstart[o + 1]]`` of ``pin[c]`` resampled by
        ``tables`` (``(ts, td, mt, az)`` with the matrices on the
        device) and multiplied by ``shift[octant[c]]`` (``shift=None``:
        by nothing). ``host_cstart`` is ``cstart`` on the host."""
        xp = self.xp
        ts, td, mt, az = tables
        most, nbp = self.most(ts, td), len(pout)
        o0 = 0
        while o0 < nbp:
            k0 = int(host_cstart[o0])
            o1 = int(np.searchsorted(host_cstart, k0 + most, 'right')) - 1
            o1 = min(max(o1, o0 + 1), nbp)
            nbat = int(host_cstart[o1]) - k0
            if nbat > most:
                raise MemoryError('the arena does not hold one parent')
            if nbat:
                s, p, h = self._rooms(ts, td, nbat)
                _launch(self.kern['split_up'], ts * nbat * 2 * ts,
                        (np.int64(nbat), np.int64(k0), np.int64(ts), child,
                         pin, s))
                for par in (0, 1):                  # phi
                    xp.matmul(s[par], az[par],
                              out=p[par].reshape(ts * nbat * 4, td))
                for par in (0, 1):                  # theta
                    xp.matmul(mt[par].T, p[par].reshape(ts, nbat * 4 * td),
                              out=h[par])
            else:
                h = self.arena
            _launch(self.kern['join_up'], (o1 - o0) * 2 * td * td,
                    (np.int64(o0), np.int64(o1 - o0), np.int64(k0),
                     np.int64(max(nbat, 1)), np.int64(td),
                     np.int32(shift is not None), cstart, child, octant,
                     pout if shift is None else shift, h, pout))
            o0 = o1

    def down(self, tables, parent, octant, shift, accumulate, pin, pout):
        """The transpose of :meth:`up`: ``pin[parent[c]]`` times
        ``conj(shift[octant[c]])``, taken back down, is added to
        ``pout[c]`` (``accumulate``) or put there."""
        xp = self.xp
        ts, td, mt, az = tables
        most, nbc = self.most(ts, td), len(pout)
        if most < 1:
            raise MemoryError('the arena does not hold one box')
        for c0 in range(0, nbc, most):
            nbat = min(most, nbc - c0)
            y, q, t = self._rooms(ts, td, nbat)
            _launch(self.kern['split_down'], td * nbat * 2 * td,
                    (np.int64(c0), np.int64(nbat), np.int64(td),
                     np.int32(shift is not None), parent, octant,
                     pin if shift is None else shift, pin, t))
            for par in (0, 1):                      # theta
                xp.matmul(mt[par], t[par],
                          out=q[par].reshape(ts, nbat * 4 * td))
            for par in (0, 1):                      # phi
                xp.matmul(q[par].reshape(ts * nbat * 4, td), az[par].T,
                          out=y[par])
            _launch(self.kern['join_down'], nbat * 2 * ts * ts,
                    (np.int64(c0), np.int64(nbat), np.int64(ts),
                     np.int32(bool(accumulate)), y, pout))


class Tree(object):
    """The part of one operator's tree that is on the device: the level
    arrays from level ``first`` up, the tables their steps need, and the
    arena the steps work in. See the module docstring for what ``first``
    means; ``first == levels`` says that nothing fits and nothing was
    put there.

    ``work`` is the operator's :class:`mlfmm._Compiled`, whose host
    arrays this exchanges with the device: the one that crosses to it
    and the one that comes back are replaced there by page-locked ones,
    which cross twice as fast. ``megabytes`` is the memory the device
    may be asked for (default: :func:`backend.budget`); ``first``
    overrides the choice of level.

    ``stats`` records what was decided: the device's ``name``,
    ``first``, the ``bytes`` put there with the ``arena`` among them,
    and the ``budget``. ``seconds`` adds up where the device's time
    went: ``send``, ``up``, ``across``, ``down`` and ``fetch``.
    """

    def __init__(self, xp, work, op, megabytes=None, first=None):
        self.xp, self.nlev = xp, work.nlev
        nlev, ctype, rtype = work.nlev, op.ctype, op.rtype
        rbytes = np.dtype(rtype).itemsize
        lowest = -1 if work.lift is not None else 0
        budget = backend.budget(xp, megabytes)
        tables = {lev: op.resample[lev].tables() for lev in range(nlev - 1)}
        if work.lift is not None:
            tables[-1] = work.lift[0]

        def fixed(f):
            """Bytes of the levels from ``f`` up and their tables."""
            total = 0
            if f < 0:
                nb0 = len(work.summed)
                total += 2 * work.summed.nbytes + 8 * (nb0 + 1) + 5 * nb0
            for lev in range(max(f, 0), nlev):
                trans, pfirst, src, _ = work.across[lev]
                total += (2 * work.pats[lev].nbytes + trans.nbytes
                          + pfirst.nbytes + 8 * len(src))
                if lev + 1 < nlev:
                    total += (work.between[lev][5].nbytes
                              + 8 * (len(work.pats[lev + 1]) + 1)
                              + 9 * len(work.pats[lev]))
            return total

        def rooms(f):
            """Bytes of an arena that takes every step from ``f`` at
            once, and of the least that will do: a sixteenth of that,
            and a parent's eight children at any step."""
            full = least = 0
            for lev in range(f, nlev - 1):
                per = step_reals(tables[lev][0], tables[lev][1]) * rbytes
                boxes = len(work.summed if lev < 0 else work.pats[lev])
                full = max(full, per * boxes)
                least = max(least, per * min(boxes, 8))
            return full, max(least, full // 16)

        if first is None:
            first = nlev
            for f in range(lowest, nlev):
                if fixed(f) + rooms(f)[1] <= budget:
                    first = f
                    break
        self.first = first
        self.stats = {'name': backend.name(xp), 'first': first, 'bytes': 0,
                      'arena': 0, 'budget': budget}
        self.seconds = dict.fromkeys(
            ('send', 'up', 'across', 'down', 'fetch'), 0.0)
        if first >= nlev:
            return
        full, least = rooms(first)
        arena = min(full, max(budget - fixed(first), least))
        self.steps = Steps(xp, ctype, xp.empty(arena // rbytes, dtype=rtype))
        lo = max(first, 0)

        def i4(a):
            return xp.asarray(np.ascontiguousarray(a, dtype=np.int32))

        def table(lev):
            ts, td, mt, az = tables[lev]
            return ts, td, xp.asarray(mt), xp.asarray(az)

        self.pats = {lev: xp.empty(work.pats[lev].shape, dtype=ctype)
                     for lev in range(lo, nlev)}
        self.recv = {lev: xp.empty(work.pats[lev].shape, dtype=ctype)
                     for lev in range(lo, nlev)}
        self.across = {}
        for lev in range(lo, nlev):
            trans, pfirst, src, vec = work.across[lev]
            self.across[lev] = (xp.asarray(trans), xp.asarray(pfirst),
                                i4(src), i4(vec))
        self.between = {}
        for lev in range(lo, nlev - 1):
            _, cstart, by, pos, par, sh = work.between[lev]
            self.between[lev] = (
                table(lev), xp.asarray(cstart), cstart, i4(by),
                xp.asarray(np.ascontiguousarray(pos, dtype=np.uint8)),
                i4(par), xp.asarray(sh))
        if first < 0:
            _, cstart, same, zero = work.lift
            self.lift = (table(-1), xp.asarray(cstart), cstart, i4(same),
                         xp.asarray(np.ascontiguousarray(zero,
                                                         dtype=np.uint8)))
            self.summed = xp.empty(work.summed.shape, dtype=ctype)
            self.given = xp.empty(work.summed.shape, dtype=ctype)
            work.summed = self._locked(work.summed)
            work.given = self._locked(work.given)
        else:
            work.pats[first] = self._locked(work.pats[first])
            work.recv[first] = self._locked(work.recv[first])
        self.stats['arena'] = int(self.steps.arena.nbytes)
        self.stats['bytes'] = int(fixed(first) + self.steps.arena.nbytes)

    @staticmethod
    def _locked(a):
        """An array like ``a`` in page-locked memory, or ``a`` itself if
        that is not to be had."""
        try:
            import cupyx
            return cupyx.empty_pinned(a.shape, dtype=a.dtype)
        except Exception:
            return a

    def _clock(self, name, t0):
        self.xp.cuda.Stream.null.synchronize()
        t1 = time.perf_counter()
        self.seconds[name] += t1 - t0
        return t1

    def up(self, work):
        """Take what the host has for level ``first`` (the boxes'
        patterns on the stored rule if that is -1) and go up the tree
        from it."""
        t = time.perf_counter()
        first = self.first
        if first < 0:
            self.summed.set(work.summed)
        else:
            self.pats[first].set(work.pats[first])
        t = self._clock('send', t)
        if first < 0:
            tables, cstart, host_cstart, same, zero = self.lift
            self.steps.up(tables, cstart, host_cstart, same, zero, None,
                          self.summed, self.pats[0])
        for lev in range(max(first, 0), self.nlev - 1):
            tables, cstart, host_cstart, child, octant, _, sh = \
                self.between[lev]
            self.steps.up(tables, cstart, host_cstart, child, octant, sh,
                          self.pats[lev], self.pats[lev + 1])
        self._clock('up', t)

    def translate(self):
        """The step across, on every level that is here."""
        t = time.perf_counter()
        for lev in range(max(self.first, 0), self.nlev):
            trans, pfirst, src, vec = self.across[lev]
            self.steps.translate(trans, pfirst, src, vec, self.pats[lev],
                                 self.recv[lev])
        self._clock('across', t)

    def down(self, work):
        """Come down the tree to level ``first`` and give the host what
        that level received (on the stored rule if it is -1)."""
        t = time.perf_counter()
        first = self.first
        for lev in range(self.nlev - 2, max(first, 0) - 1, -1):
            tables, _, _, _, octant, parent, sh = self.between[lev]
            self.steps.down(tables, parent, octant, sh, True,
                            self.recv[lev + 1], self.recv[lev])
        if first < 0:
            tables, _, _, same, zero = self.lift
            self.steps.down(tables, same, zero, None, False, self.recv[0],
                            self.given)
        t = self._clock('down', t)
        if first < 0:
            self.given.get(out=work.given)
        else:
            self.recv[first].get(out=work.recv[first])
        self._clock('fetch', t)
