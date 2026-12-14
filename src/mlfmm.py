# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The multilevel fast multipole operator: the EFIE matrix, or the
matrix of a :class:`formulation.Formulation` with CFIE rows, applied to a
vector without being formed.

    Z x = Z_near x + far(x)

The RWG functions are put in cubic boxes by the midpoint of their edge:
leaf boxes of side ``leaf`` at level 0, and above them boxes of twice the
side at every level. Two functions whose leaf boxes touch (the same box
or one of its 26 neighbours) are NEAR, and their entry is the oracle's,
kept in a sparse matrix (:func:`near_matrix`). Every other pair is FAR
and is reached through radiation patterns (:mod:`planewave`), at the
coarsest level where the two boxes holding them are not neighbours:

    up      a leaf box's pattern is the sum of its functions' patterns;
            a parent's is the sum of its children's, each resampled to
            the parent's finer rule and shifted to the parent's centre
    across  a box receives, through one translator for each offset, the
            patterns of the boxes that are not its neighbours but whose
            parents are its parent's neighbours (at most 189)
    down    what a parent received is shifted to each child's centre,
            taken back to the child's coarser rule (the transpose of the
            resampling) and added to what the child received itself
    in      each function tests what its leaf box received

Resampling is the exact scheme of :func:`planewave.interpolation`, done
here with an FFT in phi and one small matrix in theta for each parity of
the azimuthal mode (:class:`Resampler`); local interpolation is not
accurate enough (``studies/interpolation_error.py``). The kernels do the
same without an FFT at the lower levels and with one of their own at the
upper ones (``FFT_ORDER``).

A row can be a CFIE row (``formulation=``): its function then receives
with the combined pattern of :func:`planewave.cfie_receive`, kept beside
its radiation pattern, and its near entries are the oracle's CFIE
entries. Nothing between the leaves changes. Such a matrix is not
symmetric.

Everything is held in box order (functions sorted by leaf box); the
public methods take and return vectors in the basis's own order.

The far pass and the product with the near matrix are done by the
compiled kernels where they have been built (:mod:`kernels`,
src/matvec.f90: every core, and no temporaries the size of a level), and
by the NumPy code here where they have not. The NumPy code is the
reference; ``validation/validate_matvec.py`` holds the kernels to it.
With the kernels, the steps up, across and down can be done on a CUDA
device, between the two leaf steps (:mod:`devtree`,
``Operator(device_tree=)``; ``validation/validate_devtree.py``).

:meth:`Operator.solve` is the solver: GMRES on this operator, with the
near inverse of :mod:`precond` as its preconditioner unless told
otherwise (ruled 2026-12-11, docs/prototype_plan.md).
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft as sfft
from scipy import sparse

import backend
import dense
import devtree
import kernels
import krylov
import planewave as pw
import precond
import quadrature as quad
import threads
from dense import ETA0

_SHIFT = 21                      # bits per coordinate in a box key

# The GMRES cycle Operator.solve uses unless told otherwise. A cycle of 50
# keeps 51 vectors (0.8 kB an unknown, where the operator and its
# preconditioner hold 6.4 to 8.8). Against full GMRES it costs up to 14 %
# more iterations on open bodies with the near inverse and a quarter more
# on a sphere on the EFIE; cycles of 30 and under cost that sphere much
# more, and one of 10 stalls on it (studies/restart.py).
RESTART = 50

# The order from which a level's patterns are resampled to the next
# level's, and back, with an FFT round the rings (``glint_fft_up_*``,
# src/matvec.f90), where the lower levels are resampled by parity with
# none. The levels such a step is between get rings of a length the FFT
# is fast for (``smooth_order``), which costs the step across those
# levels a few percent. Measured (studies/blocks.py, twelve threads,
# against the parity kernels with their matrix steps in blocks): by FFT a
# step from order 57 takes 2.6 to 2.9 times as long, from 80 1.6 to 2
# times, from 90 1.3 to 1.7 times; from 104 the two are level (0.8 to
# 1.1); from 118 the FFT is 1.1 to 1.4 times faster, from 196 1.6 to 1.9
# times, from 375 2.3 to 4.8 times. On one thread the two are within a
# quarter of each other from order 57 to 118.
FFT_ORDER = 104

# The integration rules of the near matrix where none are given (ruled
# 2026-12-11). The oracle's own (``dense.Rules()``) are accurate first:
# 10 points a direction in the corner rules of touching triangles, degree
# 8 in the near and inner rules, a near zone of twice the radius sum.
# These leave the near matrix 2e-5 from the oracle's, a twentieth of what
# the far field already makes, on plain meshes and on meshes graded down
# to lambda/150 alike: the iteration counts do not change and the returns
# move by 0.0001 dB. They halve the setup on a plain mesh.
NEAR_RULES = dense.Rules(touch=6, near=6, inner=6, near_factor=1.5)


def _key(c):
    return (c[:, 0] << (2 * _SHIFT)) | (c[:, 1] << _SHIFT) | c[:, 2]


class Tree(object):
    """Boxes over a set of points.

    Level 0 is the leaves, of side ``leaf``; level ``l`` has side
    ``leaf * 2**l``. Only the levels that translate are kept.

    Attributes
    ----------
    levels : number of levels with any far pair (0 if every leaf box
        touches every other).
    side : side of the boxes at each level.
    boxes : per level, ``(B, 3)`` integer box coordinates, sorted.
    parent : per level but the top, ``(B,)`` index of each box's parent.
    far : per level, ``(dest, src, vec)``: box ``dest`` receives from box
        ``src`` through translator ``vec`` of ``offsets[level]``; sorted
        by ``vec`` with ``far_start`` marking each one's run.
    offsets : per level, ``(nv, 3)`` box offsets ``dest - src`` in use.
    box : ``(n,)`` the leaf box of each point; ``order`` sorts the points
        by box and ``start`` (``B0 + 1``) marks each box's run.
    near : ``(a, b)`` every ordered pair of leaf boxes that touch,
        ``a == b`` included, sorted by ``a`` then ``b``.
    """

    def __init__(self, points, leaf):
        points = np.asarray(points, dtype=np.float64)
        self.leaf = float(leaf)
        self.origin = points.min(axis=0) - 1e-6 * self.leaf
        ijk = np.floor((points - self.origin) / self.leaf).astype(np.int64)
        depth = int(np.ceil(np.log2(ijk.max() + 1))) if ijk.max() > 0 else 0
        if depth >= _SHIFT:
            raise ValueError('too many leaf boxes along one axis')
        self.depth = depth
        self.side, self.boxes, self.parent = [], [], []
        self.far, self.far_start, self.offsets = [], [], []
        inv_prev = None
        for lev in range(max(depth - 1, 1)):
            uniq, inv = np.unique(ijk >> lev, axis=0, return_inverse=True)
            inv = inv.ravel()
            if lev == 0:
                self.box = inv
            else:
                par = np.empty(len(self.boxes[-1]), dtype=np.int64)
                par[inv_prev] = inv
                self.parent.append(par)
            inv_prev = inv
            self.side.append(self.leaf * 2 ** lev)
            self.boxes.append(uniq)
        for lev, b in enumerate(self.boxes):
            dest, src, vec, offs = self._interactions(b, lev < depth - 2)
            self.far.append((dest, src, vec))
            self.far_start.append(
                np.searchsorted(vec, np.arange(len(offs) + 1)))
            self.offsets.append(offs)
        self.levels = len(self.boxes)
        while self.levels and len(self.far[self.levels - 1][0]) == 0:
            self.levels -= 1
        for name in ('side', 'boxes', 'far', 'far_start', 'offsets'):
            setattr(self, name, getattr(self, name)[:max(self.levels, 1)])
        self.parent = self.parent[:max(self.levels - 1, 0)]
        self.order = np.argsort(self.box, kind='stable')
        self.start = np.searchsorted(self.box[self.order],
                                     np.arange(len(self.boxes[0]) + 1))
        a, b = self._neighbours(self.boxes[0])
        self.near = (a, b)

    @staticmethod
    def _lookup(boxes, cand):
        """Index in ``boxes`` of each row of ``cand``, -1 if absent."""
        keys = _key(boxes)
        ok = np.all(cand >= 0, axis=1) & np.all(cand < (1 << _SHIFT), axis=1)
        ck = _key(np.where(ok[:, None], cand, 0))
        pos = np.minimum(np.searchsorted(keys, ck), len(keys) - 1)
        return np.where(ok & (keys[pos] == ck), pos, -1)

    def _interactions(self, b, check_parent):
        """Far pairs of one level: not neighbours, parents neighbours."""
        dest, src, off = [], [], []
        rng = np.arange(-3, 4)
        me = np.arange(len(b))
        for dx in rng:
            for dy in rng:
                for dz in rng:
                    d = np.array([dx, dy, dz])
                    if np.abs(d).max() < 2:
                        continue
                    cand = b + d
                    idx = self._lookup(b, cand)
                    ok = idx >= 0
                    if check_parent:
                        ok &= np.abs((cand >> 1) - (b >> 1)).max(axis=1) <= 1
                    if ok.any():
                        off.append(-d)                # dest - src
                        dest.append(me[ok])
                        src.append(idx[ok])
        if not dest:
            z = np.zeros(0, dtype=np.int64)
            return z, z, z, np.zeros((0, 3), dtype=np.int64)
        vec = np.repeat(np.arange(len(off)), [len(x) for x in dest])
        return (np.concatenate(dest), np.concatenate(src), vec, np.array(off))

    def _neighbours(self, b):
        a_all, b_all = [], []
        me = np.arange(len(b))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    idx = self._lookup(b, b + np.array([dx, dy, dz]))
                    ok = idx >= 0
                    a_all.append(me[ok])
                    b_all.append(idx[ok])
        a_all, b_all = np.concatenate(a_all), np.concatenate(b_all)
        order = np.lexsort((b_all, a_all))
        return a_all[order], b_all[order]

    def centre(self, lev, boxes=None):
        boxes = self.boxes[lev] if boxes is None else boxes
        return self.origin + (boxes + 0.5) * self.side[lev]

    def layout(self):
        """How the near matrix's rows are laid out
        (:func:`near_matrix`): ``(count, nb, run, block_off, row_len)``.
        The rows of leaf box ``a`` hold, for each box ``nb[p]`` touching
        it, ``p`` in ``run[a]:run[a + 1]``, that box's ``count``
        functions, starting ``block_off[p]`` into the row; ``row_len[a]``
        is the length of the row, the size of the box's group."""
        count = np.diff(self.start)
        na, nb = self.near
        width = count[nb]
        run = np.searchsorted(na, np.arange(len(count) + 1))
        first = np.cumsum(width) - width
        block_off = first - first[run[:-1]][na]
        row_len = np.add.reduceat(width, run[:-1])
        return count, nb, run, block_off, row_len


def smooth_order(order):
    """The least order not below ``order`` whose rule has rings of
    lengths without a prime factor above 7: ``n_phi = 2 (order + 1)``,
    which the kernels' FFT (src/matvec.f90) then transforms by passes of
    radix 4, 2, 3, 5 and 7. For orders from 80 to 200 that is 1.7 % more
    on average and 6 % at most; from 200 to 1000, 1.3 % and 6 %."""
    order = int(order)
    while True:
        rest = order + 1
        for p in (2, 3, 5, 7):
            while rest % p == 0:
                rest //= p
        if rest == 1:
            return order
        order += 1


def _fft_plan(n, real=np.float64):
    """What the kernels' FFT needs for sequences of length ``n``
    (``fft_lanes``, src/matvec.f90): ``(fac, tw)``, the factors of ``n``
    one pass takes each, fours first and then the primes, and the roots
    of unity of the passes one after another. A pass of radix ``p`` on
    sequences of length ``p m`` has ``exp(-2 pi i k r / (p m))`` for
    ``k < m`` and ``r = 1 .. p - 1``, ``k`` first; ``tw`` is ``(.., 2)``,
    real and imaginary parts."""
    fac, rest = [], int(n)
    while rest % 4 == 0:
        fac.append(4)
        rest //= 4
    p = 2
    while rest > 1:
        while rest % p == 0:
            fac.append(p)
            rest //= p
        p += 1
    tw, length = [np.zeros(0, dtype=np.complex128)], int(n)
    for p in fac:
        m = length // p
        tw.append(np.exp(-2j * np.pi * np.outer(np.arange(m), np.arange(1, p))
                         / length).ravel())
        length = m
    tw = np.concatenate(tw)
    return (np.array(fac, dtype=np.int64),
            np.ascontiguousarray(np.stack([tw.real, tw.imag], axis=1),
                                 dtype=real))


class Resampler(object):
    """Exact resampling of transverse patterns between two sphere rules,
    the matrix of :func:`planewave.interpolation` applied fast.

    Patterns are arrays ``(..., n_theta, n_phi)``. :meth:`up` takes
    ``src`` samples to ``dst``; :meth:`down` is its transpose, which takes
    a received field (quadrature weights included) from ``dst`` to
    ``src``.
    """

    def __init__(self, src, dst, real=np.float64):
        (ts, ns), (td, nd) = src.shape, dst.shape
        half = min(ns, nd) // 2
        poly = pw._polynomial(src.mu, src.wmu, dst.mu)
        sin_s = np.sqrt(1.0 - src.mu ** 2)
        sin_d = np.sqrt(1.0 - dst.mu ** 2)
        # theta matrix for each parity of the azimuthal mode
        self.exact = [sin_d[:, None] * poly / sin_s[None, :], poly]
        self.mat = [mat.astype(real) for mat in self.exact]
        m = np.arange(-half + 1, half)             # modes with unique bins
        self.inner = [(m[m % 2 == par] % ns, m[m % 2 == par] % nd)
                      for par in (0, 1)]
        # the Nyquist pair +-half, half weight each
        self.edge = [(np.array([mm % ns]), np.array([mm % nd]), half % 2)
                     for mm in (-half, half)]
        self.ns, self.nd, self.ts, self.td = ns, nd, ts, td

    def _mirrored(self):
        """The two matrices in theta, each made its own mirror image
        exactly: ``mat[a, i] = mat[td - 1 - a, ts - 1 - i]``. The rings
        of a Gauss-Legendre rule lie in pairs mirrored in the equator,
        so between two such rules they are that already, to rounding;
        the kernels take the rings in those pairs and rely on it
        (``fold_theta``, src/matvec.f90). Rules that are not mirrored are
        refused."""
        out = []
        for mat in self.exact:
            image = mat[::-1, ::-1]
            if np.abs(mat - image).max() > 1e-10 * np.abs(mat).max():
                raise ValueError('the rules are not mirrored in the equator')
            out.append(0.5 * (mat + image))
        return out

    def tables(self):
        """The same resampling without an FFT, for the compiled kernels
        (``glint_up_*``, src/matvec.f90): ``(ts, td, mt, az)``.

        A sample at ``phi + pi`` is half a period on, so the sum and the
        difference of the two halves of a row of samples are its even and
        its odd azimuthal modes. Each parity is interpolated in theta by
        its matrix ``mat[par]`` and in phi, over half the circle, by

            az[par][b, j] = (1 / ns) sum_m c_m cos(m (phi'_b - phi_j))

        over the modes ``m`` of that parity up to the band limit, the
        last counted half (``c = 1/2``), which is what the FFT form does
        mode by mode. ``mt`` is ``(2, ts, td)`` and ``az`` ``(2, ns / 2,
        nd / 2)``, each parity's matrix transposed, in the precision of
        ``mat``. Needs rules with ``n_phi = 2 n_theta``, and rings
        mirrored in the equator: the kernels halve the work in theta by
        taking each ring with its image (:meth:`_mirrored`), for which
        they fold ``mt`` themselves."""
        hs, hd = self.ns // 2, self.nd // 2
        if (self.ts, self.td) != (hs, hd):
            raise ValueError('the rules do not have n_phi = 2 n_theta')
        half = min(self.ns, self.nd) // 2
        dphi = 2.0 * np.pi * (np.arange(hd)[:, None] / self.nd
                              - np.arange(hs)[None, :] / self.ns)
        az = np.zeros((2, hd, hs))
        for m in range(half + 1):
            az[m % 2] += (1.0 if m in (0, half) else 2.0) * np.cos(m * dphi)
        az /= self.ns
        real = self.mat[0].dtype
        mt = np.stack([mat.T for mat in self._mirrored()])
        return (self.ts, self.td, np.ascontiguousarray(mt, dtype=real),
                np.ascontiguousarray(az.transpose(0, 2, 1), dtype=real))

    def fft_tables(self, outs):
        """The same resampling for the kernels' FFT route
        (``glint_fft_up_*``, src/matvec.f90), which does what :meth:`up`
        does, mode by mode, and halves the work in theta: ``(ts, ns, td,
        nd, plan_s, plan_d, nm, js, jd, wt, up, down)``.

        ``plan_s`` and ``plan_d`` are :func:`_fft_plan` for rings of
        ``ns`` and of ``nd`` samples. Parity ``par`` has ``nm[par]``
        modes; mode ``e`` of it is bin ``js[par, e]`` of a source ring's
        transform and bin ``jd[par, e]`` of a destination ring's, with
        weight ``wt[par, e]``: ``1 / ns``, and half that for the two at
        the edge of the band.

        The rings of a Gauss-Legendre rule lie in pairs mirrored in the
        equator, and the matrix in theta takes a mirrored pair to a
        mirrored pair (``mat[a, i]`` is ``mat[td - 1 - a, ts - 1 - i]``).
        So it is applied to the sum and to the difference of each pair
        separately, by two matrices of half the size each way: one takes
        the sums of the ``ceil(ts / 2)`` source pairs to the sums of the
        ``ceil(td / 2)`` destination pairs, the other the ``ts // 2``
        differences to the ``td // 2``. The ring on the equator of an
        odd rule is its own image: a sum and no difference.

        ``up`` is ``((nbs, bs), (nba, ba))``: the two matrices for each
        parity, laid out for the kernels in blocks of ``outs``
        destination rings (``kernels.Matvec.fft_outs``): ``bs[par, j, i,
        n]`` takes source pair ``i`` to destination pair ``outs j + n``,
        zero beyond the last. ``down`` is the same for the transposes,
        in blocks of ``outs`` source rings."""
        real = self.mat[0].dtype
        ts, td, ns, nd = self.ts, self.td, self.ns, self.nd
        modes = [[list(js), list(jd), [1.0] * len(js)]
                 for js, jd in self.inner]
        for js, jd, par in self.edge:
            for part, new in zip(modes[par], (js[0], jd[0], 0.5)):
                part.append(new)
        nm = np.array([len(part[0]) for part in modes], dtype=np.int64)
        js, jd = (np.zeros((2, nm.max()), dtype=np.int64) for _ in range(2))
        wt = np.zeros((2, nm.max()), dtype=real)
        for par in (0, 1):
            js[par, :nm[par]], jd[par, :nm[par]] = modes[par][:2]
            wt[par, :nm[par]] = np.array(modes[par][2]) / ns
        cs, fs, cd, fd = (ts + 1) // 2, ts // 2, (td + 1) // 2, td // 2
        sums, diffs = [], []
        for mat in self._mirrored():
            back = mat[:, ::-1]                     # the image's column
            fold = np.empty((cd, cs))
            fold[:, :fs] = (0.5 * (mat + back))[:cd, :fs]
            if ts % 2:
                fold[:, fs] = mat[:cd, fs]
            sums.append(fold)
            diffs.append((0.5 * (mat - back))[:fd, :fs])

        def blocks(mats):
            """``(count, table)``: each ``(out, in)`` matrix as blocks of
            ``outs`` rows, ``table[par, j, i, n]``."""
            n_out, n_in = mats[0].shape
            count = -(-n_out // outs) if n_in else 0
            table = np.zeros((2, max(count, 1), max(n_in, 1), outs),
                             dtype=real)
            for par, mat in enumerate(mats):
                padded = np.zeros((count * outs, n_in))
                padded[:n_out] = mat
                table[par, :count, :n_in] = padded.reshape(
                    count, outs, n_in).transpose(0, 2, 1)
            return count, table

        return (ts, ns, td, nd, _fft_plan(ns, real), _fft_plan(nd, real),
                nm, js, jd, wt, (blocks(sums), blocks(diffs)),
                (blocks([m.T for m in sums]), blocks([m.T for m in diffs])))

    def up(self, f):
        fh = sfft.fft(f, axis=-1)
        x = np.zeros(f.shape[:-2] + (self.td, self.nd), dtype=fh.dtype)
        for par in (0, 1):
            js, jd = self.inner[par]
            x[..., jd] = self.mat[par] @ fh[..., js]
        for js, jd, par in self.edge:
            x[..., jd] += 0.5 * (self.mat[par] @ fh[..., js])
        x *= self.nd / self.ns
        return sfft.ifft(x, axis=-1, overwrite_x=True)

    def down(self, h):
        x = sfft.ifft(h, axis=-1)
        y = np.zeros(h.shape[:-2] + (self.ts, self.ns), dtype=x.dtype)
        for par in (0, 1):
            js, jd = self.inner[par]
            y[..., js] = self.mat[par].T @ x[..., jd]
        for js, jd, par in self.edge:
            y[..., js] += 0.5 * (self.mat[par].T @ x[..., jd])
        y *= self.nd / self.ns
        return sfft.fft(y, axis=-1, overwrite_x=True)


# ---------------------------------------------------------------------------
# near field
# ---------------------------------------------------------------------------
def near_matrix(rwg, k, tree, eta=ETA0, rules=None, dtype=np.complex128,
                chunk=50_000, pool=None, formulation=None, device=None,
                megabytes=None, stats=None, batch=20_000_000, compiled=None):
    """The entries between functions in touching leaf boxes, in BOX
    order (row and column ``i`` are function ``tree.order[i]``): a CSR
    matrix whose entries are the oracle's, built the oracle's way. The
    EFIE's, or with ``formulation`` the entries of its matrix
    (``dense.assemble(rwg, k, formulation=formulation)``).

    ``rules`` are the integration rules: ``NEAR_RULES`` by default, which
    are cheaper than the oracle's and 2e-5 from them;
    ``rules=dense.Rules()`` gives the oracle's entries to rounding.

    ``device`` says where the integrals over triangle pairs are done
    (:func:`backend.device`: True a CUDA device, False the host, None as
    ``GLINT_GPU`` says, which without it is a device if there is one).
    On a device they are streamed through it in batches
    (:class:`dense.Streamer`) that together take no more than
    ``megabytes`` of its memory (default: :func:`backend.budget`), so the
    device's memory does not limit the size of the mesh. The entries are
    the host's to the last digits (1e-11; ``validate_device.py``).

    ``compiled`` says whether the compiled kernels are used
    (:func:`kernels.library`: True, False, or None for ``GLINT_KERNELS``,
    which without it is yes if they have been built). They are a second
    implementation of the integrals, in Fortran on every core, and they
    also put the blocks into the matrix; their entries are NumPy's to
    1e-11 (``validate_kernels.py``).

    Which is used when nothing is said: the kernels if they are built,
    and a device only if they are not. Measured on six cores beside an
    RTX 4070 SUPER (``studies/setup.py``), the kernels set the matrix up
    four times faster than the device does with its whole-array code. A
    device that is asked for (``device=True`` or ``GLINT_GPU=1``) does
    the near pairs, and the kernels, if built, the rest.

    ``stats``, a dict, is filled with what was done: ``device`` (its
    name, or 'host'), ``kernels`` (their threads, 0 if not used),
    seconds for the ``near`` pairs, the ``ordinary`` pairs and the
    ``rest`` (with the kernels the ordinary pairs and the placing of
    every block are one step, counted as ``ordinary``), and a device's
    ``batches`` and ``retries``.

    ``batch`` is how many triangle pairs are gathered, box by box, before
    they are worked: it bounds the host's memory, and the entries do not
    depend on it beyond the last digits.

    The rows of a box hold, for each box touching it in turn, that box's
    functions, so an entry's place in the matrix is found by arithmetic
    and the blocks of triangle pairs are added straight into it.
    """
    rules = NEAR_RULES if rules is None else rules
    t_start = time.time()
    lib = kernels.library(compiled)
    if (lib is not None and device is None
            and os.environ.get('GLINT_GPU', '') != '1'):
        xp = None                  # the kernels are the faster of the two
    else:
        xp = backend.device(device)
    if xp is None:
        return _near_matrix(rwg, k, tree, eta, rules, dtype, chunk, pool,
                            formulation, None, stats, t_start, batch, lib)
    stream = dense.Streamer(dense._Geom(rwg), xp,
                            backend.budget(xp, megabytes))
    with backend.limit(xp, stream.budget):
        try:
            return _near_matrix(rwg, k, tree, eta, rules, dtype, chunk, pool,
                                formulation, stream, stats, t_start, batch,
                                lib)
        finally:
            stream.close()


def _near_matrix(rwg, k, tree, eta, rules, dtype, chunk, pool, formulation,
                 stream, stats, t_start, batch, lib):
    """:func:`near_matrix`: the near pairs through ``stream`` if there
    is one, else by the kernels ``lib`` if there are, else by NumPy; the
    rest by the kernels if there are, else by ``stream`` or NumPy."""
    took = {'near': 0.0, 'ordinary': 0.0}
    mesh = rwg.mesh
    g = dense._Geom(rwg)
    nt, n = mesh.nt, rwg.n
    kern = None if lib is None else (lib, kernels.Geometry(g))
    # the EFIE's weight in a test triangle's rows, where any row is a
    # CFIE one: the weight the triangle's functions share, or -1 where
    # they differ (dense.row_weights) and the blocks stay apart until
    # they are shared out to the rows, each with its function's weight
    w_tri = w_fun = None
    split = False
    if formulation is not None and np.any(formulation.weight != 1.0):
        dense.same_basis(formulation, rwg, k)
        w_fun = formulation.weight
        w_tri = dense.row_weights(rwg, w_fun)
        split = bool(np.any(w_tri < 0.0))
    start, order = tree.start, tree.order
    # where box b's block starts inside a row of box a
    count, nb, run, block_off, row_len = tree.layout()
    nbox = len(count)
    na = tree.near[0]
    pair_key = na * nbox + nb                                     # sorted
    indptr = np.zeros(n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.repeat(row_len, count))
    nnz = int(indptr[-1])
    itype = np.int32 if n < 2 ** 31 else np.int64
    indices = np.empty(nnz, dtype=itype)
    for a in range(nbox):                      # the column pattern, by box
        cols = np.concatenate([np.arange(start[b], start[b + 1], dtype=itype)
                               for b in nb[run[a]:run[a + 1]]])
        lo = indptr[start[a]]
        indices[lo:lo + count[a] * len(cols)] = np.tile(cols, count[a])
    data = np.zeros(nnz, dtype=dtype)

    rank = np.empty(n, dtype=np.int64)     # a function's place in box order
    rank[order] = np.arange(n)
    fbox = tree.box
    # triangles with a function in each box, and the triangle pairs of
    # every pair of touching boxes
    tri_of = np.concatenate([rwg.tri_p, rwg.tri_m])
    box_of = np.concatenate([fbox, fbox])
    tb = np.unique(box_of * nt + tri_of)
    tb_box, tb_tri = tb // nt, tb % nt
    tstart = np.searchsorted(tb_box, np.arange(nbox + 1))

    own_pool = pool is None
    if own_pool:
        workers = min(8, os.cpu_count() or 1)
        pool = ThreadPoolExecutor(max_workers=workers)
    else:
        workers = pool._max_workers
    # the oracle's near pairs (singular and nearly singular), all of them;
    # with the MFIE's blocks, in the same pass, where the test triangle
    # is a CFIE one
    t0 = time.time()
    if w_tri is None:
        near_p, near_q, near_e, _ = dense._near_pass(
            g, mesh, k, eta, rules, True, False, pool, stream=stream,
            kern=kern)
        near_key = near_p * nt + near_q
    else:
        both = w_tri != 1.0
        m_p, m_q, near_e, near_m = dense._near_pass(
            g, mesh, k, eta, rules, True, True, pool, only=both,
            stream=stream, kern=kern)
        m_key = m_p * nt + m_q
        near_key = m_key
        if not both.all():
            e_p, e_q, e_only, _ = dense._near_pass(
                g, mesh, k, eta, rules, True, False, pool, only=~both,
                stream=stream, kern=kern)
            near_key = np.concatenate([m_key, e_p * nt + e_q])
            order = np.argsort(near_key, kind='stable')
            near_key = near_key[order]
            near_e = np.concatenate([near_e, e_only])[order]
            del e_only
    took['near'] = time.time() - t0

    def far_pairs(pp, qq, want_m=False):
        """The product rule for pairs that are not near."""
        t0 = time.time()
        if stream is not None:
            out = stream.far_pairs(pp, qq, k, eta, bo, ww, want_m=want_m)
        else:
            out = dense._far_pairs(g, pp, qq, k, eta, bo, ww, want_m=want_m)
        took['ordinary'] += time.time() - t0     # summed over the threads
        return out
    bo, wo = quad.symmetric(rules.far)
    ww = np.outer(wo, wo)

    fxyz = tree.boxes[0][fbox]             # each function's box, as (i, j, k)

    def place(rr, cc, lo, hi):
        """Where the entries (rr, cc) go in ``data``, and which of them
        go there at all: those between touching boxes whose row is a
        function of boxes ``lo`` to ``hi - 1``."""
        ba = fbox[rr]
        touch = ((ba >= lo) & (ba < hi)
                 & (np.abs(fxyz[rr] - fxyz[cc]).max(axis=1) <= 1))
        rr, cc, ba = rr[touch], cc[touch], ba[touch]
        bb = fbox[cc]
        slot = np.searchsorted(pair_key, ba * nbox + bb)
        return (indptr[rank[rr]] + block_off[slot] + rank[cc] - start[bb],
                touch)

    def scatter(pp, qq, blk, m_blk, lo, hi):
        """Add the blocks of the pairs into the rows of their functions.
        ``m_blk``: the MFIE blocks, where a test triangle's rows differ
        in weight (``split``) and ``blk`` is the EFIE's alone there."""
        apart = w_tri[pp] < 0.0 if split else None
        for i in range(3):
            for a in range(rwg.slots):
                r = rwg.tri_fun[pp, i, a]
                for j in range(3):
                    for b in range(rwg.slots):
                        c = rwg.tri_fun[qq, j, b]
                        ok = (r >= 0) & (c >= 0)
                        pos, touch = place(r[ok], c[ok], lo, hi)
                        val = blk[ok, i, j][touch]
                        if split:
                            sel = apart[ok][touch]
                            wr = w_fun[r[ok][touch][sel]]
                            val[sel] = (wr * val[sel] + (1.0 - wr) * eta
                                        * m_blk[ok, i, j][touch][sel])
                        val = val * (rwg.tri_sign[pp, i, a][ok][touch]
                                     * rwg.tri_sign[qq, j, b][ok][touch])
                        # in the matrix's own type: add.at is ten times
                        # slower when it has to convert as it goes
                        np.add.at(data, pos,
                                  val.astype(data.dtype, copy=False))

    # Triangle pairs, gathered box pair by box pair, in batches of
    # consecutive boxes. A batch holds every pair its own boxes' rows
    # need, once (made unique), and its blocks are added to those rows
    # only: a pair that two batches both hold is computed twice, which
    # happens at their boundary and nowhere else, and added once to each
    # row. No list is kept of what earlier batches did.
    keys = []
    total = 0

    def flush(lo, hi):
        nonlocal keys, total
        if not keys:
            return
        kk = np.unique(np.concatenate(keys))
        keys, total = [], 0
        def blocks(part):
            pp, qq = part // nt, part % nt
            pos = np.minimum(np.searchsorted(near_key, part),
                             len(near_key) - 1)
            hit = near_key[pos] == part
            blk = np.empty((len(part), 3, 3), dtype=np.complex128)
            blk[hit] = near_e[pos[hit]]
            if w_tri is None:
                if (~hit).any():
                    blk[~hit] = far_pairs(pp[~hit], qq[~hit])
                return pp, qq, blk, None
            wp = w_tri[pp]
            mix = wp != 1.0                # pairs whose test triangle is CFIE
            m_blk = np.zeros((len(part), 3, 3), dtype=np.complex128)
            sel = hit & mix
            m_blk[sel] = near_m[np.searchsorted(m_key, part[sel])]
            sel = ~hit & ~mix
            if sel.any():
                blk[sel] = far_pairs(pp[sel], qq[sel])
            sel = ~hit & mix
            if sel.any():
                blk[sel], m_blk[sel] = far_pairs(pp[sel], qq[sel],
                                                 want_m=True)
            if split:                      # not where the rows differ
                mix = mix & (wp > 0.0)
            blk[mix] = (wp[mix, None, None] * blk[mix]
                        + ((1.0 - wp[mix]) * eta)[:, None, None] * m_blk[mix])
            return pp, qq, blk, (m_blk if split else None)

        parts = [kk[s:s + chunk] for s in range(0, len(kk), chunk)]
        if stream is not None:             # the device is the one worker
            for part in parts:
                scatter(*blocks(part), lo, hi)
            return
        for s in range(0, len(parts), workers):       # bounded backlog
            for pp, qq, blk, m_blk in pool.map(blocks, parts[s:s + workers]):
                scatter(pp, qq, blk, m_blk, lo, hi)

    if kern is not None:
        # the kernels: the near blocks weighted as their rows want them,
        # then every box's rows in one compiled pass over the boxes
        t0 = time.time()
        mix_start = np.zeros(nt + 1, dtype=np.int64)
        mix_blk = np.zeros((1, 3, 3), dtype=np.complex128)
        if w_tri is not None:
            sel = np.flatnonzero(w_tri[near_key // nt] != 1.0)
            if len(sel) != len(m_key):
                raise RuntimeError('the near pairs of the CFIE rows do not '
                                   'match their MFIE blocks')
            if split:
                # where a triangle's rows differ the two kinds of block
                # go to the kernel apart, the MFIE's in a list of its own
                tri = near_key[sel] // nt
                apart = np.flatnonzero(w_tri[tri] < 0.0)
                mix_blk = near_m[apart]
                mix_start = np.searchsorted(tri[apart], np.arange(nt + 1))
            for s0 in range(0, len(sel), 1_000_000):
                part = sel[s0:s0 + 1_000_000]
                m_part = near_m[s0:s0 + 1_000_000]
                wp = w_tri[near_key[part] // nt][:, None, None]
                if split:
                    keep = wp[:, 0, 0] > 0.0
                    part, m_part, wp = part[keep], m_part[keep], wp[keep]
                near_e[part] = (wp * near_e[part] + (1.0 - wp) * eta
                                * m_part)
            del near_m
        kernels.fill(lib, kern[1], rwg.tri_fun, rwg.tri_sign,
                     np.ones(nt) if w_tri is None else w_tri,
                     np.ones(n) if w_fun is None else w_fun, fbox, rank,
                     start, nb, run, block_off, row_len, indptr, tb_tri,
                     tstart,
                     np.searchsorted(near_key // nt, np.arange(nt + 1)),
                     near_key % nt, near_e, mix_start, mix_blk, bo, ww, k,
                     eta, data)
        took['ordinary'] = time.time() - t0
    else:
        lo = 0
        for a in range(nbox):
            ta = tb_tri[tstart[a]:tstart[a + 1]]
            for b in nb[run[a]:run[a + 1]]:
                tq = tb_tri[tstart[b]:tstart[b + 1]]
                keys.append((ta[:, None] * nt + tq[None, :]).ravel())
                total += len(ta) * len(tq)
            if total > batch:
                flush(lo, a + 1)
                lo = a + 1
        flush(lo, nbox)
    if own_pool:
        pool.shutdown()
    if w_tri is not None:                  # the identity half of the MFIE
        rr, cc, val = dense.gram_entries(rwg)
        sel = formulation.weight[rr] != 1.0
        rr, cc = rr[sel], cc[sel]
        val = 0.5 * (1.0 - formulation.weight[rr]) * eta * val[sel]
        pos, touch = place(rr, cc, 0, nbox)
        if not touch.all():
            raise ValueError('two functions on one triangle are in leaf '
                             'boxes that do not touch: the leaf boxes are '
                             'too small for this mesh')
        np.add.at(data, pos, val.astype(data.dtype, copy=False))
    if stats is not None:
        total = time.time() - t_start
        if stream is None and kern is None:    # the pool's threads overlap
            took['ordinary'] /= workers
        stats.update(device='host' if stream is None
                     else backend.name(stream.xp),
                     kernels=0 if kern is None else kernels.threads(),
                     near=took['near'], ordinary=took['ordinary'],
                     rest=total - took['near'] - took['ordinary'],
                     total=total)
        if stream is not None:
            stats.update(batches=stream.batches, retries=stream.retries,
                         megabytes=stream.budget / 1e6)
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n))


# ---------------------------------------------------------------------------
# the operator
# ---------------------------------------------------------------------------
def _clock(took, name, t0):
    """Add the time since ``t0`` to ``took[name]``; return the time now."""
    t1 = time.perf_counter()
    took[name] = took.get(name, 0.0) + t1 - t0
    return t1


def _tree_device(op):
    """The device an operator's tree is to run on (CuPy), or None for
    the host: what ``op.device_tree`` says, and with None what
    ``GLINT_GPU`` says, which without it is a device if there is one
    (:func:`backend.device`). Unlike the near matrix, whose integrals the
    kernels do faster than a device, the tree goes to a device when
    nothing is said: measured beside six cores it is the faster there in
    single precision and in double (studies/device_far.py)."""
    return backend.device(op.device_tree)


class _Compiled(object):
    """An operator's far pass through the compiled kernels
    (:class:`kernels.Matvec`): what they need of the operator, laid out
    for them, and the level arrays they work in, which are kept from one
    product to the next.

    The steps are those of ``Operator._far_sorted``, one call a step and
    a level, each shared among the threads by box. Two things are laid
    out differently: a level's far pairs are sorted by the box that
    receives, so that each box's sum is one thread's, and a level's boxes
    are listed by parent for the same reason.

    Between the levels the operator marks (``Operator.fft``) the steps up
    and down are resampled with an FFT (``fft``, per step: False for all
    if the library was built before it had one), and there the threads
    share the rings and modes of one box at a time.

    The tree can be on a CUDA device from some level up (``dev``, a
    :class:`devtree.Tree`, or None): the kernels then do the leaf steps
    and the levels below it, and the level arrays from it up are the
    device's and not these.
    """

    def __init__(self, op, mv):
        tree, nlev = op.tree, op.tree.levels

        def i8(a):
            return np.ascontiguousarray(a, dtype=np.int64)

        self.mv, self.n, self.nlev = mv, op.n, nlev
        self.start = i8(tree.start)
        self.pat = op.pat
        self.rpat, self.rrow = op.rpat, np.full(op.n, -1, dtype=np.int64)
        if op.rpat is not None:
            self.rrow = i8(np.where(op.cfie_rows, op.rpos[:-1], -1))
        nb0 = len(tree.boxes[0])
        self.pats = [np.empty((len(tree.boxes[lev]), 2)
                              + op.spheres[lev].shape, dtype=op.ctype)
                     for lev in range(nlev)]
        self.recv = [np.empty_like(a) for a in self.pats]
        self.lift = None
        if op.lift is not None:           # from the rule the patterns are on
            self.lift = (op.lift.tables(), i8(np.arange(nb0 + 1)),
                         i8(np.arange(nb0)), i8(np.zeros(nb0)))
            self.summed = np.empty((nb0, 2) + op.store.shape, dtype=op.ctype)
            self.given = np.empty_like(self.summed)
        self.across, self.between = [], []
        for lev in range(nlev):
            dest, src, vec = tree.far[lev]
            by = np.argsort(dest, kind='stable')
            first = np.searchsorted(dest[by],
                                    np.arange(len(tree.boxes[lev]) + 1))
            trans = op.trans[lev]            # none, if the level has no pair
            self.across.append((np.ascontiguousarray(
                trans.reshape(len(trans), len(op.spheres[lev]))), i8(first),
                i8(src[by]), i8(vec[by])))
        self.fft = [bool(use) and mv.has_fft for use in op.fft]
        for lev in range(nlev - 1):
            sh, pos = op.shift[lev]
            par = tree.parent[lev]
            by = np.argsort(par, kind='stable')
            first = np.searchsorted(par[by],
                                    np.arange(len(tree.boxes[lev + 1]) + 1))
            res = op.resample[lev]
            tables = (res.fft_tables(mv.fft_outs) if self.fft[lev]
                      else res.tables())
            self.between.append((tables, i8(first), i8(by), i8(pos), i8(par),
                                 np.ascontiguousarray(sh)))
        # the tree on a device, from a level up (devtree.Tree), if one is
        # to be used and has the room
        self.dev = None
        xp = _tree_device(op)
        if xp is not None:
            try:
                dev = devtree.Tree(xp, self, op, op.megabytes,
                                   op.tree_first)
            except Exception as exc:
                if not backend.is_oom(exc):
                    raise
                dev = None                 # no room after all: the host
                backend.release(xp)
            if dev is not None and dev.first < nlev:
                self.dev = dev
                op.tree_stats.update(dev.stats)
        # the host's level arrays that are worked in: all of them, or
        # those up to the level the device takes over at
        lo = nlev if self.dev is None else self.dev.first
        self.bytes = 2 * sum(self.pats[lev].nbytes
                             for lev in range(min(max(lo, 0) + 1, nlev)))
        if self.lift is not None:
            self.bytes += self.summed.nbytes + self.given.nbytes

    def step_up(self, lev):
        """What the boxes of level ``lev + 1`` radiate, from what those
        of level ``lev`` do."""
        tables, first, by, pos, par, sh = self.between[lev]
        up = self.mv.fft_up if self.fft[lev] else self.mv.up
        up(tables, first, by, pos, sh, self.pats[lev], self.pats[lev + 1])

    def step_down(self, lev):
        """What the boxes of level ``lev + 1`` received, added to what
        those of level ``lev`` did."""
        tables, first, by, pos, par, sh = self.between[lev]
        down = self.mv.fft_down if self.fft[lev] else self.mv.down
        down(tables, par, pos, sh, True, self.recv[lev + 1], self.recv[lev])

    def apply(self, xs, took):
        """``conj(pattern) . received`` for every function, for the
        vector ``xs`` in box order: the far part before its factor
        ``j k eta``. Seconds by step are added to ``took``; with part of
        the tree on a device, ``up`` has the sending in it and ``down``
        the bringing back (``dev.seconds`` has them apart)."""
        mv, nlev, dev = self.mv, self.nlev, self.dev
        # the device has the levels from ``lo`` up; -1: the lift too
        lo = nlev if dev is None else dev.first
        xs = np.ascontiguousarray(xs, dtype=np.complex128)
        t = time.perf_counter()
        if self.lift is None:
            mv.aggregate(self.start, self.pat, xs,
                         self.pats[0].reshape(len(self.pats[0]), -1))
        else:
            tables, first, same, zero = self.lift
            mv.aggregate(self.start, self.pat, xs,
                         self.summed.reshape(len(self.summed), -1))
            if lo >= 0:
                mv.up(tables, first, same, zero, None, self.summed,
                      self.pats[0])
        t = _clock(took, 'aggregate', t)
        for lev in range(min(lo, nlev - 1)):
            self.step_up(lev)
        if dev is not None:
            dev.up(self)
        t = _clock(took, 'up', t)
        for lev in range(min(lo, nlev)):
            trans, first, src, vec = self.across[lev]
            mv.translate(trans, first, src, vec, self.pats[lev],
                         self.recv[lev])
        if dev is not None:
            dev.translate()
        t = _clock(took, 'across', t)
        if dev is not None:
            dev.down(self)
        for lev in range(min(lo, nlev - 1) - 1, -1, -1):
            self.step_down(lev)
        t = _clock(took, 'down', t)
        y = np.empty(self.n, dtype=np.complex128)
        got = self.recv[0]
        if self.lift is not None:
            tables, first, same, zero = self.lift
            if lo >= 0:
                mv.down(tables, same, zero, None, False, self.recv[0],
                        self.given)
            got = self.given
        mv.test(self.start, self.pat, self.rrow, self.rpat,
                got.reshape(len(got), -1), y)
        _clock(took, 'test', t)
        return y


class Operator(object):
    """The matrix of ``rwg`` at wavenumber ``k`` as a matvec: the EFIE's,
    or a formulation's.

    Parameters
    ----------
    formulation : a :class:`formulation.Formulation`, which says which
        closed pieces of the mesh are tested with the CFIE. The operator
        is then ``dense.assemble(rwg, k, formulation=formulation)`` and
        the right-hand side to solve for is
        ``dense.combine(v_e, v_m, formulation.weight)``. Default: the
        EFIE everywhere. A CFIE function keeps a second pattern, the one
        it receives with.
    leaf : side of the leaf boxes (m). Default: a quarter wavelength,
        the ruling for surfaces (4.7 kB an unknown in single precision,
        the solution within 0.005 dB of the oracle's); half a wavelength
        is 15 to 25 times more accurate in the current for nearly three
        times the memory.
    digits : accuracy asked of the truncation rule
        (:func:`planewave.truncation`) at every level.
    fft_order : a level of this order or more is resampled to the next
        with an FFT (``fft`` says which steps). Default ``FFT_ORDER``;
        ``np.inf`` for none. The orders of the levels such a step is
        between are raised to the next that gives rings of a length the
        FFT is fast for (:func:`smooth_order`: by under 2 % on average),
        whether or not the kernels are there, so the operator does not
        depend on how it is applied.
    store : order of the rule the leaf patterns are STORED on (default:
        the leaf level's own order). ``planewave.Sphere(store)`` has
        ``2 (store + 1)**2`` samples; the patterns are resampled exactly
        to the leaf rule when used.
    degree : triangle rule the patterns are integrated with; 5 is the
        oracle's far rule.
    single : hold the patterns, translators and level arrays in single
        precision (they are computed in double first).
    near : a near matrix from :func:`near_matrix`, or None to build it;
        ``False`` leaves it out (then only :meth:`far` works).
    rules : the integration rules of the near matrix (``dense.Rules``).
        Default: ``NEAR_RULES``; ``dense.Rules()`` is the oracle's own
        set, at about twice the setup on a plain mesh.
    device, megabytes : where the near matrix's integrals are done and
        how much of a device's memory they may take; see
        :func:`near_matrix`. ``near_stats`` records what was used.
    device_tree : whether the tree of the far pass (the steps up,
        across and down, between the two leaf steps) is done on a CUDA
        device (:mod:`devtree`): True, False, or None for what
        ``GLINT_GPU`` says, which without it is a device if there is
        one. It needs the compiled kernels, which keep the leaf steps,
        and takes what fits in ``megabytes`` of the device's memory,
        from the upper levels down; ``tree_stats`` records what went
        there once the operator has been applied.
    compiled : whether the compiled kernels are used
        (:func:`kernels.library`: True, False, or None for
        ``GLINT_KERNELS``, which without it is yes if they have been
        built), for the whole setup (the near matrix, the leaf patterns
        and the preconditioner) and for every product with the operator
        and its preconditioner. Without them the NumPy code does the
        same, the products on one core.

    ``times`` and ``bytes`` record what the setup cost, the
    preconditioner's included once :meth:`solve` or :meth:`preconditioner`
    has built it. ``seconds`` adds up where the products' time went
    (``aggregate``, ``up``, ``across``, ``down``, ``test``, ``near``) and
    ``applied`` counts them.

    With the kernels the level arrays of the far pass are kept between
    products, so one operator is not to be applied from two threads at
    once. And the kernels' threads want the cores to themselves: an
    iteration that calls a threaded BLAS between two products slows them
    several times over. :func:`krylov.gmres` holds the BLAS to
    ``blas_threads`` (1 with the kernels) while it iterates on an
    operator that has it; a loop of one's own should do the same
    (``threads.blas``).
    """

    def __init__(self, rwg, k, leaf=None, digits=3.0, eta=ETA0, store=None,
                 degree=5, single=False, near=None, rules=None, pool=None,
                 formulation=None, device=None, megabytes=None,
                 compiled=None, fft_order=None, device_tree=None):
        self.rwg, self.k, self.eta = rwg, float(k), float(eta)
        self.device_tree, self.megabytes = device_tree, megabytes
        # tree_first: the level a device is made to take the tree from,
        # where it would choose by its memory (for the validator)
        self.tree_stats, self.tree_first = {}, None
        self.formulation = formulation
        self.weight = None                 # per function, where any is CFIE
        if formulation is not None:
            dense.same_basis(formulation, rwg, self.k)
            if np.any(formulation.weight != 1.0):
                self.weight = formulation.weight
        if leaf is None:
            leaf = 0.25 * 2.0 * np.pi / self.k
        self.ctype = np.complex64 if single else np.complex128
        self.rtype = np.float32 if single else np.float64
        self.times, self.bytes = {}, {}
        self.lib = kernels.library(compiled)
        self.seconds, self.applied = {}, 0
        self._compiled = self._near_csr = None
        self._mv = kernels.matvec(self.lib, self.ctype)
        # the kernels bring their own threads: see krylov
        self.blas_threads = 1 if self._mv is not None else None
        t0 = time.time()
        mid = rwg.mesh.v[rwg.edge].mean(axis=1)
        self.tree = tree = Tree(mid, leaf)
        self.order = tree.order
        self.times['tree'] = time.time() - t0
        nlev = tree.levels
        orders = [pw.truncation(self.k * np.sqrt(3.0) * s, digits)
                  for s in tree.side[:max(nlev, 1)]]
        # the steps resampled with an FFT, and rings it is fast for on the
        # levels they are between
        fft_order = FFT_ORDER if fft_order is None else fft_order
        self.fft = [order >= fft_order for order in orders[:-1]]
        for lev in range(len(orders)):
            if any(self.fft[max(lev - 1, 0):lev + 1]):
                orders[lev] = smooth_order(orders[lev])
        self.spheres = [pw.Sphere(order) for order in orders]
        # ---- leaf patterns, in box order: (n, 2 K), theta then phi
        t0 = time.time()
        self.store = self.spheres[0] if store is None else pw.Sphere(store)
        self.lift = (None if store is None
                     else Resampler(self.store, self.spheres[0], self.rtype))
        ks = len(self.store)
        self.pat = np.empty((rwg.n, 2 * ks), dtype=self.ctype)
        centre = tree.centre(0)[tree.box[self.order]]
        step = max(1, 4_000_000 // (ks * 8))
        # what the CFIE functions receive with: rpat[rpos[i]] is the
        # pattern of box-order function i where cfie_rows[i]
        self.rpat = None
        if self.weight is not None:
            self.cfie_rows = (self.weight != 1.0)[self.order]
            self.rpos = np.concatenate([[0], np.cumsum(self.cfie_rows)])
            self.rpat = np.empty((int(self.rpos[-1]), 2 * ks),
                                 dtype=self.ctype)

        def fill(s):
            idx = self.order[s:s + step]
            pat = pw.rwg_patterns(rwg, self.k, self.store, idx,
                                  centre[s:s + step], degree=degree)
            self.pat[s:s + step] = pat.transpose(0, 2, 1).reshape(len(idx),
                                                                  -1)
            if self.rpat is None:
                return
            m = self.cfie_rows[s:s + step]
            if m.any():
                turned = pw.rwg_patterns(rwg, self.k, self.store, idx[m],
                                         centre[s:s + step][m],
                                         degree=degree, turned=True)
                rec = pw.cfie_receive(pat[m], turned, self.weight[idx[m]])
                self.rpat[self.rpos[s]:self.rpos[s] + len(rec)] = \
                    rec.transpose(0, 2, 1).reshape(len(rec), -1)

        own_pool = pool is None
        if own_pool:
            pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
        setup = kernels.setup(self.lib)
        if setup is None:
            list(pool.map(fill, range(0, rwg.n, step)))
        else:                              # the same, by the kernels
            bq, wq = quad.symmetric(degree)
            rrow = (None if self.rpat is None
                    else np.where(self.cfie_rows, self.rpos[:-1], -1))
            kernels.patterns(setup, rwg, tree, self.store, bq, wq, self.k,
                             self.weight, rrow, self.pat, self.rpat)
        self.times['patterns'] = time.time() - t0
        self.bytes['patterns'] = self.pat.nbytes + (
            0 if self.rpat is None else self.rpat.nbytes)
        # ---- translators, shifts and resamplers of every level
        t0 = time.time()
        self.trans, self.shift, self.resample = [], [], []
        for lev in range(nlev):
            sph = self.spheres[lev]
            tr = np.empty((len(tree.offsets[lev]),) + sph.shape,
                          dtype=self.ctype)
            for v, off in enumerate(tree.offsets[lev]):
                tr[v] = (sph.w * pw.translator(
                    self.k, off * tree.side[lev], sph.khat,
                    sph.order)).reshape(sph.shape)
            self.trans.append(tr)
            if lev + 1 < nlev:
                up = self.spheres[lev + 1]
                bits = tree.boxes[lev] & 1
                self.resample.append(Resampler(sph, up, self.rtype))
                sh = np.empty((8,) + up.shape, dtype=self.ctype)
                for c in range(8):
                    d = (np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
                         - 0.5) * tree.side[lev]
                    sh[c] = pw.shift(self.k, up, d).reshape(up.shape)
                self.shift.append((sh, bits[:, 0] * 4 + bits[:, 1] * 2
                                   + bits[:, 2]))
        self.times['translators'] = time.time() - t0
        self.bytes['translators'] = sum(t.nbytes for t in self.trans)
        # the level arrays of a product: what every box radiates and
        # what it receives, and at the leaves the same on the stored rule
        self.bytes['levels'] = 2 * (sum(
            len(tree.boxes[lev]) * 2 * len(self.spheres[lev])
            for lev in range(nlev))
            + (len(tree.boxes[0]) * 2 * ks if store is not None and nlev
               else 0)) * np.dtype(self.ctype).itemsize
        # ---- near field
        t0 = time.time()
        self.near_stats = {}
        if near is None:
            near = near_matrix(rwg, self.k, tree, eta, rules,
                               dtype=self.ctype, pool=pool,
                               formulation=formulation, device=device,
                               megabytes=megabytes, stats=self.near_stats,
                               compiled=compiled)
        self.near = None if near is False else near
        self.times['near'] = time.time() - t0
        if own_pool:
            pool.shutdown()
        if self.near is not None:
            self.bytes['near'] = (self.near.data.nbytes
                                  + self.near.indices.nbytes
                                  + self.near.indptr.nbytes)
        self.n = rwg.n
        self.shape = (rwg.n, rwg.n)
        self._precond = {}

    # ---- pieces of the far pass, all in box order -------------------------
    # The two leaf steps are one small matrix-vector product for each
    # box. They go through einsum and not BLAS: a threaded BLAS called
    # ten thousand times on small blocks spends its time waking threads,
    # and on a busy machine that was measured at ten times the cost.
    def _aggregate(self, xs):
        """Leaf patterns of the boxes: one matrix-vector product a box."""
        start = self.tree.start
        out = np.empty((len(start) - 1, self.pat.shape[1]), dtype=self.ctype)
        for b in range(len(start) - 1):
            lo, hi = start[b], start[b + 1]
            out[b] = np.einsum('n,nk->k', xs[lo:hi], self.pat[lo:hi])
        return out

    def _test(self, g):
        """Each function tests what its box received: conj(pattern) . g,
        with its receiving pattern if it is a CFIE function."""
        start = self.tree.start
        out = np.empty(self.n, dtype=np.complex128)
        gc = g.conj()
        if self.rpat is None:
            for b in range(len(start) - 1):
                lo, hi = start[b], start[b + 1]
                out[lo:hi] = np.einsum('nk,k->n', self.pat[lo:hi], gc[b])
            return out.conj()
        rpos, cfie = self.rpos, self.cfie_rows
        for b in range(len(start) - 1):
            lo, hi = start[b], start[b + 1]
            c0, c1 = rpos[lo], rpos[hi]
            if c1 - c0 == hi - lo:                     # every function CFIE
                out[lo:hi] = np.einsum('nk,k->n', self.rpat[c0:c1], gc[b])
                continue
            out[lo:hi] = np.einsum('nk,k->n', self.pat[lo:hi], gc[b])
            if c1 > c0:
                out[lo:hi][cfie[lo:hi]] = np.einsum(
                    'nk,k->n', self.rpat[c0:c1], gc[b])
        return out.conj()

    def far_sorted(self, xs):
        """The far part applied to a vector in box order."""
        if self.tree.levels == 0:
            return np.zeros(self.n, dtype=np.complex128)
        if self._mv is None:
            with threads.blas(1):      # the resampling is many small products
                return self._far_sorted(xs)
        if self._compiled is None:
            self._compiled = _Compiled(self, self._mv)
        return 1j * self.k * self.eta * self._compiled.apply(xs,
                                                             self.seconds)

    def _far_sorted(self, xs, keep=None):
        """The far pass in NumPy: the reference. ``keep``, a dict, is
        given what every box radiated and what it received, level by
        level (``'radiated'``, ``'received'``), for the kernels to be
        held to."""
        tree, nlev = self.tree, self.tree.levels
        took = self.seconds
        t = time.perf_counter()
        xs = np.asarray(xs).astype(self.ctype, copy=False)
        p = self._aggregate(xs).reshape((-1, 2) + self.store.shape)
        if self.lift is not None:
            p = self.lift.up(p)
        t = _clock(took, 'aggregate', t)
        pats = [p]
        for lev in range(nlev - 1):                     # up
            sh, pos = self.shift[lev]
            par = tree.parent[lev]
            nxt = np.zeros((len(tree.boxes[lev + 1]), 2)
                           + self.spheres[lev + 1].shape, dtype=self.ctype)
            step = max(1, 30_000_000 // (2 * len(self.spheres[lev + 1])))
            for c in range(8):
                sel = np.flatnonzero(pos == c)
                for s in range(0, len(sel), step):
                    part = sel[s:s + step]
                    nxt[par[part]] += (self.resample[lev].up(pats[lev][part])
                                       * sh[c])
            pats.append(nxt)
        t = _clock(took, 'up', t)
        if keep is not None:
            keep['radiated'] = list(pats)
        recv = [None] * nlev
        for lev in range(nlev):                         # across
            dest, src, vec = tree.far[lev]
            fs = tree.far_start[lev]
            q = np.zeros_like(pats[lev])
            for v in range(len(fs) - 1):
                sl = slice(fs[v], fs[v + 1])
                q[dest[sl]] += pats[lev][src[sl]] * self.trans[lev][v]
            recv[lev] = q
            pats[lev] = None
        t = _clock(took, 'across', t)
        if keep is not None:
            keep['received'] = list(recv)
        for lev in range(nlev - 2, -1, -1):             # down
            sh, pos = self.shift[lev]
            par = tree.parent[lev]
            step = max(1, 30_000_000 // (2 * len(self.spheres[lev + 1])))
            for c in range(8):
                sel = np.flatnonzero(pos == c)
                for s in range(0, len(sel), step):
                    part = sel[s:s + step]
                    recv[lev][part] += self.resample[lev].down(
                        recv[lev + 1][par[part]] * sh[c].conj())
            recv[lev + 1] = None
        t = _clock(took, 'down', t)
        g = recv[0]
        if self.lift is not None:
            g = self.lift.down(g)
        g = g.reshape(len(g), -1)
        out = 1j * self.k * self.eta * self._test(g)
        _clock(took, 'test', t)
        return out

    def near_sorted(self, xs):
        """The near matrix applied to a vector in box order."""
        if self.near is None:
            raise ValueError('this operator was built without its near '
                             'matrix (near=False)')
        t = time.perf_counter()
        if self._near_csr is None:
            self._near_csr = (kernels.Csr(self.lib, self.near)
                              if kernels.Csr.fits(self.lib, self.near)
                              else False)
        if self._near_csr:
            out = self._near_csr.apply(xs)
        else:
            out = self.near @ xs
        _clock(self.seconds, 'near', t)
        return out

    # ---- public, in the basis's order -----------------------------------
    def far(self, x):
        out = np.empty(self.n, dtype=np.complex128)
        out[self.order] = self.far_sorted(np.asarray(x)[self.order])
        return out

    def matvec(self, x):
        xs = np.asarray(x)[self.order]
        ys = self.far_sorted(xs)
        ys += self.near_sorted(xs)
        self.applied += 1
        out = np.empty(self.n, dtype=np.complex128)
        out[self.order] = ys
        return out

    __matmul__ = matvec

    # ---- solving ------------------------------------------------------------
    def preconditioner(self, kind='near'):
        """This operator's right preconditioner, built from the near
        matrix on first use and kept: ``'near'``, the sparse approximate
        inverse on the near matrix's pattern (:func:`precond.near_inverse`,
        the default), or ``'block'``, the inverse of each leaf box's own
        block (worse than none on the EFIE; kept for comparison)."""
        if kind not in self._precond:
            if self.near is None:
                raise ValueError('this operator was built without its near '
                                 'matrix (near=False)')
            build = {'near': precond.near_inverse,
                     'block': precond.block_diagonal}
            if kind not in build:
                raise ValueError('unknown preconditioner %r' % (kind,))
            t0 = time.time()
            self._precond[kind] = build[kind](self)
            self.times['preconditioner'] = time.time() - t0
            self.bytes['preconditioner'] = self._precond[kind].bytes
        return self._precond[kind]

    def solve(self, b, tol=1e-4, maxit=600, preconditioner='near',
              callback=None, restart=RESTART):
        """Solve ``Z x = b`` by GMRES (:func:`krylov.gmres`) to a relative
        residual ``tol``.

        ``preconditioner`` is ``'near'`` (default) or ``'block'`` (see
        :meth:`preconditioner`), ``None`` for none, or anything with
        ``m @ vector`` to apply on the right. ``restart`` is the length
        of a GMRES cycle (default ``RESTART``, 50); ``None`` is full
        GMRES, which keeps a vector for every iteration. Returns
        ``(x, its, resid)`` as :func:`krylov.gmres` does; ``its == maxit``
        means the tolerance was not reached.
        """
        m = preconditioner
        if isinstance(m, str):
            m = self.preconditioner(m)
        return krylov.gmres(self, b, tol=tol, maxit=maxit, m=m,
                            callback=callback, restart=restart)
