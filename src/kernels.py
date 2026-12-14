# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The compiled kernels (src/kernels.f90, src/matvec.f90), if they have
been built.

``make`` at the top of the repository builds ``src/libglint_kernels.so``
with gfortran and OpenMP; this module loads it through ctypes. The
kernels are a second implementation, in Fortran, of what the NumPy code
computes. For setting up the near matrix (:mod:`dense`, :mod:`potint`):

``near``
    the blocks of singular and nearly singular triangle pairs
    (:func:`dense._near_group`);
``fill``
    the near matrix from them: every other pair by the product rule
    (:func:`dense._far_pairs`), and every block added into the rows it
    belongs to.

For the rest of the setup, in the precision the operator is held in:

``patterns``
    every function's pattern about the centre of its leaf box, and what
    the CFIE rows receive with (``planewave.rwg_patterns`` and
    ``planewave.cfie_receive`` as :class:`mlfmm.Operator` uses them);
``near_inverse``
    the preconditioner (:func:`precond.near_inverse`). Its
    factorisations are LAPACK's ``zgesv``, SciPy's own copy, handed to
    the kernel as a pointer (:func:`lapack_gesv`): nothing is linked,
    and without that pointer the Python code builds it as before.

And for applying the operator (:mod:`mlfmm`), in the same precision
(:class:`Matvec`):

``aggregate``, ``up``, ``translate``, ``down``, ``test``
    the steps of the far pass (``mlfmm.Operator._far_sorted``);
``fft_up``, ``fft_down``
    the steps up and down between the upper levels, resampled with an
    FFT round the rings where ``up`` and ``down`` use none;
:class:`Csr`
    a sparse matrix times a vector: the near matrix and the
    preconditioner.

The NumPy code is the reference and the fallback: without the library
everything runs as it did, and ``validation/validate_kernels.py``,
``validation/validate_setup.py`` and ``validation/validate_matvec.py``
hold the kernels to it.

Selection (:func:`library`)
---------------------------
A caller's argument first (True: the kernels or an error; False: NumPy),
then the environment: ``GLINT_KERNELS=0`` is NumPy, ``GLINT_KERNELS=1``
the kernels or an error, and otherwise the kernels if the library is
there. They use every hardware thread unless ``OMP_NUM_THREADS`` says
otherwise, and give the same result whatever the number.

A library built from sources older than this module takes other
arguments (``glint_interface``): it is left alone, with a warning to
run ``make``, and NumPy does the work.
"""
import ctypes
import os
import warnings

import numpy as np

_lib = None             # the library once loaded; False once known absent
_INTERFACE = 2          # the form of the arguments (kernels.f90,
                        # glint_interface): a library of another is stale
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     'libglint_kernels.so')
_F8 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_I8 = np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')
_F4 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
_C8 = np.ctypeslib.ndpointer(np.complex64, flags='C_CONTIGUOUS')
_C16 = np.ctypeslib.ndpointer(np.complex128, flags='C_CONTIGUOUS')
_i8, _f8, _int = ctypes.c_int64, ctypes.c_double, ctypes.c_int


def _load():
    global _lib
    if _lib is None:
        try:
            lib = ctypes.CDLL(_PATH)
        except OSError:
            _lib = False
            return None
        # a library built from older sources takes other arguments
        if (not hasattr(lib, 'glint_interface')
                or lib.glint_interface() != _INTERFACE):
            warnings.warn('%s was built from older sources and is not used; '
                          'run make to rebuild it' % _PATH, stacklevel=3)
            _lib = False
            return None
        lib.glint_threads.restype = _int
        lib.glint_set_threads.restype = None
        lib.glint_set_threads.argtypes = [_int]
        lib.glint_near.restype = None
        lib.glint_near.argtypes = [
            _i8, _F8, _F8, _F8, _F8, _F8, _F8,          # nt, tv .. elen
            _i8, _I8, _I8,                               # npair, pp, qq
            _i8, _F8, _F8, _i8, _F8, _F8,                # the two rules
            _f8, _f8, _int, _int, _int, _C16, _C16]
        lib.glint_fill.restype = None
        lib.glint_fill.argtypes = [
            _i8, _i8, _i8, _i8,                          # nt, n, nbox, slots
            _F8, _F8, _F8, _F8, _F8,                     # tv, cen, u, nrm, elen
            _I8, _I8, _F8, _F8,                          # tri_fun, sign, weights
            _I8, _I8, _I8,                               # fbox, rank, start
            _i8, _I8, _I8, _I8, _I8, _I8,                # near boxes, indptr
            _i8, _I8, _I8,                               # triangles by box
            _i8, _I8, _I8, _C16,                         # near pairs
            _i8, _I8, _C16,                              # rows that differ
            _i8, _F8, _F8, _f8, _f8,                     # the product rule
            _int, ctypes.c_void_p, _i8]
        _declare_matvec(lib)
        _declare_setup(lib)
        _lib = lib
    return _lib or None


def _declare_setup(lib):
    """The argument types of the setup kernels beside the near matrix,
    in both precisions; ``lib.has_setup`` says whether the library has
    them."""
    lib.has_setup = hasattr(lib, 'glint_patterns_s')
    if not lib.has_setup:
        return
    for tag, cx in (('s', _C8), ('d', _C16)):
        fn = getattr(lib, 'glint_patterns_' + tag)
        fn.restype = None
        fn.argtypes = [
            _i8, _i8, _i8, _i8, _i8, _i8,                # nt .. slots, kk, nq
            _F8, _F8, _I8, _I8,                          # tv, nrm, tri_fun, sign
            _I8, _I8, _I8, _I8, _F8,                     # tri_p .. loc_m, elen
            _I8, _I8, _I8, _I8, _F8,                     # fbox .. start, centre
            _F8, _F8, _F8, _F8, _F8, _f8,                # the two rules, k
            _F8, _I8, _i8, cx, cx]                       # weight, rrow, nr
        fn = getattr(lib, 'glint_inverse_' + tag)
        fn.restype = None
        fn.argtypes = [_i8, _i8, _I8, _i8, _I8, _I8, _I8, _I8, _I8, cx,
                       ctypes.c_void_p, cx, ctypes.POINTER(_i8)]


def _declare_matvec(lib):
    """The argument types of the matvec kernels, in both precisions. A
    library built before they existed has none; ``lib.has_matvec`` says
    which."""
    lib.has_matvec = hasattr(lib, 'glint_aggregate_s')
    if not lib.has_matvec:
        return
    for tag, cx, re in (('s', _C8, _F4), ('d', _C16, _F8)):
        for name, args in (
                ('aggregate', [_i8, _i8, _i8, _I8, cx, _C16, cx]),
                ('test', [_i8, _i8, _i8, _I8, cx, _i8, _I8, cx, cx, _C16]),
                ('translate', [_i8, _i8, _i8, cx, _i8, _I8, _I8, _I8, cx,
                               cx]),
                ('up', [_i8, _i8, _i8, _i8, re, re, _I8, _I8, _int, _I8, cx,
                        cx, cx]),
                ('down', [_i8, _i8, _i8, _i8, re, re, _I8, _int, _I8, cx,
                          _int, cx, cx]),
                ('csr', [_i8, _I8, _int, ctypes.c_void_p, cx, _C16, _C16])):
            fn = getattr(lib, 'glint_%s_%s' % (name, tag))
            fn.restype = None
            fn.argtypes = args
    # the resampling with an FFT, for the upper levels (a library built
    # before it existed resamples them by parity as it does the others)
    lib.has_fft = hasattr(lib, 'glint_fft_up_s')
    if not lib.has_fft:
        return
    lib.glint_fft_outs_s.restype = _int
    lib.glint_fft_outs_d.restype = _int
    for tag, cx, re in (('s', _C8, _F4), ('d', _C16, _F8)):
        rules = [_i8] * 6 + [_i8, _I8, re, _i8, _I8, re,     # the two plans
                             _i8, _I8, _I8, _I8, re,          # the modes
                             _i8, re, _i8, re]                # theta
        for name, args in (
                ('fft_up', rules + [_I8, _I8, _int, _I8, cx, cx, cx]),
                ('fft_down', rules + [_I8, _int, _I8, cx, _int, cx, cx])):
            fn = getattr(lib, 'glint_%s_%s' % (name, tag))
            fn.restype = None
            fn.argtypes = args


def library(want=None):
    """The loaded library, or None for NumPy; see the module docstring."""
    if want is None:
        env = os.environ.get('GLINT_KERNELS', '')
        if env == '0':
            return None
        want = True if env == '1' else None
    if want is False:
        return None
    lib = _load()
    if lib is None and want:
        raise RuntimeError('the compiled kernels were asked for and %s is '
                           'not there, or was built from older sources: run '
                           'make' % _PATH)
    return lib


def threads():
    """How many threads the kernels use (0 without the library)."""
    lib = _load()
    return int(lib.glint_threads()) if lib else 0


def set_threads(count):
    """Use ``count`` threads in the kernels from here on."""
    lib = _load()
    if lib:
        lib.glint_set_threads(int(count))


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _i(a):
    return np.ascontiguousarray(a, dtype=np.int64)


class Geometry(object):
    """The arrays of a ``dense._Geom`` as the kernels want them."""

    def __init__(self, g):
        self.nt = int(g.nt)
        self.tv, self.c, self.area = _f(g.tv), _f(g.c), _f(g.area)
        self.n, self.u, self.len = _f(g.n), _f(g.u), _f(g.len)


def near(lib, geo, pp, qq, bary, w, bi, wi, k, eta, want_e, want_m, is_self):
    """Blocks ``(E, M)`` of near pairs sharing one outer rule, each
    ``(pairs, 3, 3)`` or None: :func:`dense._near_group`."""
    pp, qq = _i(pp), _i(qq)
    bary, w, bi, wi = _f(bary), _f(w), _f(bi), _f(wi)
    e = np.zeros((len(pp), 3, 3), dtype=np.complex128)
    m = np.zeros((len(pp), 3, 3) if want_m else (1, 3, 3),
                 dtype=np.complex128)
    lib.glint_near(geo.nt, geo.tv, geo.c, geo.area, geo.n, geo.u, geo.len,
                   len(pp), pp, qq, len(w), bary, w, len(wi), bi, wi,
                   float(k), float(eta), int(bool(want_e)),
                   int(bool(want_m)), int(bool(is_self)), e, m)
    return (e if want_e else None), (m if want_m else None)


def fill(lib, geo, tri_fun, tri_sign, w_tri, w_fun, fbox, rank, start, nb,
         run, block_off, row_len, indptr, tb_tri, tstart, near_bounds, near_q,
         near_blk, mix_start, mix_blk, bo, ww, k, eta, data):
    """Fill ``data``, the values of the near matrix (complex64 or
    complex128, in the layout of :func:`mlfmm.near_matrix`), from the
    near blocks and the product rule ``(bo, ww)``.

    ``w_tri`` is ``dense.row_weights`` of ``w_fun``, the EFIE's share in
    each function's row. The near blocks come weighted with it, except
    those of a triangle whose rows differ (``w_tri < 0``): they are the
    EFIE's, and the MFIE's of such a triangle's pairs are ``mix_blk``,
    in the same order from ``mix_start[p]``."""
    if data.dtype not in (np.complex64, np.complex128):
        raise TypeError('the near matrix is complex64 or complex128')
    near_blk = np.ascontiguousarray(near_blk, dtype=np.complex128)
    mix_blk = np.ascontiguousarray(mix_blk, dtype=np.complex128)
    lib.glint_fill(
        geo.nt, len(fbox), len(start) - 1, tri_fun.shape[2], geo.tv, geo.c,
        geo.u, geo.n, geo.len, _i(tri_fun), _i(tri_sign), _f(w_tri),
        _f(w_fun), _i(fbox), _i(rank), _i(start), len(nb), _i(nb), _i(run),
        _i(block_off), _i(row_len), _i(indptr), len(tb_tri), _i(tb_tri),
        _i(tstart), len(near_q), _i(near_bounds), _i(near_q), near_blk,
        len(mix_blk), _i(mix_start), mix_blk, len(bo), _f(bo), _f(ww),
        float(k), float(eta), int(data.dtype == np.complex64),
        data.ctypes.data_as(ctypes.c_void_p), data.size)


# ---------------------------------------------------------------------------
# the rest of the setup
# ---------------------------------------------------------------------------
def setup(lib):
    """``lib`` if it has the setup kernels beside the near matrix, else
    None (no library, or one built before they existed)."""
    return lib if lib is not None and lib.has_setup else None


def patterns(lib, rwg, tree, sphere, bary, wq, k, weight, rrow, pat, rpat):
    """Fill ``pat``, ``(n, 2 K)`` in box order, with the patterns of the
    functions of ``rwg`` on ``sphere`` about the centres of their leaf
    boxes, integrated with the triangle rule ``(bary, wq)``; and
    ``rpat`` with what the CFIE rows receive with, the row of box-order
    function ``i`` being ``rrow[i]`` where that is not negative
    (``weight``: the EFIE's share of each function's row, in the basis's
    order). ``rpat=None``: no CFIE rows."""
    mesh = rwg.mesh
    n = rwg.n
    rank = np.empty(n, dtype=np.int64)
    rank[tree.order] = np.arange(n)
    if rpat is None:
        weight, rrow = np.ones(n), np.full(n, -1, dtype=np.int64)
        nr, rpat = 0, pat[:1]
    else:
        nr = len(rpat)
    fn = (lib.glint_patterns_s if pat.dtype == np.complex64
          else lib.glint_patterns_d)
    fn(mesh.nt, n, len(tree.start) - 1, rwg.slots, len(sphere), len(wq),
       _f(mesh.tv), _f(mesh.normal), _i(rwg.tri_fun), _i(rwg.tri_sign),
       _i(rwg.tri_p),
       _i(rwg.loc_p), _i(rwg.tri_m), _i(rwg.loc_m), _f(rwg.length),
       _i(tree.box), _i(tree.order), rank, _i(tree.start),
       _f(tree.centre(0)), _f(sphere.khat), _f(sphere.theta_hat),
       _f(sphere.phi_hat), _f(bary), _f(wq), float(k), _f(weight), _i(rrow),
       nr, pat, rpat)


_gesv = []              # [pointer] once looked for; [None] if not to be had
_GESV = (b'void (int *, int *, __pyx_t_double_complex *, int *, int *, '
         b'__pyx_t_double_complex *, int *, int *)')


def lapack_gesv():
    """The address of LAPACK's ``zgesv`` as SciPy has it loaded
    (``scipy.linalg.cython_lapack``, which exports it for compiled
    callers), or None if it is not there under the signature expected.
    The kernels call it from their own threads, so the BLAS under it
    wants to be on one thread meanwhile (``threads.blas(1)``)."""
    if not _gesv:
        found = None
        try:
            import scipy.linalg.cython_lapack as lapack
            capsule = lapack.__pyx_capi__['zgesv']
            api = ctypes.pythonapi
            api.PyCapsule_GetName.restype = ctypes.c_char_p
            api.PyCapsule_GetName.argtypes = [ctypes.py_object]
            api.PyCapsule_GetPointer.restype = ctypes.c_void_p
            api.PyCapsule_GetPointer.argtypes = [ctypes.py_object,
                                                 ctypes.c_char_p]
            name = api.PyCapsule_GetName(capsule)
            if name == _GESV:
                found = api.PyCapsule_GetPointer(capsule, name)
        except Exception:
            found = None
        _gesv.append(found)
    return _gesv[0]


def near_inverse(lib, gesv, near, start, nb, run, block_off, row_len):
    """The values of the near inverse on the near matrix's pattern
    (:func:`precond.near_inverse`), in the near matrix's precision, with
    ``gesv`` from :func:`lapack_gesv`. ``nb``, ``run``, ``block_off``
    and ``row_len`` are the layout of the near matrix
    (``mlfmm.Tree.layout``)."""
    data = np.empty(near.nnz, dtype=near.dtype)
    failed = _i8(0)
    fn = (lib.glint_inverse_s if near.dtype == np.complex64
          else lib.glint_inverse_d)
    fn(len(start) - 1, near.shape[0], _i(start), len(nb), _i(nb), _i(run),
       _i(block_off), _i(row_len), _i(near.indptr), near.data, gesv, data,
       ctypes.byref(failed))
    if failed.value:
        raise np.linalg.LinAlgError(
            'the near matrix is singular on the group of leaf box %d'
            % (failed.value - 1))
    return data


# ---------------------------------------------------------------------------
# applying the operator
# ---------------------------------------------------------------------------
class Matvec(object):
    """The far-pass kernels for an operator held in ``ctype``
    (``np.complex64`` or ``np.complex128``). The arrays they are given
    must be C-contiguous and of that precision (its real kind for the
    resampling tables), int64 where they are indices, and complex128
    where they are vectors of the iteration."""

    def __init__(self, lib, ctype):
        tag = 's' if np.dtype(ctype) == np.complex64 else 'd'
        self.ctype = np.dtype(ctype)
        for name in ('aggregate', 'test', 'translate', 'up', 'down'):
            setattr(self, '_' + name, getattr(lib, 'glint_%s_%s' % (name,
                                                                    tag)))
        self.has_fft = lib.has_fft
        if lib.has_fft:
            self._fft_up = getattr(lib, 'glint_fft_up_' + tag)
            self._fft_down = getattr(lib, 'glint_fft_down_' + tag)
            # how many rings the kernels' matrix in theta gives at once
            self.fft_outs = int(getattr(lib, 'glint_fft_outs_' + tag)())

    def aggregate(self, start, pat, x, out):
        """``out[b] = sum of x[i] pat[i]`` over the functions of box
        ``b``, ``start[b]:start[b + 1]``."""
        self._aggregate(len(pat), len(start) - 1, pat.shape[1], start, pat,
                        x, out)

    def test(self, start, pat, rrow, rpat, g, y):
        """``y[i] = sum conj(p) g[box of i]``, ``p`` being ``rpat[rrow[i]]``
        or, where ``rrow[i] < 0``, ``pat[i]``. ``rpat=None``: none."""
        nr = 0 if rpat is None else len(rpat)
        if rpat is None:
            rpat = pat[:1]
        self._test(len(pat), len(start) - 1, pat.shape[1], start, pat, nr,
                   rrow, rpat, g, y)

    def translate(self, trans, fstart, fsrc, fvec, pin, pout):
        """``pout[d] = sum of trans[fvec[p]] * pin[fsrc[p]]`` over ``p`` in
        ``fstart[d]:fstart[d + 1]``; ``trans`` is ``(translators, K)``."""
        self._translate(len(pin), trans.shape[1], len(trans), trans,
                        len(fsrc), fstart, fsrc, fvec, pin, pout)

    def up(self, tables, cstart, child, octant, shift, pin, pout):
        """``pout[o]`` is the sum over the boxes ``c`` in
        ``child[cstart[o]:cstart[o + 1]]`` of ``pin[c]`` resampled by
        ``tables`` (:meth:`mlfmm.Resampler.tables`) and multiplied by
        ``shift[octant[c]]`` (``shift=None``: by nothing)."""
        ts, td, mt, az = tables
        self._up(len(pin), len(pout), ts, td, mt, az, cstart, child,
                 int(shift is not None), octant,
                 pout[:1] if shift is None else shift, pin, pout)

    def down(self, tables, parent, octant, shift, accumulate, pin, pout):
        """The transpose of :meth:`up`: ``pin[parent[c]]`` times
        ``conj(shift[octant[c]])``, taken back down, is added to
        ``pout[c]`` (``accumulate``) or put there."""
        ts, td, mt, az = tables
        self._down(len(pout), len(pin), ts, td, mt, az, parent,
                   int(shift is not None), octant,
                   pin[:1] if shift is None else shift, int(accumulate), pin,
                   pout)

    @staticmethod
    def _rules(tables, theta):
        """The leading arguments of the two FFT kernels, from
        :meth:`mlfmm.Resampler.fft_tables`; ``theta`` is the pair of
        matrices in theta the kernel is to use."""
        ts, ns, td, nd, (facs, tws), (facd, twd), nm, js, jd, wt = tables[:10]
        (nbs, bs), (nba, ba) = theta
        return (ts, ns, td, nd, len(facs), facs, tws, len(facd), facd, twd,
                js.shape[1], nm, js, jd, wt, nbs, bs, nba, ba)

    def fft_up(self, tables, cstart, child, octant, shift, pin, pout):
        """:meth:`up` with an FFT round the rings: the same sum, with
        ``tables`` from :meth:`mlfmm.Resampler.fft_tables` made for
        ``fft_outs``."""
        self._fft_up(len(pin), len(pout), *self._rules(tables, tables[10]),
                     cstart, child, int(shift is not None), octant,
                     pout[:1] if shift is None else shift, pin, pout)

    def fft_down(self, tables, parent, octant, shift, accumulate, pin, pout):
        """:meth:`down` with an FFT round the rings, the transpose of
        :meth:`fft_up`."""
        self._fft_down(len(pout), len(pin), *self._rules(tables, tables[11]),
                       parent, int(shift is not None), octant,
                       pin[:1] if shift is None else shift, int(accumulate),
                       pin, pout)


def matvec(lib, ctype):
    """The far-pass kernels of ``lib`` for ``ctype``, or None if there
    are none (no library, or one built before they existed)."""
    if lib is None or not lib.has_matvec:
        return None
    return Matvec(lib, ctype)


class Csr(object):
    """A SciPy CSR matrix applied by the kernels: :meth:`apply` is
    ``mat @ x`` for a complex vector, the products formed and summed in
    double whatever the matrix is held in, as SciPy does. Rows are shared
    among the threads."""

    def __init__(self, lib, mat):
        self.n = mat.shape[0]
        self.cols = mat.shape[1]
        self.data = mat.data
        self.indices = mat.indices
        self.indptr = np.ascontiguousarray(mat.indptr, dtype=np.int64)
        self.wide = int(mat.indices.dtype == np.int64)
        self._fn = (lib.glint_csr_s if mat.data.dtype == np.complex64
                    else lib.glint_csr_d)

    @staticmethod
    def fits(lib, mat):
        """Whether ``mat`` can be applied by ``lib``."""
        return (lib is not None and lib.has_matvec
                and getattr(mat, 'format', None) == 'csr'
                and mat.data.dtype in (np.complex64, np.complex128)
                and mat.indices.dtype in (np.int32, np.int64)
                and mat.data.flags.c_contiguous
                and mat.indices.flags.c_contiguous)

    def apply(self, x):
        x = np.ascontiguousarray(x, dtype=np.complex128)
        if len(x) != self.cols:
            raise ValueError('the vector has %d entries, the matrix %d '
                             'columns' % (len(x), self.cols))
        y = np.empty(self.n, dtype=np.complex128)
        self._fn(self.n, self.indptr, self.wide, self.indices.ctypes.data,
                 self.data, x, y)
        return y
