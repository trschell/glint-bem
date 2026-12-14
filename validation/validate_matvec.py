# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The compiled matvec (src/matvec.f90, src/kernels.py) against the
NumPy far pass it is a second implementation of.

Needs the library (``make``); SKIPs without. The NumPy code of
src/mlfmm.py is the reference throughout: it is held to the dense oracle
by validate_mlfmm.py and validate_mlfmm_cfie.py, and the kernels are held
to it here. Every operator here keeps the tree of its far pass on the
host (``device_tree=False``), so that it is the kernels that are tried;
the same steps on a device are validate_devtree.py's.

Gates
-----
1. The resampling without an FFT (``Resampler.tables``: each azimuthal
   parity by a matrix in theta and one in phi over half the circle),
   worked out in NumPy, is ``Resampler.up`` and ``Resampler.down`` to
   1e-12, between the rules the levels use, between equal rules and from
   a finer rule to a coarser one.
2. What every box radiates and what it receives, level by level, by the
   kernels against NumPy, in double precision, to 1e-12 of each level's
   norm: a sphere on the CFIE, a half cylinder on the EFIE, and a cube on
   the CFIE with a plate on the EFIE over it, each with the patterns
   stored on the leaf rule and on a coarser one (the lift).
3. The far part, the whole product and the product with the near
   inverse on the same bodies, in double: to 1e-12, 1e-13 and 1e-14.
4. In single precision the kernels and NumPy round differently. Each is
   held to the double result, and the kernels may not be further from
   it than twice what NumPy is.
5. Odd trees: one without a level between the leaves and the top, one
   without any far pair at all, and two small plates far apart, whose
   leaf level has no far pair while the levels above have.
6. ``kernels.Csr`` against SciPy for the matrices the solver applies:
   the near matrix, the near inverse, the near inverse thinned by cells
   and the block diagonal, in both precisions and with 64-bit indices:
   1e-14.
7. One thread and all of them give the same product, bit for bit; and a
   product does not depend on the one before it (the level arrays are
   kept between products).
8. A solve through the kernels is NumPy's: the same iteration count and
   the same current to 1e-9 in double, and in single the same count and
   the current to 1e-4.
9. Selection: ``compiled=False`` uses none of the kernels.
10. The solver holds the BLAS to one thread while it iterates on an
    operator the kernels apply, and puts back what was there (a threaded
    BLAS woken between two products takes the cores from the kernels'
    threads: ``krylov``). Not tested where the BLAS cannot be asked.

The resampling with an FFT, which the upper levels use
(``glint_fft_up_*``, ``mlfmm.FFT_ORDER``):

11. The two FFT kernels on boxes of random patterns are ``Resampler.up``
    and ``Resampler.down`` summed over the children, shifted and not,
    added and set: to 1e-12 in double and 5e-6 in single, between rules
    with odd and even numbers of rings, with rings of lengths that
    factor into 2, 3, 5 and 7 and of lengths that do not (primes 11, 17,
    29 and 197), between equal rules and from a finer to a coarser.
12. ``smooth_order``: never below the order asked, rings with no prime
    factor above 7, and no lower order has them.
13. The operator with every step by FFT (``fft_order=0``): gates 2 to 4
    again, and the kernels took that route; on the same bodies the
    default takes it nowhere.
14. Only the levels an FFT step is between have their orders raised, and
    raising them leaves the product no further from the oracle's.
15. With FFT steps too: one thread and all of them, bit for bit, and a
    solve that is NumPy's.

The kernels by parity take each ring with its image in the equator
through the step in theta (``fold_theta``, src/matvec.f90):

16. The two of them on boxes of random patterns, as gate 11 has the FFT
    kernels: to 1e-12 in double and 5e-6 in single, between rules with
    odd and even numbers of rings in every combination, rules of one
    ring and of two, the rules the levels use, equal rules and a finer
    to a coarser. And rules whose rings are not mirrored are refused,
    for either route.
"""
import os
import sys
import types
import warnings

import numpy as np

import dense
import excitation as exc
import farfield as ff
import kernels
import mlfmm
import planewave as pw
import precond
import surfmesh as tm
import threads
from formulation import Formulation

lib = kernels.library(False if os.environ.get('GLINT_KERNELS') == '0'
                      else None)
if lib is None or not lib.has_matvec:
    print('SKIP: the compiled kernels are not built (run make), or '
          'GLINT_KERNELS=0')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
print('   kernels on %d threads' % kernels.threads())


def check(name, ok, detail=''):
    print('%-64s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# ---- 1: the resampling without an FFT -------------------------------------------
def by_tables(res, f, down=False):
    """``res.up(f)`` (or ``res.down(f)``) from ``res.tables()``."""
    ts, td, mt, az = res.tables()
    out = None
    for par, sign in ((0, 1.0), (1, -1.0)):
        theta, phi = mt[par].T, az[par].T          # (td, ts) each
        if down:
            part = theta.T @ (f[..., :td] + sign * f[..., td:]) @ phi
        else:
            part = theta @ (f[..., :ts] + sign * f[..., ts:]) @ phi.T
        both = np.concatenate([part, sign * part], axis=-1)
        out = both if out is None else out + both
    return out


rng = np.random.default_rng(7)
worst_up = worst_down = 0.0
for a, b in ((6, 8), (8, 13), (13, 20), (20, 33), (33, 57), (8, 8), (10, 8)):
    src, dst = pw.Sphere(a), pw.Sphere(b)
    res = mlfmm.Resampler(src, dst)
    f = rng.standard_normal((3,) + src.shape) \
        + 1j * rng.standard_normal((3,) + src.shape)
    h = rng.standard_normal((3,) + dst.shape) \
        + 1j * rng.standard_normal((3,) + dst.shape)
    worst_up = max(worst_up, rel(by_tables(res, f), res.up(f)))
    worst_down = max(worst_down, rel(by_tables(res, h, True), res.down(h)))
check("the resampling by parity, without an FFT: the Resampler's",
      worst_up < 1e-12 and worst_down < 1e-12,
      'up %.1e, down %.1e' % (worst_up, worst_down))

# ---- the bodies ------------------------------------------------------------------
A = LAM
half = tm.RWG(tm.cylinder_arc(1.5 * A, 3 * A,
                              int(round(np.pi * 1.5 * A / (0.1 * LAM))), 30))
mixed = tm.RWG(tm.concatenate([
    tm.box(2 * LAM, 1.5 * LAM, LAM, 20, 15, 10),
    tm.plate(1.5 * LAM, LAM, 15, 10,
             center=(0.2 * LAM, 0.1 * LAM, 0.83 * LAM))]))
sphere = tm.RWG(tm.icosphere(1.5 * LAM, 18))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_mixed = Formulation(mixed, K, cfie='closed')
    on_sphere = Formulation(sphere, K, cfie='all')
bodies = (('sphere', sphere, on_sphere), ('half cylinder', half, None),
          ('cube and plate', mixed, on_mixed))


def pair(rwg, choice, **kw):
    """The operator with the kernels and without, sharing a near
    matrix."""
    ker = mlfmm.Operator(rwg, K, formulation=choice, compiled=True, **kw,
                         device_tree=False)
    ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                         near=ker.near, **kw, device_tree=False)
    return ker, ref


def vector(n, seed=3):
    r = np.random.default_rng(seed)
    return r.standard_normal(n) + 1j * r.standard_normal(n)


# ---- 2, 3: double precision, step by step and whole --------------------------------
worst_level = worst_far = worst_all = worst_inv = 0.0
kept = {}
for name, rwg, choice in bodies:
    for store in (None, 6):
        ker, ref = pair(rwg, choice, store=store)
        x = vector(rwg.n)
        xs = x[ker.order]
        keep = {}
        far_ref = ref._far_sorted(xs, keep)
        far_ker = ker.far_sorted(xs)
        work = ker._compiled
        for lev in range(ker.tree.levels):
            worst_level = max(worst_level,
                              rel(work.pats[lev], keep['radiated'][lev]),
                              rel(work.recv[lev], keep['received'][lev]))
        worst_far = max(worst_far, rel(far_ker, far_ref))
        worst_all = max(worst_all, rel(ker @ x, ref @ x))
        m_ker, m_ref = ker.preconditioner(), ref.preconditioner()
        if m_ker._csr is None or m_ref._csr is not None:
            fails.append('the near inverse is not applied as asked')
        worst_inv = max(worst_inv, rel(m_ker @ x, m_ref @ x))
        if store is None:
            kept[name] = (ker, ref, x)
    print('   %-15s %5d unknowns, %d levels, orders %s%s'
          % (name, rwg.n, ker.tree.levels, [s.order for s in ker.spheres],
             '' if choice is None else ', %d on the CFIE'
             % int(np.sum(choice.weight != 1.0))))
check('every level, radiated and received, three bodies, lift and none',
      worst_level < 1e-12, '%.1e' % worst_level)
check('the far part, the product and the near inverse, in double',
      worst_far < 1e-12 and worst_all < 1e-13 and worst_inv < 1e-14,
      '%.1e, %.1e, %.1e' % (worst_far, worst_all, worst_inv))

# ---- 4: single precision -----------------------------------------------------------
worst_ker = worst_ref = 0.0
ok = True
for name, rwg, choice in bodies:
    for store in (None, 6):
        ker, ref = pair(rwg, choice, store=store, single=True)
        exact = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                               store=store, near=False, device_tree=False)
        x = vector(rwg.n)
        want = exact.far(x)
        e_ker, e_ref = rel(ker.far(x), want), rel(ref.far(x), want)
        ok = ok and e_ker < 2.0 * e_ref and e_ref < 1e-4
        worst_ker, worst_ref = max(worst_ker, e_ker), max(worst_ref, e_ref)
check('single precision: no further from double than NumPy is', ok,
      'kernels %.1e, NumPy %.1e' % (worst_ker, worst_ref))

# ---- 5: small trees -------------------------------------------------------------------
small = tm.RWG(tm.plate(0.9 * LAM, 0.2 * LAM, 9, 2))        # no level between
tiny = tm.RWG(tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6))          # no far pair
ker, ref = pair(small, None)
x = vector(small.n)
err = rel(ker.far(x), ref.far(x))
ker0, ref0 = pair(tiny, None)
x0 = vector(tiny.n)
apart = tm.RWG(tm.concatenate([
    tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6),
    tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6, center=(3.1 * LAM, 0.0, 0.0))]))
ker2, ref2 = pair(apart, None)
x2 = vector(apart.n)
err2 = rel(ker2.far(x2), ref2.far(x2))
pairs = [len(f[0]) for f in ker2.tree.far]
check('one level; no far pair at all; none at the leaves but some above',
      ker.tree.levels == 1 and err < 1e-12 and ker0.tree.levels == 0
      and not np.any(ker0.far(x0)) and rel(ker0 @ x0, ref0 @ x0) < 1e-14
      and pairs[0] == 0 and pairs[-1] > 0 and err2 < 1e-12,
      '%.1e, %.1e (pairs by level %s)' % (err, err2, pairs))

# ---- 6: sparse products ------------------------------------------------------------------
worst = 0.0
count = 0
for single in (False, True):
    op = mlfmm.Operator(mixed, K, formulation=on_mixed, compiled=True,
                        single=single, device_tree=False)
    mats = [op.near, op.preconditioner().mat,
            precond.near_inverse(op, limit=30).mat,
            precond.block_diagonal(op).mat]
    x = vector(mixed.n)
    for mat in mats:
        want = mat @ x
        worst = max(worst, rel(kernels.Csr(lib, mat).apply(x), want))
        wide = types.SimpleNamespace(
            shape=mat.shape, data=mat.data, indptr=mat.indptr,
            indices=mat.indices.astype(np.int64))
        worst = max(worst, rel(kernels.Csr(lib, wide).apply(x), want))
        count += 1
        if not kernels.Csr.fits(lib, mat):
            fails.append('a matrix of the solver does not suit the kernels')
check("sparse products, %d matrices, 32- and 64-bit indices: SciPy's" % count,
      worst < 1e-14, '%.1e' % worst)

# ---- 7: threads, and one product after another -----------------------------------------
ker, ref, x = kept['cube and plate']
m = ker.preconditioner()
most = kernels.threads()
kernels.set_threads(1)
one, one_m = ker @ x, m @ x
kernels.set_threads(most)
many, many_m = ker @ x, m @ x
check('one thread and %d: the same product, bit for bit' % most,
      kernels.threads() == most and np.array_equal(one, many)
      and np.array_equal(one_m, many_m))
ker @ vector(mixed.n, seed=11)
check('a product does not depend on the one before it',
      np.array_equal(ker @ x, many))

# ---- 8: a solve ----------------------------------------------------------------------------
rhat, that, phat = ff.directions(np.radians(60.0), np.radians(20.0))
ve, vm = exc.plane_wave(mixed, K, -rhat, that)
v = dense.combine(ve, vm, on_mixed.weight)
xk, it_k, _ = ker.solve(v)
xn, it_n, _ = ref.solve(v)
err = rel(xk, xn)
ker4, ref4 = pair(mixed, on_mixed, single=True)
xk4, it_k4, _ = ker4.solve(v)
xn4, it_n4, _ = ref4.solve(v)
err4 = rel(xk4, xn4)
check("a solve through the kernels: NumPy's",
      it_k == it_n and err < 1e-9 and it_k4 == it_n4 and err4 < 1e-4
      and ker.applied > 0 and ker.seconds['across'] > 0.0,
      '%d iterations, current %.1e apart; single %d, %.1e'
      % (it_k, err, it_k4, err4))

# ---- 9: selection ----------------------------------------------------------------------------
check('compiled=False uses none of the kernels',
      ref.lib is None and ref._compiled is None and not ref._near_csr
      and ref.preconditioner()._csr is None and ker._compiled is not None
      and bool(ker._near_csr))

# ---- 10: the BLAS during a solve -------------------------------------------------------------
before = threads.get()
if before is None:
    print('   the BLAS cannot be asked for its threads: not tested')
else:
    during_ker, during_ref = set(), set()
    ker.solve(v, callback=lambda j, r: during_ker.add(threads.get()))
    ref.solve(v, callback=lambda j, r: during_ref.add(threads.get()))
    check('the BLAS on one thread while the kernels iterate, then as before',
          ker.blas_threads == 1 and ref.blas_threads is None
          and during_ker == {1} and during_ref == {before}
          and threads.get() == before,
          '%d before and after, %s during; without the kernels %s'
          % (before, sorted(during_ker), sorted(during_ref)))

# ---- 11: the FFT kernels against the Resampler ---------------------------------------------
if not lib.has_fft:
    fails.append('the library has no FFT kernels: run make')
    print('FAIL: the library was built before the FFT kernels: run make')
    sys.exit(1)


def against_resampler(pairs, fft, seed):
    """How far the two kernels of a route, with an FFT or by parity, are
    from ``Resampler.up`` and ``Resampler.down`` on boxes of random
    patterns: summed over the children, shifted and not, added and set.
    The worst for each precision, and the number of pairs of rules and
    precisions."""
    rng = np.random.default_rng(seed)
    worst = {np.complex128: 0.0, np.complex64: 0.0}
    count = 0
    for ctype, rtype in ((np.complex128, np.float64),
                         (np.complex64, np.float32)):
        mv = kernels.matvec(lib, ctype)
        up, down = (mv.fft_up, mv.fft_down) if fft else (mv.up, mv.down)
        for a, b in pairs:
            src, dst = pw.Sphere(a), pw.Sphere(b)
            res = mlfmm.Resampler(src, dst)
            tables = mlfmm.Resampler(src, dst, rtype)
            tables = tables.fft_tables(mv.fft_outs) if fft else tables.tables()
            f = rng.standard_normal((5, 2) + src.shape) \
                + 1j * rng.standard_normal((5, 2) + src.shape)
            h = rng.standard_normal((2, 2) + dst.shape) \
                + 1j * rng.standard_normal((2, 2) + dst.shape)
            sh = np.exp(1j * rng.uniform(0.0, 6.28, (8,) + dst.shape))
            child = np.array([3, 0, 4, 1, 2], dtype=np.int64)
            cstart = np.array([0, 3, 5], dtype=np.int64)
            parent = np.array([0, 1, 1, 0, 0], dtype=np.int64)
            octant = np.array([0, 7, 3, 5, 1], dtype=np.int64)
            base = rng.standard_normal((5, 2) + src.shape) + 0j
            fc, hc, shc = (np.ascontiguousarray(z, dtype=ctype)
                           for z in (f, h, sh))
            for shift, shc_ in ((sh, shc), (None, None)):
                want = np.zeros((2, 2) + dst.shape, dtype=np.complex128)
                for c in range(5):
                    want[parent[c]] += res.up(f[c]) * (
                        1.0 if shift is None else shift[octant[c]])
                got = np.empty((2, 2) + dst.shape, dtype=ctype)
                up(tables, cstart, child, octant, shc_, fc, got)
                worst[ctype] = max(worst[ctype], rel(got, want))
                want = np.stack([res.down(h[parent[c]] * (
                    1.0 if shift is None else shift[octant[c]].conj()))
                    for c in range(5)])
                got = base.astype(ctype)
                down(tables, parent, octant, shc_, True, hc, got)
                worst[ctype] = max(worst[ctype], rel(got - base, want))
                got = np.full((5, 2) + src.shape, 7.0, dtype=ctype)
                down(tables, parent, octant, shc_, False, hc, got)
                worst[ctype] = max(worst[ctype], rel(got, want))
            count += 1
    return worst, count


worst, count = against_resampler(
    ((6, 8), (8, 13), (13, 20), (20, 33), (33, 57), (8, 8), (9, 14),
     (14, 23), (23, 35), (10, 8), (59, 104), (104, 196)), True, 17)
check("the two FFT kernels, %d pairs of rules and precisions: the Resampler's"
      % count, worst[np.complex128] < 1e-12 and worst[np.complex64] < 5e-6,
      'double %.1e, single %.1e' % (worst[np.complex128],
                                    worst[np.complex64]))

# ---- 12: smooth orders ---------------------------------------------------------------------------


def is_smooth(order):
    rest = order + 1
    for p in (2, 3, 5, 7):
        while rest % p == 0:
            rest //= p
    return rest == 1


ok = True
for order in range(1, 1200):
    up = mlfmm.smooth_order(order)
    ok = ok and up >= order and is_smooth(up) and not any(
        is_smooth(o) for o in range(order, up))
plan = mlfmm._fft_plan(2 * (mlfmm.smooth_order(730) + 1))[0]
check('smooth_order: the least order not below with rings of 2, 3, 5 and 7',
      ok and set(plan.tolist()) <= {2, 3, 4, 5, 7}
      and int(np.prod(plan)) == 1470,
      '730 to %d, rings of %s' % (mlfmm.smooth_order(730), plan.tolist()))

# ---- 13: the operator with every step by FFT -----------------------------------------------------
worst_level = worst_far = worst_all = 0.0
worst_ker = worst_ref = 0.0
took_it = idle = ok = True
kept_fft = {}
for name, rwg, choice in bodies:
    for store in (None, 6):
        ker, ref = pair(rwg, choice, store=store, fft_order=0)
        x = vector(rwg.n)
        xs = x[ker.order]
        keep = {}
        far_ref = ref._far_sorted(xs, keep)
        far_ker = ker.far_sorted(xs)
        work = ker._compiled
        took_it = took_it and len(work.fft) > 0 and all(work.fft)
        for lev in range(ker.tree.levels):
            worst_level = max(worst_level,
                              rel(work.pats[lev], keep['radiated'][lev]),
                              rel(work.recv[lev], keep['received'][lev]))
        worst_far = max(worst_far, rel(far_ker, far_ref))
        worst_all = max(worst_all, rel(ker @ x, ref @ x))
        if store is None:
            kept_fft[name] = (ker, ref, x)
        # single precision, held to the double result
        ker4, ref4 = pair(rwg, choice, store=store, single=True, fft_order=0)
        want = ref.far(x)
        e_ker, e_ref = rel(ker4.far(x), want), rel(ref4.far(x), want)
        ok = ok and e_ker < 2.0 * e_ref and e_ref < 1e-4
        worst_ker, worst_ref = max(worst_ker, e_ker), max(worst_ref, e_ref)
    plain = kept[name][0]
    idle = idle and not any(plain._compiled.fft) and not any(plain.fft)
check('every step by FFT: every level, the far part and the product',
      worst_level < 1e-12 and worst_far < 1e-12 and worst_all < 1e-13,
      '%.1e, %.1e, %.1e' % (worst_level, worst_far, worst_all))
check('every step by FFT, single precision: no further than NumPy is', ok,
      'kernels %.1e, NumPy %.1e' % (worst_ker, worst_ref))
check('the kernels took the FFT route when told to, and by default did not',
      took_it and idle)

# ---- 14: which levels have their orders raised ---------------------------------------------------
strip = tm.RWG(tm.plate(8.0 * LAM, 0.5 * LAM, 80, 5))
z = dense.assemble(strip, K)
x = vector(strip.n)
want = z @ x
plain = mlfmm.Operator(strip, K, compiled=True, fft_order=np.inf,
                       device_tree=False)
some = mlfmm.Operator(strip, K, compiled=True, fft_order=20, near=plain.near,
                      device_tree=False)
some_ref = mlfmm.Operator(strip, K, compiled=False, fft_order=20,
                          near=plain.near, device_tree=False)
orders = [sph.order for sph in plain.spheres]
raised = [sph.order for sph in some.spheres]
e_plain, e_some = rel(plain @ x, want), rel(some @ x, want)
check('orders raised only where an FFT step is, and the product no worse',
      orders == [8, 13, 20, 33] and raised == [8, 13, 20, 34]
      and some.fft == [False, False, True] and not any(plain.fft)
      and some._compiled.fft == [False, False, True]
      and raised == [sph.order for sph in some_ref.spheres]
      and rel(some @ x, some_ref @ x) < 1e-13
      and e_some < 1.2 * e_plain and e_plain < 1e-3,
      'orders %s to %s; from the oracle %.1e and %.1e'
      % (orders, raised, e_plain, e_some))

# ---- 15: threads and a solve, with FFT steps -----------------------------------------------------
ker, ref, x = kept_fft['cube and plate']
kernels.set_threads(1)
one = ker @ x
kernels.set_threads(most)
many = ker @ x
xk, it_k, _ = ker.solve(v)
xn, it_n, _ = ref.solve(v)
check('with FFT steps: one thread and %d bit for bit, and a solve NumPy\'s'
      % most, np.array_equal(one, many) and it_k == it_n
      and rel(xk, xn) < 1e-9,
      '%d iterations, current %.1e apart' % (it_k, rel(xk, xn)))

# ---- 16: the kernels by parity, the rings folded, against the Resampler ----------------------------
worst, count = against_resampler(
    ((0, 1), (1, 2), (2, 3), (2, 4), (3, 4), (3, 5), (6, 8), (8, 13),
     (13, 20), (20, 33), (33, 57), (57, 104), (0, 0), (8, 8), (10, 8),
     (13, 8), (1, 0)), False, 23)
check("the two kernels by parity, %d pairs of rules and precisions: the "
      "Resampler's" % count,
      worst[np.complex128] < 1e-12 and worst[np.complex64] < 5e-6,
      'double %.1e, single %.1e' % (worst[np.complex128],
                                    worst[np.complex64]))
# a rule whose rings are not mirrored: the nodes of a rule moved to one side
skew = types.SimpleNamespace(shape=pw.Sphere(8).shape, wmu=pw.Sphere(8).wmu,
                             mu=np.sort(0.9 * pw.Sphere(8).mu + 0.05))
refused = 0
for make in (lambda r: r.tables(), lambda r: r.fft_tables(6)):
    for src, dst in ((skew, pw.Sphere(13)), (pw.Sphere(6), skew)):
        try:
            make(mlfmm.Resampler(src, dst))
        except ValueError:
            refused += 1
check('rules whose rings are not mirrored in the equator are refused',
      refused == 4, '%d of 4' % refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
