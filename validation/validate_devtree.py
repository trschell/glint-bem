# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The tree of the far pass on a CUDA device (src/devtree.py,
``mlfmm.Operator(device_tree=)``), against the NumPy far pass and the
compiled kernels.

Needs CuPy and a device, and the kernels built, which keep the leaf
steps; SKIPs without either. The NumPy code in mlfmm.py is the
reference, as it is for the kernels (``validate_matvec.py``, whose
operators keep the tree on the host).

Gates
-----
1. The device's three steps on boxes of random patterns against the
   kernels': up and down between 18 pairs of rules (odd and even numbers
   of rings, one ring, equal rules, a finer to a coarser), shifted and
   not, added and set, a level at once and in batches of as few boxes
   as one parent has children, and the step across; to 1e-12 in double
   and 5e-6 in single.
2. Selection (``mlfmm._tree_device``): ``device_tree`` comes before the
   environment; with nothing said the tree goes to a device, in either
   precision, and ``GLINT_GPU=0`` keeps it on the host. Without the
   kernels nothing goes.
3. Every level, radiated and received, on three bodies (a sphere on the
   CFIE, a half cylinder, a cube on the CFIE with a plate), with the
   patterns stored on the leaf rule and on a coarser one, with the
   device taking the tree from every level it can (the stored rule, the
   leaves, each level above): NumPy's to 1e-12 in double, and the far
   part to 1e-12. In single precision the far part is no further from
   the double-precision one than NumPy's own single is.
4. Small trees: one level; no far pair at all; none at the leaves but
   some above.
5. Memory. Held to less than the whole tree takes, the device takes the
   same levels with a smaller arena and goes through a level in
   batches, or takes fewer levels, and never more bytes than it was
   given; the far part is the same to 1e-12. Held to next to nothing it
   takes nothing and the kernels do it all.
6. The whole product is NumPy's to 1e-13, the same twice over, and does
   not depend on the product before it.
7. A solve through the device is NumPy's: the same iteration count and
   the same current, to 1e-10 in double and 1e-3 in single.
"""
import os
import sys
import types
import warnings

import numpy as np

import backend
import dense
import devtree
import excitation as exc
import kernels
import mlfmm
import planewave as pw
import surfmesh as tm
from formulation import Formulation

xp = None if os.environ.get('GLINT_GPU') == '0' else backend.device()
if xp is None:
    print('SKIP: no CUDA device (CuPy does not import, reports none, or '
          'GLINT_GPU=0)')
    sys.exit(0)
lib = kernels.library(False if os.environ.get('GLINT_KERNELS') == '0'
                      else None)
if lib is None or not lib.has_matvec:
    print('SKIP: the compiled kernels are not built (run make), or '
          'GLINT_KERNELS=0')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
print('   device: %s; kernels on %d threads'
      % (backend.name(xp), kernels.threads()))


def check(name, ok, detail=''):
    print('%-64s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def vector(n, seed=3):
    r = np.random.default_rng(seed)
    return r.standard_normal(n) + 1j * r.standard_normal(n)


# ---- 1: the steps, against the kernels' ---------------------------------------------
rng = np.random.default_rng(3)
worst = {np.complex64: 0.0, np.complex128: 0.0}
PAIRS = [(0, 1), (0, 2), (1, 0), (0, 0), (1, 1), (1, 2), (2, 3), (2, 4),
         (3, 4), (3, 5), (5, 8), (6, 8), (8, 13), (13, 20), (20, 33),
         (8, 6), (13, 8), (5, 5)]
for ctype in (np.complex64, np.complex128):
    mv = kernels.matvec(lib, ctype)
    rtype = np.float32 if ctype == np.complex64 else np.float64
    for a, b in PAIRS:
        src, dst = pw.Sphere(a), pw.Sphere(b)
        tables = mlfmm.Resampler(src, dst, rtype).tables()
        ts, td, mt, az = tables
        on_dev = (ts, td, xp.asarray(mt), xp.asarray(az))
        nbc, nbp = 23, 6
        parent = np.sort(rng.integers(0, nbp, nbc)).astype(np.int64)
        child = rng.permutation(nbc).astype(np.int64)
        child = child[np.argsort(parent[child], kind='stable')]
        cstart = np.searchsorted(parent[child],
                                 np.arange(nbp + 1)).astype(np.int64)
        octant = rng.integers(0, 8, nbc).astype(np.int64)
        f = (rng.standard_normal((nbc, 2) + src.shape)
             + 1j * rng.standard_normal((nbc, 2) + src.shape)).astype(ctype)
        g = (rng.standard_normal((nbp, 2) + dst.shape)
             + 1j * rng.standard_normal((nbp, 2) + dst.shape)).astype(ctype)
        sh = np.exp(1j * rng.uniform(0, 6.28, (8,) + dst.shape)).astype(ctype)
        most = int(np.diff(cstart).max())
        for boxes in (nbc, most + 1, most):     # at once, and in batches
            arena = xp.empty(devtree.step_reals(ts, td) * boxes, dtype=rtype)
            steps = devtree.Steps(xp, ctype, arena)
            for shifted in (True, False):
                ref = np.empty((nbp, 2) + dst.shape, dtype=ctype)
                mv.up(tables, cstart, child, octant, sh if shifted else None,
                      f, ref)
                out = xp.empty((nbp, 2) + dst.shape, dtype=ctype)
                steps.up(on_dev, xp.asarray(cstart), cstart,
                         xp.asarray(child.astype(np.int32)),
                         xp.asarray(octant.astype(np.uint8)),
                         xp.asarray(sh) if shifted else None, xp.asarray(f),
                         out)
                err = np.abs(out.get() - ref).max() / np.abs(ref).max()
                for add in (True, False):
                    start = (rng.standard_normal((nbc, 2) + src.shape)
                             + 0j).astype(ctype)
                    ref = start.copy()
                    mv.down(tables, parent, octant, sh if shifted else None,
                            add, g, ref)
                    out = xp.asarray(start)
                    steps.down(on_dev, xp.asarray(parent.astype(np.int32)),
                               xp.asarray(octant.astype(np.uint8)),
                               xp.asarray(sh) if shifted else None, add,
                               xp.asarray(g), out)
                    err = max(err, np.abs(out.get() - ref).max()
                              / np.abs(ref).max())
                worst[ctype] = max(worst[ctype], err)
    nb, nvec, npair = 40, 7, 300
    trans = (rng.standard_normal((nvec, 50)) + 1j
             * rng.standard_normal((nvec, 50))).astype(ctype)
    dest = np.sort(rng.integers(0, nb, npair))
    first = np.searchsorted(dest, np.arange(nb + 1)).astype(np.int64)
    srcb = rng.integers(0, nb, npair).astype(np.int64)
    vec = rng.integers(0, nvec, npair).astype(np.int64)
    pin = (rng.standard_normal((nb, 2, 5, 10)) + 1j
           * rng.standard_normal((nb, 2, 5, 10))).astype(ctype)
    ref = np.empty_like(pin)
    mv.translate(trans, first, srcb, vec, pin, ref)
    out = xp.empty(pin.shape, dtype=ctype)
    steps.translate(xp.asarray(trans), xp.asarray(first),
                    xp.asarray(srcb.astype(np.int32)),
                    xp.asarray(vec.astype(np.int32)), xp.asarray(pin), out)
    worst[ctype] = max(worst[ctype],
                       np.abs(out.get() - ref).max() / np.abs(ref).max())
check("the device's steps up, down and across, 18 pairs of rules: the "
      "kernels'", worst[np.complex128] < 1e-12 and worst[np.complex64] < 5e-6,
      'double %.1e, single %.1e' % (worst[np.complex128],
                                    worst[np.complex64]))

# ---- 2: selection -------------------------------------------------------------------
def chosen(want, ctype, env=None):
    old = os.environ.pop('GLINT_GPU', None)
    if env is not None:
        os.environ['GLINT_GPU'] = env
    try:
        return mlfmm._tree_device(types.SimpleNamespace(
            device_tree=want, ctype=ctype)) is not None
    finally:
        os.environ.pop('GLINT_GPU', None)
        if old is not None:
            os.environ['GLINT_GPU'] = old


c64, c128 = np.complex64, np.complex128
tiny = tm.RWG(tm.plate(0.9 * LAM, 0.9 * LAM, 9, 9))
plain = mlfmm.Operator(tiny, K, single=True, near=False, compiled=False,
                       device_tree=True)
plain.far(vector(tiny.n))
check('selection: the argument, then GLINT_GPU; a device if nothing said',
      chosen(True, c128) and not chosen(False, c64) and chosen(None, c64)
      and chosen(None, c128) and not chosen(None, c64, '0')
      and not chosen(None, c128, '0') and chosen(True, c64, '0')
      and chosen(None, c128, '1') and not chosen(False, c64, '1')
      and plain._compiled is None)

# ---- the bodies ---------------------------------------------------------------------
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


def on_device(rwg, choice, first=None, megabytes=None, **kw):
    """An operator whose tree goes to the device (from level ``first``,
    if given), applied once so that it is there."""
    op = mlfmm.Operator(rwg, K, formulation=choice, compiled=True,
                        device_tree=True, megabytes=megabytes, **kw)
    op.tree_first = first
    return op


# ---- 3: every level, from every level -------------------------------------------------
worst_level = worst_far = 0.0
worst_dev = worst_ref = 0.0
single_ok, tried = True, 0
for name, rwg, choice in bodies:
    for store in (None, 6):
        ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                             near=False, store=store)
        ref1 = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                              near=False, store=store, single=True)
        x = vector(rwg.n)
        xs = x[ref.order]
        keep = {}
        want = ref._far_sorted(xs, keep)
        e_ref = rel(ref1.far_sorted(xs), want)
        nlev = ref.tree.levels
        for first in range(-1 if store is not None else 0, nlev):
            op = on_device(rwg, choice, first, near=False, store=store)
            got = op.far_sorted(xs)
            work = op._compiled
            if work.dev is None or work.dev.first != first:
                fails.append('the device did not take the tree from the '
                             'level it was told to')
                continue
            for lev in range(nlev):
                there = lev >= max(first, 0)
                sent = work.dev.pats[lev].get() if there else work.pats[lev]
                recv = work.dev.recv[lev].get() if there else work.recv[lev]
                worst_level = max(worst_level,
                                  rel(sent, keep['radiated'][lev]),
                                  rel(recv, keep['received'][lev]))
            worst_far = max(worst_far, rel(got, want))
            op1 = on_device(rwg, choice, first, near=False, store=store,
                            single=True)
            e_dev = rel(op1.far_sorted(xs), want)
            single_ok = single_ok and e_dev < 2.0 * e_ref and e_ref < 1e-4
            worst_dev, worst_ref = max(worst_dev, e_dev), max(worst_ref,
                                                              e_ref)
            tried += 1
    print('   %-15s %5d unknowns, %d levels, orders %s'
          % (name, rwg.n, nlev, [s.order for s in ref.spheres]))
check('every level, radiated and received, from every level, %d trees'
      % tried, worst_level < 1e-12 and worst_far < 1e-12,
      'levels %.1e, the far part %.1e' % (worst_level, worst_far))
check('single precision: no further from double than NumPy is', single_ok,
      'device %.1e, NumPy %.1e' % (worst_dev, worst_ref))

# ---- 4: small trees -----------------------------------------------------------------
def both(rwg):
    op = on_device(rwg, None)
    ref = mlfmm.Operator(rwg, K, compiled=False, near=op.near)
    return op, ref


small = tm.RWG(tm.plate(0.9 * LAM, 0.2 * LAM, 9, 2))        # no level between
none = tm.RWG(tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6))          # no far pair
apart = tm.RWG(tm.concatenate([
    tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6),
    tm.plate(0.4 * LAM, 0.4 * LAM, 6, 6, center=(3.1 * LAM, 0.0, 0.0))]))
op, ref = both(small)
x = vector(small.n)
err = rel(op.far(x), ref.far(x))
op0, ref0 = both(none)
x0 = vector(none.n)
op2, ref2 = both(apart)
x2 = vector(apart.n)
err2 = rel(op2.far(x2), ref2.far(x2))
pairs = [len(f[0]) for f in op2.tree.far]
check('one level; no far pair at all; none at the leaves but some above',
      op.tree.levels == 1 and op._compiled.dev is not None and err < 1e-12
      and op0.tree.levels == 0 and not np.any(op0.far(x0))
      and rel(op0 @ x0, ref0 @ x0) < 1e-14 and pairs[0] == 0
      and pairs[-1] > 0 and op2._compiled.dev is not None and err2 < 1e-12,
      '%.1e, %.1e (pairs by level %s)' % (err, err2, pairs))

# ---- 5: memory ------------------------------------------------------------------------
x = vector(sphere.n)
whole = on_device(sphere, on_sphere, near=False, store=6)
want = whole.far(x)
st = dict(whole.tree_stats)
rest = st['bytes'] - st['arena']
# room for the levels and a third of the arena: batches
tight = on_device(sphere, on_sphere, near=False, store=6,
                  megabytes=(rest + st['arena'] // 3) / 1e6)
e_tight = rel(tight.far(x), want)
# room for half of the levels: fewer of them
fewer = on_device(sphere, on_sphere, near=False, store=6,
                  megabytes=0.5 * rest / 1e6)
e_fewer = rel(fewer.far(x), want)
# next to nothing
nothing = on_device(sphere, on_sphere, near=False, store=6, megabytes=1e-3)
e_none = rel(nothing.far(x), want)
ts_, fs_ = tight.tree_stats, fewer.tree_stats
check('held to less memory: batches, then fewer levels, then none',
      st['first'] == -1 and ts_['first'] == -1
      and ts_['arena'] < st['arena'] and ts_['bytes'] <= ts_['budget']
      and fs_['first'] > -1 and fs_['bytes'] <= fs_['budget']
      and nothing._compiled.dev is None and not nothing.tree_stats
      and max(e_tight, e_fewer, e_none) < 1e-12,
      'first %d, %d, %d; arena %.1f, %.1f MB; apart %.1e, %.1e, %.1e'
      % (st['first'], ts_['first'], fs_['first'], st['arena'] / 1e6,
         ts_['arena'] / 1e6, e_tight, e_fewer, e_none))

# ---- 6: the whole product -------------------------------------------------------------
worst = 0.0
same = True
for name, rwg, choice in bodies:
    op = on_device(rwg, choice, store=6)
    ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                         near=op.near, store=6)
    x, other = vector(rwg.n), vector(rwg.n, 11)
    first = op @ x
    op @ other
    again = op @ x
    same = same and np.array_equal(first, again)
    worst = max(worst, rel(first, ref @ x))
check("the whole product: NumPy's, and the same after another",
      worst < 1e-13 and same, '%.1e' % worst)

# ---- 7: a solve -----------------------------------------------------------------------
ve, vm = exc.plane_wave(sphere, K, [0, 0, 1], [1, 0, 0])
b = dense.combine(ve, vm, on_sphere.weight)
ref = mlfmm.Operator(sphere, K, formulation=on_sphere, compiled=False,
                     store=6)
x_ref, its_ref, _ = ref.solve(b)
op = on_device(sphere, on_sphere, store=6, near=ref.near)
x_dev, its_dev, _ = op.solve(b)
op1 = mlfmm.Operator(sphere, K, formulation=on_sphere, compiled=True,
                     store=6, single=True)
x_one, its_one, _ = op1.solve(b)
check("a solve through the device: NumPy's",
      its_dev == its_ref and rel(x_dev, x_ref) < 1e-10 and its_one == its_ref
      and rel(x_one, x_ref) < 1e-3 and op._compiled.dev is not None
      and op1._compiled.dev is not None,
      '%d iterations, current %.1e apart; single %d, %.1e'
      % (its_dev, rel(x_dev, x_ref), its_one, rel(x_one, x_ref)))

if fails:
    print('FAIL: ' + '; '.join(fails))
    sys.exit(1)
print('PASS')
