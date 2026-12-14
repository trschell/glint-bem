# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The compiled kernels on meshes with junctions (src/kernels.f90,
src/setup.inc) against the NumPy code.

Needs the library (``make``); SKIPs without. Two of the kernels read
which functions a triangle has on each of its edges: ``fill``, which
shares the blocks of the triangle pairs out to the rows and columns of
the near matrix, and ``patterns``, which sums each function's pattern
over its triangles. At a junction an edge of a triangle has two
functions, and where the CFIE meets the EFIE there a triangle has rows
of both kinds, whose blocks ``fill`` has to keep apart. The reference is
the NumPy code, which ``validate_junction.py`` holds to the oracle.

The bodies, at 10 GHz and lambda/10: a plate 2.4 wavelengths square with
a fin (EFIE); two plates of 2 wavelengths through each other, four
triangles to an edge where they cross (EFIE); and a box 1.2 wavelengths
on a side with a fin on its lid, with a wall across its inside, and with
a second box against it, the CFIE on what is closed.

Gates
-----
1. The near matrix by the kernels is NumPy's: 1e-12 in double precision,
   1e-6 in single, on all five. Three of them have triangles with rows
   of both kinds (12, 48 and 40). Measured 2026-12-14: 1.5e-15 and
   1.1e-7.
2. The leaf patterns, and those the CFIE rows receive with: 1e-13 in
   double, 1e-6 in single, on the leaf rule and stored at order 6.
   Measured: 3.5e-16 and 2.9e-16.
3. The near inverse by the kernel is the Python build's (1e-12; both are
   LAPACK's ``zgesv`` on the same numbers, and here they came out the
   same to the last bit). Not tested where SciPy hands out no pointer
   to LAPACK.
4. One thread and all of them: the same near matrix, patterns and
   inverse, bit for bit.
5. The product through the kernels is the product through NumPy (1e-11
   in double; 1e-4 in single, each against its own). Measured: 5.1e-15
   and 1.3e-6.
6. Set up and solved with everything as it comes (the kernels, and the
   tree on a device where there is one): NumPy's solve, the same
   iterations and the current to 1e-9, for the EFIE on the plate with a
   fin and the CFIE on the box with one. Measured: 25 and 16
   iterations, 8.8e-14 and 7.3e-14.
"""
import os
import sys
import warnings

import numpy as np

import dense
import excitation as exc
import farfield as ff
import kernels
import mlfmm
import precond
import surfmesh as tm
from formulation import Formulation
from junction_shapes import box_fin, box_wall, cross, tee, two_boxes

lib = kernels.library(False if os.environ.get('GLINT_KERNELS') == '0'
                      else None)
if kernels.setup(lib) is None:
    print('SKIP: the compiled kernels are not built (run make), or '
          'GLINT_KERNELS=0')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
rng = np.random.default_rng(29)
print('   kernels on %d threads' % kernels.threads())


def check(name, ok, detail=''):
    print('%-64s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def on_closed(rwg):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Formulation(rwg, K, cfie='closed')


bodies = []
for name, mesh, cfie in (
        ('plate and fin', tee(2.4 * LAM, 24, h=0.25), False),
        ('crossed plates', cross(2.0 * LAM, 20), False),
        ('box and fin', box_fin(1.2 * LAM, 12, h=0.25), True),
        ('box and wall', box_wall(1.2 * LAM, 12), True),
        ('two boxes', two_boxes(1.0 * LAM, 10), True)):
    rwg = tm.RWG(mesh)
    choice = on_closed(rwg) if cfie else None
    both = 0 if choice is None else int(
        (dense.row_weights(rwg, choice.weight) < 0).sum())
    bodies.append((name, rwg, choice))
    print('   %-15s %5d unknowns, %3d on junction edges%s'
          % (name, rwg.n, rwg.junction.sum(),
             '' if choice is None else '; %d on the CFIE, %d triangles with '
             'rows of both kinds' % (np.sum(choice.weight != 1.0), both)))


def pair(rwg, choice, **kw):
    """The operator with the kernels and without, sharing a near
    matrix; the tree on the host for both."""
    ker = mlfmm.Operator(rwg, K, formulation=choice, compiled=True,
                         device_tree=False, **kw)
    ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                         near=ker.near, device_tree=False, **kw)
    return ker, ref


# ---- 1: the near matrix ---------------------------------------------------------
worst = worst_single = 0.0
for name, rwg, choice in bodies:
    tree = mlfmm.Tree(rwg.mesh.v[rwg.edge].mean(axis=1), 0.25 * LAM)
    for dtype in (np.complex128, np.complex64):
        got = mlfmm.near_matrix(rwg, K, tree, formulation=choice, dtype=dtype,
                                compiled=True, device=False)
        ref = mlfmm.near_matrix(rwg, K, tree, formulation=choice, dtype=dtype,
                                compiled=False, device=False)
        if not (np.array_equal(got.indices, ref.indices)
                and np.array_equal(got.indptr, ref.indptr)):
            fails.append('the pattern of the near matrix of %s' % name)
        err = rel(got.data, ref.data)
        if dtype == np.complex128:
            worst = max(worst, err)
        else:
            worst_single = max(worst_single, err)
check("the near matrix by the kernels: NumPy's, five bodies",
      worst < 1e-12 and worst_single < 1e-6,
      '%.1e; single %.1e' % (worst, worst_single))

# ---- 2: the patterns ---------------------------------------------------------------
worst = worst_r = worst_single = 0.0
kept = {}
for name, rwg, choice in bodies:
    for store in (None, 6):
        ker, ref = pair(rwg, choice, store=store)
        worst = max(worst, rel(ker.pat, ref.pat))
        if (ker.rpat is None) != (ref.rpat is None):
            fails.append('the CFIE rows of %s' % name)
        elif ref.rpat is not None:
            worst_r = max(worst_r, rel(ker.rpat, ref.rpat))
        if store is None:
            kept[name] = (ker, ref)
    ker4, ref4 = pair(rwg, choice, store=6, single=True)
    worst_single = max(worst_single, rel(ker4.pat, ref4.pat))
    if ref4.rpat is not None:
        worst_single = max(worst_single, rel(ker4.rpat, ref4.rpat))
    kept[name] += (ker4, ref4)
check("leaf patterns, two rules: NumPy's", worst < 1e-13 and worst_r < 1e-13,
      '%.1e, the CFIE rows %.1e' % (worst, worst_r))
check('... and in single precision', worst_single < 1e-6,
      '%.1e' % worst_single)

# ---- 3: the near inverse -----------------------------------------------------------
gesv = kernels.lapack_gesv()
if gesv is None:
    print('   SciPy hands out no pointer to LAPACK: the near inverse is '
          "the Python build's, and its kernel is not tested")
else:
    worst = 0.0
    same = True
    for name, rwg, choice in bodies:
        ker, ref = kept[name][:2]
        m_ker, m_ref = ker.preconditioner(), ref.preconditioner()
        # the kernel's build is the one that shares the near matrix's
        # index arrays: that the two are two builds
        same = (same and np.array_equal(m_ker.mat.indices, m_ref.mat.indices)
                and np.array_equal(m_ker.mat.indptr, m_ref.mat.indptr)
                and np.shares_memory(m_ker.mat.indices, ker.near.indices)
                and not np.shares_memory(m_ref.mat.indices, ref.near.indices))
        worst = max(worst, rel(m_ker.mat.data, m_ref.mat.data))
    check("the near inverse by the kernel: the Python build's",
          same and worst < 1e-12, '%.1e' % worst)

# ---- 4: threads ------------------------------------------------------------------------
name, rwg, choice = bodies[2]                       # the box with a fin
ker = kept[name][0]
most = kernels.threads()
kernels.set_threads(1)
one = mlfmm.Operator(rwg, K, formulation=choice, compiled=True,
                     device_tree=False)
one_m = precond.near_inverse(one)
kernels.set_threads(most)
check('one thread and %d: the same, bit for bit' % most,
      kernels.threads() == most and np.array_equal(one.near.data,
                                                   ker.near.data)
      and np.array_equal(one.pat, ker.pat)
      and np.array_equal(one.rpat, ker.rpat)
      and np.array_equal(one_m.mat.data, ker.preconditioner().mat.data),
      'near matrix, patterns and inverse of the %s' % name)

# ---- 5: the product ----------------------------------------------------------------------
worst = worst_single = 0.0
for name, rwg, choice in bodies:
    ker, ref, ker4, ref4 = kept[name]
    x = rng.standard_normal(rwg.n) + 1j * rng.standard_normal(rwg.n)
    worst = max(worst, rel(ker.matvec(x), ref.matvec(x)))
    worst_single = max(worst_single, rel(ker4.matvec(x), ref4.matvec(x)))
check("the product through the kernels: NumPy's",
      worst < 1e-11 and worst_single < 1e-4,
      '%.1e; single %.1e' % (worst, worst_single))

# ---- 6: solved ------------------------------------------------------------------------------
rhat, that, phat = ff.directions(np.radians(50.0), np.radians(25.0))
for name, rwg, choice in (bodies[0], bodies[2]):
    ve, vm = exc.plane_wave(rwg, K, -rhat, that)
    v = ve if choice is None else dense.combine(ve, vm, choice.weight)
    all_ker = mlfmm.Operator(rwg, K, formulation=choice, compiled=True)
    all_ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                             device=False, device_tree=False)
    xk, it_k, _ = all_ker.solve(v)
    xn, it_n, _ = all_ref.solve(v)
    err = rel(xk, xn)
    check("%s, set up and solved by the kernels: NumPy's" % name,
          it_k == it_n and err < 1e-9 and all_ref.lib is None,
          '%d iterations, current %.1e apart; tree on %s'
          % (it_k, err, all_ker.tree_stats.get('name', 'the host')))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
