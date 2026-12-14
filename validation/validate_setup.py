# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The compiled leaf patterns and near inverse (src/setup.f90,
src/kernels.py) against the Python code they are a second implementation
of.

Needs the library (``make``); SKIPs without. The references are
``planewave.rwg_patterns`` and ``planewave.cfie_receive`` as
``mlfmm.Operator`` uses them without the kernels, held to brute force by
validate_translation.py and validate_mlfmm_cfie.py, and
``precond.near_inverse`` in Python, held by validate_precond.py.

Gates
-----
1. ``Tree.layout`` is the layout of the near matrix: its row lengths
   give the matrix's row pointers, and each row holds the functions of
   the touching boxes in turn.
2. The leaf patterns, and the patterns the CFIE rows receive with, by
   the kernel against NumPy, in double precision to 1e-13: a sphere on
   the CFIE, a half cylinder on the EFIE, a cube on the CFIE with a
   plate on the EFIE over it, and a plate whose mesh is squeezed towards
   one side, so that boxes hold from a dozen functions to over a
   hundred; on the leaf rule and on a coarser one, with the triangle
   rule of degree 5 and of degree 7.
3. In single precision both round a pattern once, from double: 1e-6.
4. The near inverse by the kernel against the Python build on the same
   four bodies, in both precisions: the same pattern, the values to
   1e-12 (both are LAPACK's ``zgesv`` on the same numbers). Not tested,
   here or in gates 5 to 8, where SciPy does not hand out a pointer to
   LAPACK; the Python build is then what is used.
5. The kernel's inverse uses the near matrix's index arrays and counts
   only its values as its own.
6. One thread and all of them give the same patterns and the same
   inverse, bit for bit.
7. Where the kernel does not apply the Python build is used and gives
   the same: no pointer to LAPACK, another precision asked for, the
   inverse thinned by cells (``limit=``).
8. A near matrix that is singular on a group is an error, not a wrong
   answer.
9. An operator and a solve with everything compiled are NumPy's: the
   same iteration count, the current to 1e-9.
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

lib = kernels.library(False if os.environ.get('GLINT_KERNELS') == '0'
                      else None)
if kernels.setup(lib) is None:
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


# ---- the bodies ------------------------------------------------------------------
A = LAM
half = tm.RWG(tm.cylinder_arc(1.5 * A, 3 * A,
                              int(round(np.pi * 1.5 * A / (0.1 * LAM))), 30))
mixed = tm.RWG(tm.concatenate([
    tm.box(2 * LAM, 1.5 * LAM, LAM, 20, 15, 10),
    tm.plate(1.5 * LAM, LAM, 15, 10,
             center=(0.2 * LAM, 0.1 * LAM, 0.83 * LAM))]))
sphere = tm.RWG(tm.icosphere(1.5 * LAM, 18))
flat = tm.plate(2 * LAM, 2 * LAM, 40, 20)
vv = flat.v.copy()                      # squeeze the mesh towards x = -lambda
vv[:, 0] = -LAM + 2 * LAM * ((vv[:, 0] + LAM) / (2 * LAM)) ** 2.5
squeezed = tm.RWG(tm.TriMesh(vv, flat.t))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_mixed = Formulation(mixed, K, cfie='closed')
    on_sphere = Formulation(sphere, K, cfie='all')
bodies = (('sphere', sphere, on_sphere), ('half cylinder', half, None),
          ('cube and plate', mixed, on_mixed), ('squeezed plate', squeezed,
                                                None))


def pair(rwg, choice, **kw):
    """The operator with the kernels and without, sharing a near
    matrix."""
    ker = mlfmm.Operator(rwg, K, formulation=choice, compiled=True, **kw)
    ref = mlfmm.Operator(rwg, K, formulation=choice, compiled=False,
                         near=ker.near, **kw)
    return ker, ref


# ---- 1: the layout ------------------------------------------------------------------
ok = True
for name, rwg, choice in bodies:
    tree = mlfmm.Tree(rwg.mesh.v[rwg.edge].mean(axis=1), 0.25 * LAM)
    near = mlfmm.near_matrix(rwg, K, tree, formulation=choice,
                             dtype=np.complex64)
    count, nb, run, block_off, row_len = tree.layout()
    indptr = np.concatenate([[0], np.cumsum(np.repeat(row_len, count))])
    ok = ok and np.array_equal(indptr, near.indptr)
    for b in np.random.default_rng(5).choice(len(count), 20, replace=False):
        cols = near.indices[near.indptr[tree.start[b]]:
                            near.indptr[tree.start[b] + 1]]
        for p in range(run[b], run[b + 1]):
            want = np.arange(tree.start[nb[p]], tree.start[nb[p] + 1])
            ok = ok and np.array_equal(
                cols[block_off[p]:block_off[p] + len(want)], want)
check("Tree.layout: the near matrix's rows, block by block", ok)

# ---- 2, 3: the patterns -----------------------------------------------------------------
worst = worst_r = worst_single = 0.0
spread = None
for name, rwg, choice in bodies:
    for store, degree in ((None, 5), (6, 5), (6, 7)):
        ker, ref = pair(rwg, choice, store=store, degree=degree)
        worst = max(worst, rel(ker.pat, ref.pat))
        if (ker.rpat is None) != (ref.rpat is None):
            fails.append('the CFIE rows of %s' % name)
        elif ref.rpat is not None:
            worst_r = max(worst_r, rel(ker.rpat, ref.rpat))
    ker4, ref4 = pair(rwg, choice, store=6, single=True)
    worst_single = max(worst_single, rel(ker4.pat, ref4.pat))
    if ref4.rpat is not None:
        worst_single = max(worst_single, rel(ker4.rpat, ref4.rpat))
    if rwg is squeezed:
        per_box = np.diff(ker.tree.start)
        spread = (int(per_box.min()), int(per_box.max()))
    print('   %-15s %5d unknowns%s'
          % (name, rwg.n, '' if choice is None else ', %d on the CFIE'
             % int(np.sum(choice.weight != 1.0))))
check("leaf patterns, four bodies, three rules: NumPy's",
      worst < 1e-13 and worst_r < 1e-13,
      '%.1e, the CFIE rows %.1e' % (worst, worst_r))
check('... the squeezed plate has boxes of very different sizes',
      spread[1] > 10 * spread[0], '%d to %d functions' % spread)
check('single precision: rounded once, as NumPy does', worst_single < 1e-6,
      '%.1e' % worst_single)

# ---- 4, 5: the near inverse ----------------------------------------------------------------
gesv = kernels.lapack_gesv()
if gesv is None:
    print('   SciPy hands out no pointer to LAPACK: the near inverse is '
          "the Python build's, and its kernel is not tested")
else:
    worst = 0.0
    same = shared = True
    sizes = None
    kept = {}
    for name, rwg, choice in bodies:
        for single in (False, True):
            ker, ref = pair(rwg, choice, single=single)
            m_ker, m_ref = ker.preconditioner(), ref.preconditioner()
            same = (same
                    and np.array_equal(m_ker.mat.indices, m_ref.mat.indices)
                    and np.array_equal(m_ker.mat.indptr, m_ref.mat.indptr)
                    and m_ker.mat.dtype == m_ref.mat.dtype)
            worst = max(worst, rel(m_ker.mat.data, m_ref.mat.data))
            shared = (shared
                      and np.shares_memory(m_ker.mat.indices, ker.near.indices)
                      and m_ker.bytes == m_ker.mat.data.nbytes
                      and not np.shares_memory(m_ref.mat.indices,
                                               ref.near.indices)
                      and m_ref.bytes > m_ref.mat.data.nbytes)
            if not single:
                kept[name] = (ker, ref)
        if rwg is squeezed:
            groups = ker.tree.layout()[4]
            sizes = (int(groups.min()), int(groups.max()))
    check("near inverse, four bodies, both precisions: the Python build's",
          same and worst < 1e-12, '%.1e' % worst)
    check('... the squeezed plate has groups of very different sizes',
          sizes[1] > 5 * sizes[0], '%d to %d functions' % sizes)
    check("it uses the near matrix's index arrays and counts its values",
          shared)

    # ---- 6: threads ---------------------------------------------------------------------------
    ker, ref = kept['cube and plate']
    most = kernels.threads()
    kernels.set_threads(1)
    one = mlfmm.Operator(mixed, K, formulation=on_mixed, compiled=True,
                         near=ker.near)
    one_m = precond.near_inverse(one)
    kernels.set_threads(most)
    check('one thread and %d: the same patterns and inverse, bit for bit'
          % most,
          kernels.threads() == most and np.array_equal(one.pat, ker.pat)
          and np.array_equal(one.rpat, ker.rpat)
          and np.array_equal(one_m.mat.data, ker.preconditioner().mat.data))

    # ---- 7: where the kernel does not apply -----------------------------------------------------
    want = ker.preconditioner().mat
    kernels._gesv[:] = [None]              # as if SciPy had no pointer
    plain = precond.near_inverse(ker)
    kernels._gesv[:] = [gesv]
    other = precond.near_inverse(ker, dtype=np.complex64)
    thin_k = precond.near_inverse(ker, limit=30)
    thin_r = precond.near_inverse(ref, limit=30)
    check('no pointer, another precision, thinned: the Python build',
          not np.shares_memory(plain.mat.indices, ker.near.indices)
          and rel(plain.mat.data, want.data) < 1e-12
          and other.mat.dtype == np.complex64
          and rel(other.mat.data, want.data) < 1e-6
          and rel(thin_k.mat.data, thin_r.mat.data) < 1e-12,
          '%.1e, %.1e, %.1e' % (rel(plain.mat.data, want.data),
                                rel(other.mat.data, want.data),
                                rel(thin_k.mat.data, thin_r.mat.data)))

    # ---- 8: a singular group -----------------------------------------------------------------------
    broken = mlfmm.Operator(mixed, K, formulation=on_mixed, compiled=True,
                            near=ker.near.copy())
    lo = broken.near.indptr[broken.tree.start[3]]
    hi = broken.near.indptr[broken.tree.start[4]]
    broken.near.data[lo:hi] = 0.0          # the rows of one box
    try:
        precond.near_inverse(broken)
        raised = False
    except np.linalg.LinAlgError:
        raised = True
    check('a singular group is an error', raised)

# ---- 9: a solve -----------------------------------------------------------------------------------
rhat, that, phat = ff.directions(np.radians(60.0), np.radians(20.0))
ve, vm = exc.plane_wave(mixed, K, -rhat, that)
v = dense.combine(ve, vm, on_mixed.weight)
all_ker = mlfmm.Operator(mixed, K, formulation=on_mixed, compiled=True)
all_ref = mlfmm.Operator(mixed, K, formulation=on_mixed, compiled=False,
                         device=False)
xk, it_k, _ = all_ker.solve(v)
xn, it_n, _ = all_ref.solve(v)
err = rel(xk, xn)
check("set up and solved by the kernels: NumPy's solve",
      it_k == it_n and err < 1e-9 and all_ref.lib is None,
      '%d iterations, current %.1e apart' % (it_k, err))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
