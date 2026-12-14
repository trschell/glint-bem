# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The compiled kernels (src/kernels.f90, src/kernels.py) against the
NumPy code they are a second implementation of.

Needs the library (``make``); SKIPs without. The NumPy code of
src/dense.py and src/potint.py is the reference throughout: it is held
to brute force by validate_potint.py and validate_dense.py, and the
kernels are held to it here.

Gates
-----
1. Selection. A caller's argument comes before ``GLINT_KERNELS``, which
   is 0 for NumPy and 1 for the kernels or an error.
2. The blocks of singular and nearly singular pairs (``kernels.near``
   against ``dense._near_group``), for every way two triangles can
   touch and for close ones that do not, with the default rules and the
   oracle's, on a cube with a plate over it and on a sphere: the EFIE's
   to 1e-12 and the MFIE's to 1e-10. Measured 2026-12-11: 4e-15 and
   5e-13.
3. The near matrix by the kernels (the near pairs, the product rule for
   the others, every block placed) against NumPy's, in double
   precision: a half cylinder on the EFIE, a cube on the CFIE with a
   plate on the EFIE, a sphere on the CFIE, and a plate whose mesh is
   squeezed towards one side (edges from 0.0002 to 0.16 wavelengths),
   so that boxes hold from a dozen functions to over a hundred. The
   same pattern, the entries to 1e-12 as a whole and 1e-11 in the worst
   row. Measured: 3e-14 and 3e-13, both on the squeezed plate; 2e-15
   and 5e-15 on the other three.
4. In single precision the kernels sum a row in double and round once,
   where NumPy rounds every contribution: 1e-6 of each other.
5. One thread and all of them give the same matrix, bit for bit.
6. An operator made with the kernels solves as NumPy's does: the same
   iteration count and the same current to 1e-9.
7. With a device as well (skipped without one): the device's near pairs
   and the kernels' fill give the kernels' matrix to 1e-11.
"""
import os
import sys
import warnings

import numpy as np

import backend
import dense
import excitation as exc
import farfield as ff
import kernels
import mlfmm
import quadrature as quad
import surfmesh as tm
from formulation import Formulation

lib = kernels.library(False if os.environ.get('GLINT_KERNELS') == '0'
                      else None)
if lib is None:
    print('SKIP: the compiled kernels are not built (run make), or '
          'GLINT_KERNELS=0')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
print('   kernels on %d threads' % kernels.threads())


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ---- 1: selection --------------------------------------------------------------
saved = os.environ.pop('GLINT_KERNELS', None)
ok = kernels.library(False) is None and kernels.library(True) is lib
os.environ['GLINT_KERNELS'] = '0'
ok = ok and kernels.library() is None and kernels.library(True) is lib
os.environ['GLINT_KERNELS'] = '1'
ok = ok and kernels.library() is lib and kernels.library(False) is None
del os.environ['GLINT_KERNELS']
ok = ok and kernels.library() is lib
if saved is not None:
    os.environ['GLINT_KERNELS'] = saved
check('selection: the argument, then GLINT_KERNELS, then what is built', ok)

# ---- the bodies ------------------------------------------------------------------
A = LAM
half = tm.RWG(tm.cylinder_arc(A, 2 * A, int(round(np.pi * A / (0.1 * LAM))),
                              20))
mixed = tm.RWG(tm.concatenate([
    tm.box(LAM, LAM, LAM, 10),
    tm.plate(LAM, LAM, 10, 10, center=(0.2 * LAM, 0.1 * LAM, 0.83 * LAM))]))
sphere = tm.RWG(tm.icosphere(LAM, 12))
flat = tm.plate(2 * LAM, 2 * LAM, 40, 20)
vv = flat.v.copy()                      # squeeze the mesh towards x = -lambda
vv[:, 0] = -LAM + 2 * LAM * ((vv[:, 0] + LAM) / (2 * LAM)) ** 2.5
squeezed = tm.RWG(tm.TriMesh(vv, flat.t))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_mixed = Formulation(mixed, K, cfie='closed')
    on_sphere = Formulation(sphere, K, cfie='all')

# ---- 2: singular and nearly singular pairs -----------------------------------------
worst_e = worst_m = 0.0
count = 0
for rwg in (mixed, sphere):
    g = dense._Geom(rwg)
    geo = kernels.Geometry(g)
    for rules in (mlfmm.NEAR_RULES, dense.Rules()):
        p, q, kind, loc = dense.near_pairs(rwg.mesh, rules.near_factor)
        n = rules.touch
        bi, wi = quad.symmetric(rules.inner)
        groups = [(kind == 3,
                   quad.self_rule(n, n, rules.touch_q, rules.touch_q), True),
                  (kind == 0, quad.symmetric(rules.near), False)]
        for i in range(3):
            groups.append(((kind == 2) & (loc == i),
                           quad.edge_rule(i, n, n, rules.touch_q,
                                          rules.touch_q), False))
            groups.append(((kind == 1) & (loc == i),
                           quad.vertex_rule(i, n, n, rules.touch_q), False))
        for mask, (bary, w), is_self in groups:
            idx = np.flatnonzero(mask)[:400]
            if not len(idx):
                continue
            e0, m0 = dense._near_group(g, p[idx], q[idx], bary, w, K,
                                       dense.ETA0, rules, True, True, is_self)
            e1, m1 = kernels.near(lib, geo, p[idx], q[idx], bary, w, bi, wi,
                                  K, dense.ETA0, True, True, is_self)
            worst_e = max(worst_e, rel(e1, e0))
            worst_m = max(worst_m, float(np.abs(m1).max()) if is_self
                          else rel(m1, m0))
            count += len(idx)
            only_e = kernels.near(lib, geo, p[idx], q[idx], bary, w, bi, wi,
                                  K, dense.ETA0, True, False, is_self)
            if only_e[1] is not None or not np.array_equal(only_e[0], e1):
                fails.append('near: the EFIE alone differs')
check("near pairs, every class, both rule sets: NumPy's blocks",
      worst_e < 1e-12 and worst_m < 1e-10,
      'EFIE %.1e, MFIE %.1e over %d pairs' % (worst_e, worst_m, count))

# ---- 3, 4: the near matrix -----------------------------------------------------------
e = squeezed.mesh.edge_lengths() / LAM
print('   the squeezed plate: %d unknowns, edges %.4f to %.3f wavelengths'
      % (squeezed.n, e.min(), e.max()))
worst = worst_row = worst_single = 0.0
same_pattern = True
spread = None
for rwg, choice in ((half, None), (mixed, on_mixed), (sphere, on_sphere),
                    (squeezed, None)):
    tree = mlfmm.Tree(rwg.mesh.v[rwg.edge].mean(axis=1), 0.25 * LAM)
    kw = dict(formulation=choice, device=False)
    ref = mlfmm.near_matrix(rwg, K, tree, compiled=False, **kw)
    stats = {}
    ker = mlfmm.near_matrix(rwg, K, tree, compiled=True, stats=stats, **kw)
    same_pattern = (same_pattern and np.array_equal(ref.indices, ker.indices)
                    and np.array_equal(ref.indptr, ker.indptr))
    d = ker - ref
    row = np.sqrt(np.asarray(abs(d).power(2).sum(axis=1)).ravel()
                  / np.asarray(abs(ref).power(2).sum(axis=1)).ravel())
    worst = max(worst, float(np.linalg.norm(ker.data - ref.data)
                             / np.linalg.norm(ref.data)))
    worst_row = max(worst_row, float(row.max()))
    r4 = mlfmm.near_matrix(rwg, K, tree, compiled=False, dtype=np.complex64,
                           **kw)
    k4 = mlfmm.near_matrix(rwg, K, tree, compiled=True, dtype=np.complex64,
                           **kw)
    worst_single = max(worst_single,
                       float(np.linalg.norm(k4.data - r4.data)
                             / np.linalg.norm(r4.data)))
    if rwg is squeezed:
        per_box = np.diff(tree.start)
        spread = (int(per_box.min()), int(per_box.max()))
check("near matrix by the kernels, four bodies: NumPy's, entry for entry",
      same_pattern and worst < 1e-12 and worst_row < 1e-11
      and stats['kernels'] == kernels.threads() and stats['device'] == 'host',
      '%.1e, worst row %.1e' % (worst, worst_row))
check('... the squeezed plate has boxes of very different sizes',
      spread[1] > 10 * spread[0], '%d to %d functions' % spread)
check('single precision: summed in double and rounded once',
      worst_single < 1e-6, '%.1e' % worst_single)

# ---- 5: threads ------------------------------------------------------------------------
tree = mlfmm.Tree(mixed.mesh.v[mixed.edge].mean(axis=1), 0.25 * LAM)
most = kernels.threads()
kernels.set_threads(1)
one = mlfmm.near_matrix(mixed, K, tree, formulation=on_mixed, device=False,
                        compiled=True)
kernels.set_threads(most)
many = mlfmm.near_matrix(mixed, K, tree, formulation=on_mixed, device=False,
                         compiled=True)
check('one thread and %d: the same matrix, bit for bit' % most,
      kernels.threads() == most and np.array_equal(one.data, many.data))

# ---- 6: an operator made with the kernels ------------------------------------------------
rhat, that, phat = ff.directions(np.radians(60.0), np.radians(20.0))
ve, vm = exc.plane_wave(mixed, K, -rhat, that)
v = dense.combine(ve, vm, on_mixed.weight)
op_n = mlfmm.Operator(mixed, K, formulation=on_mixed, device=False,
                      compiled=False)
op_k = mlfmm.Operator(mixed, K, formulation=on_mixed, device=False,
                      compiled=True)
xn, it_n, _ = op_n.solve(v)
xk, it_k, _ = op_k.solve(v)
err = float(np.linalg.norm(xk - xn) / np.linalg.norm(xn))
check("an operator made with the kernels: NumPy's solve",
      op_k.near_stats['kernels'] > 0 and op_n.near_stats['kernels'] == 0
      and it_k == it_n and err < 1e-9,
      '%d iterations, current %.1e apart' % (it_k, err))

# ---- 7: with a device ----------------------------------------------------------------------
xp = backend.device(False if os.environ.get('GLINT_GPU') == '0' else None)
if xp is None:
    print('   no device: the device with the kernels is not tested')
else:
    stats = {}
    both = mlfmm.near_matrix(mixed, K, tree, formulation=on_mixed,
                             device=True, compiled=True, stats=stats)
    err = float(np.linalg.norm(both.data - many.data)
                / np.linalg.norm(many.data))
    check("a device's near pairs with the kernels' fill: the kernels' matrix",
          err < 1e-11 and stats['device'] == backend.name(xp)
          and stats['kernels'] > 0 and stats['batches'] > 0, '%.1e' % err)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
