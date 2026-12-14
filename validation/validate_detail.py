# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Detail smaller than a wavelength: the oracle on a mesh graded down to a
narrow slot, and the fast solver on the same mesh.

Needs the ``gmsh`` command (``surfmesh.slotted_plate``); SKIPs without it.
Everything is at 10 GHz. The slot is 0.45 by 0.05 wavelengths, the mesh
edge lambda/10 away from it and half the slot's width (lambda/40) at it.
A body is always solved twice on one mesh, with the slot open and with it
filled in, and the SLOT'S OWN RETURN is the backscatter of the difference
between the two currents.

Gates
-----
1. A flat strip of the slot's size, alone, with E along it: the resonant
   half-wave dipole. Its backscatter is the textbook 0.86 lambda^2 to 5 %
   (measured 0.850).
2. Babinet's principle. On an infinite screen the slot's own return is
   that strip's. On a plate three wavelengths square the current the
   unbroken plate carries where the slot is cut is not 2 H but 1.32 times
   that, and the slot both receives and radiates in that proportion, so
   its return is the strip's times the fourth power: 2.59 lambda^2
   measured for 2.54, gated to 15 %. On a plate two wavelengths square
   the current there is 0.66 of 2 H and the return falls to 0.163
   lambda^2 for 0.156, a factor of sixteen from one plate to the other.
3. The oracle's quadrature on the graded mesh: tighter rules everywhere
   change the matrix and the current by less than 1e-5.
4. The mesh at the slot: four edges across its width in place of two
   change its own return by less than 5 %.
5. The fast solver on the half cylinder two wavelengths across with a
   slot turned 45 degrees: the matvec, the current and the slot's own
   return are the oracle's to the accuracy of quarter-wavelength leaves.
6. The near inverse on that mesh: the iteration count is what it is with
   the slot filled in, to a few iterations (25 and 24). Without a
   preconditioner the fine mesh and the slot both multiply it: 638 with
   the slot and 422 with it filled in, where the uniform mesh of
   ``validate_precond.py`` takes 173.
7. ``precond.cells`` cuts the boxes that hold the fine mesh into cells of
   at most ``limit`` functions, nested in their boxes; a ``limit`` no box
   exceeds gives the near inverse itself; a thinned one gives the same
   answer.
8. Gates 5 to 7 are made with the oracle's rules in the near matrix. On
   this graded mesh (edges down to lambda/58) the operator's default
   rules (``mlfmm.NEAR_RULES``) give a near matrix within 5e-5 of that
   as a whole and 1e-4 row by row, the same iteration count, and the
   slot's own return to 0.01 dB. Measured: 2.1e-5, worst row 3.1e-5;
   25 iterations; 0.0001 dB.
"""
import shutil
import sys

import numpy as np

import dense
import excitation as exc
import farfield as ff
import mlfmm
import precond
import surfmesh as tm

if shutil.which('gmsh') is None:
    print('SKIP: the gmsh program is not installed')
    sys.exit(0)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
ORACLE = dense.Rules()      # the oracle's rules in the near matrix: what the
#                             numbers recorded above were measured with
LENGTH, WIDTH = 0.45 * LAM, 0.05 * LAM


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def sigma(f):
    """Radar cross-section of a far-field amplitude, in square wavelengths."""
    return 4.0 * np.pi * abs(f) ** 2 / LAM ** 2


# ---- 1: the strip ------------------------------------------------------------
strip = tm.RWG(tm.plate(LENGTH, WIDTH, 36, 4))
v = exc.plane_wave(strip, K, [0, 0, -1.0], [1.0, 0, 0])[0]
s_strip = sigma(ff.monostatic(v, np.linalg.solve(dense.assemble(strip, K), v),
                              K))
check('a resonant strip returns 0.86 lambda^2',
      abs(s_strip / 0.86 - 1) < 0.05, '%.3f' % s_strip)


# ---- 2 to 4: a slot in a flat plate ------------------------------------------
def slotted(side, across):
    """A plate ``side`` wavelengths square with the slot along x at its
    centre: the basis with the slot filled, which functions stay when it
    is open, the mesh's slot triangles, and the wave with E across it."""
    flat, plug = tm.slotted_plate(side * LAM, side * LAM, 0.1 * LAM,
                                  [(0.0, 0.0, LENGTH, WIDTH, 0.0)],
                                  WIDTH / across)
    rwg = tm.RWG(flat)
    keep = ~plug[rwg.tri_p] & ~plug[rwg.tri_m]
    return rwg, keep, plug, exc.plane_wave(rwg, K, [0, 0, -1.0],
                                           [0, 1.0, 0])[0]


def own_return(z, keep, v):
    """The slot's own return, and the two currents."""
    filled = np.linalg.solve(z, v)
    cut = np.linalg.solve(z[np.ix_(keep, keep)], v[keep])
    return (sigma(ff.monostatic(v[keep], cut, K)
                  - ff.monostatic(v, filled, K)), filled, cut)


def current_there(rwg, plug, filled):
    """The current the unbroken plate carries across the slot's place,
    as a multiple of an infinite screen's 2 H_inc."""
    j = rwg.current_at(filled, np.full((1, 3), 1.0 / 3.0))[:, 0, 1]   # J_y
    area = rwg.mesh.area
    return (abs((j[plug] * area[plug]).sum() / area[plug].sum())
            / (2.0 / dense.ETA0))


rwg, keep, plug, v = slotted(3.0, 2)
s_slot, filled, cut = own_return(dense.assemble(rwg, K), keep, v)
ratio = current_there(rwg, plug, filled)
check("Babinet: the slot's own return is the strip's, times the",
      abs(s_slot / (s_strip * ratio ** 4) - 1) < 0.15,
      '%.2f lambda^2 for %.2f' % (s_slot, s_strip * ratio ** 4))
print('   ... fourth power of the current there, %.3f of 2 H' % ratio)

rwg, keep, plug, v = slotted(2.0, 2)
z = dense.assemble(rwg, K)
s2, filled, cut = own_return(z, keep, v)
ratio = current_there(rwg, plug, filled)
check('... and on a plate two wavelengths square, where it is less',
      ratio < 0.8 and abs(s2 / (s_strip * ratio ** 4) - 1) < 0.15,
      '%.3f lambda^2 for %.3f, the current %.3f of 2 H'
      % (s2, s_strip * ratio ** 4, ratio))
tight = dense.assemble(rwg, K, rules=dense.Rules(far=7, near=10, inner=10,
                                                 touch=13, near_factor=3.0))
cut_t = np.linalg.solve(tight[np.ix_(keep, keep)], v[keep])
check('graded mesh: tighter quadrature changes nothing',
      rel(tight, z) < 1e-5 and rel(cut_t, cut) < 1e-5,
      'matrix %.1e, current %.1e' % (rel(tight, z), rel(cut_t, cut)))
del tight
rwg4, keep4, _, v4 = slotted(2.0, 4)
s4 = own_return(dense.assemble(rwg4, K), keep4, v4)[0]
check("four edges across the slot for two: its return within 5 %",
      abs(s4 / s2 - 1) < 0.05,
      '%.3f and %.3f lambda^2, %d and %d unknowns'
      % (s2, s4, keep.sum(), keep4.sum()))

# ---- 5: the fast solver on a slotted half cylinder ---------------------------
A = LAM                                       # two wavelengths across
flat, plug = tm.slotted_plate(np.pi * A, 2 * A, 0.1 * LAM,
                              [(0.3 * LAM, 0.2 * LAM, LENGTH, WIDTH,
                                np.pi / 4)], WIDTH / 2)
whole = tm.bent(flat, A)
rf = tm.RWG(whole)
keep = ~plug[rf.tri_p] & ~plug[rf.tri_m]
rc = tm.RWG(tm.subset(whole, ~plug))
z = dense.assemble(rf, K)
zc = z[np.ix_(keep, keep)]
rhat, that, phat = ff.directions(np.radians(70.0), np.radians(150.0))
vf = exc.plane_wave(rf, K, -rhat, phat)[0]
vc = vf[keep]
i_filled = np.linalg.solve(z, vf)
i_cut = np.linalg.solve(zc, vc)
f_filled = ff.monostatic(vf, i_filled, K)
f_own = ff.monostatic(vc, i_cut, K) - f_filled
op = mlfmm.Operator(rc, K, single=True, store=6, rules=ORACLE)
count = np.diff(op.tree.start)
u = np.random.default_rng(3).standard_normal(rc.n) + 0j
err = rel(op @ u, zc @ u)
check('fast operator on the graded mesh: the matvec', err < 2e-3,
      '%.1e; %d functions in the fullest box for %.0f on average'
      % (err, count.max(), count.mean()))
x, its, _ = op.solve(vc)
own = ff.monostatic(vc, x, K) - f_filled
check("... the current, and the slot's own return",
      rel(x, i_cut) < 6e-3 and abs(20 * np.log10(abs(own / f_own))) < 0.2,
      '%.1e, %+.3f dB of %.2f lambda^2'
      % (rel(x, i_cut), 20 * np.log10(abs(own / f_own)), sigma(f_own)))

# ---- 6: iterations -----------------------------------------------------------
op_f = mlfmm.Operator(rf, K, single=True, store=6, rules=ORACLE)
its_f = op_f.solve(vf)[1]
# what the preconditioner saves is counted with full GMRES: restarted
# every 50 (Operator.solve's default) neither of these converges in 1500
none_f = op_f.solve(vf, preconditioner=None, maxit=1500, restart=None)[1]
none_c = op.solve(vc, preconditioner=None, maxit=1500, restart=None)[1]
check('near inverse: the slot costs a few iterations at most',
      its <= its_f + 5, '%d with the slot, %d filled in' % (its, its_f))
check('... where without it the fine mesh and the slot multiply it',
      none_f > 300 and none_c > 1.3 * none_f and none_c > 10 * its,
      '%d with the slot, %d filled in' % (none_c, none_f))

# ---- 7: cells, and the thinned near inverse ----------------------------------
LIMIT = 60
cell, lo, side, first = precond.cells(op, LIMIT)
sizes = np.bincount(cell)
pts = rc.mesh.v[rc.edge].mean(axis=1)[op.order]
inside = np.all((pts >= lo[cell] - 1e-12) & (pts <= lo[cell] + side[cell, None]
                                             + 1e-12), axis=1)
leaf_of = np.repeat(np.arange(len(first) - 1), np.diff(first))
check('cells: at most the limit in each, every function in its cube',
      sizes.max() <= LIMIT and sizes.min() >= 1 and inside.all(),
      '%d cells for %d boxes, largest %d' % (len(sizes), len(count),
                                             sizes.max()))
check('... nested in the leaf boxes, cut only where a box is over',
      np.array_equal(leaf_of[cell], op.tree.box[op.order])
      and np.array_equal(np.diff(first) > 1, count > LIMIT))
m_all = op.preconditioner()
m_same = precond.near_inverse(op, limit=int(count.max()))
check('a limit no box exceeds: the near inverse itself',
      m_same.mat.nnz == m_all.mat.nnz
      and abs(m_same.mat - m_all.mat).max() < 1e-12)
m_thin = precond.near_inverse(op, limit=LIMIT)
x_thin, its_thin, _ = op.solve(vc, preconditioner=m_thin)
check('thinned: the same answer, on less memory',
      rel(x_thin, x) < 1e-3 and m_thin.bytes < m_all.bytes
      and its_thin < 2 * its,
      '%d iterations for %d, %.2f kB an unknown for %.2f, %.1e apart'
      % (its_thin, its, m_thin.bytes / rc.n / 1e3, m_all.bytes / rc.n / 1e3,
         rel(x_thin, x)))

# ---- 8: the default rules of the near matrix on the graded mesh ----------------
op_d = mlfmm.Operator(rc, K, single=True, store=6)           # no rules given
dn = op_d.near - op.near
row = np.sqrt(np.asarray(abs(dn).power(2).sum(axis=1)).ravel()
              / np.asarray(abs(op.near).power(2).sum(axis=1)).ravel())
whole = rel(op_d.near.data, op.near.data)
xd, its_d, _ = op_d.solve(vc)
own_d = ff.monostatic(vc, xd, K) - f_filled
check("default rules on the graded mesh: the near matrix to 5e-5",
      0.0 < whole < 5e-5 and row.max() < 1e-4,
      '%.1e, worst row %.1e' % (whole, row.max()))
check("... the same count, and the slot's own return",
      its_d == its and abs(20 * np.log10(abs(own_d / own))) < 0.01,
      '%d iterations, %+.4f dB' % (its_d, 20 * np.log10(abs(own_d / own))))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
