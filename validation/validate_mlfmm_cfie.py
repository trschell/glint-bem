# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The multilevel operator with CFIE rows (src/mlfmm.py,
``Operator(..., formulation=)``) against the dense oracle.

Two bodies at 10 GHz. A sphere two wavelengths across (3000 unknowns,
edges 0.12 wavelengths), all of it on the CFIE at alpha = 0.5. And a cube
one wavelength on a side with a plate a third of a wavelength above it
(2080 unknowns at lambda/10): the cube on the CFIE at alpha = 0.3, the
plate, which is open, on the EFIE, so that rows of both kinds meet in
one near matrix and one far pass.

Gates
-----
1. ``dense.rows`` with a formulation gives single rows of the oracle's
   matrix, CFIE rows and EFIE rows alike (1e-13).
2. The near matrix holds the oracle's entries of that formulation on the
   pattern of touching boxes (1e-13), the identity half of the MFIE
   included.
3. The far part against the oracle's far entries. Measured 2026-12-11 on
   the sphere: 1.4e-3 on half-wavelength leaves (one level) and 1.0e-2
   on quarter-wavelength ones (two levels), of the norm of the far part.
4. The whole matvec against ``Z x``, for a random vector and for the
   current a plane wave drives, on quarter-wavelength leaves. Measured:
   sphere 5.8e-4 and 6.5e-4; cube and plate 3.7e-4 and 7.8e-4.
5. Leaf patterns stored at order 6 and everything in single precision,
   the setting the studies use: the matvec is no worse (5.7e-4 for
   5.8e-4).
6. A formulation that asks for no CFIE gives the EFIE operator, entry
   for entry, and keeps no second pattern. One made for another basis or
   another wavenumber is refused.
7. Three levels, beyond what the oracle is asked for here: a sphere four
   wavelengths across (12 000 unknowns) at the default weight, 0.8, the
   matvec against 24 sampled rows of the exact matrix (``dense.rows``).
   Measured 5.8e-4.
8. The near inverse on a matrix that is not symmetric (the cube and the
   plate): for every box, the near matrix on the box's group times the
   box's columns of the preconditioner is columns of the identity
   (4e-15). The transpose would not do: the same test on its rows is
   5e-2 out.
9. Solved (``Operator.solve``, to 1e-4) the sphere's current is the
   oracle's and its bistatic RCS is as far from Mie as the oracle's is.
   Measured: 10 iterations with the near inverse, 21 with the block
   diagonal, 23 with none; current 7.2e-4 from the oracle; rms RCS error
   against Mie 1.10e-2 in the E-plane and 1.19e-2 in the H-plane, for
   the fast solver and for the oracle alike.
10. The cube and the plate, solved: the current is the oracle's on the
    CFIE rows and on the EFIE rows. Measured: 17 iterations, 5.8e-4 and
    1.4e-3.
11. Every gate above is made with the oracle's rules in the near matrix.
    With the operator's default ones (``mlfmm.NEAR_RULES``) the near
    matrix of the cube and the plate is within 5e-5 of that, CFIE rows
    and EFIE rows alike, and the solve of gate 10 takes the same
    iterations for the same current. Measured: 1.8e-5 and 2.0e-5; 17
    iterations, the current 7.7e-6 apart.
"""
import sys
import warnings

import numpy as np

import dense
import excitation as exc
import farfield as ff
import mie
import mlfmm
import surfmesh as tm
from formulation import Formulation

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
ORACLE = dense.Rules()      # the oracle's rules in the near matrix: what the
#                             numbers recorded above were measured with
rng = np.random.default_rng(17)
THETA = np.radians(np.arange(0.0, 180.5, 2.0))


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def randc(n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def split(op, z):
    """The oracle in box order, its far part, and which entries are near."""
    o = op.order
    zs = z[np.ix_(o, o)]
    b = op.tree.boxes[0][op.tree.box[o]]
    touching = np.abs(b[:, None, :] - b[None, :, :]).max(axis=2) <= 1
    return zs, np.where(touching, 0.0, zs), touching


# ---- the two bodies and their oracles ----------------------------------------
A = LAM
sphere = tm.RWG(tm.icosphere(A, 10))
on_sphere = Formulation(sphere, K, cfie='all', alpha=0.5)
z_sphere = dense.assemble(sphere, K, formulation=on_sphere)

mixed = tm.RWG(tm.concatenate([
    tm.box(LAM, LAM, LAM, 10),
    tm.plate(LAM, LAM, 10, 10, center=(0.2 * LAM, 0.1 * LAM, 0.83 * LAM))]))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_mixed = Formulation(mixed, K, cfie='closed', alpha=0.3)
z_mixed = dense.assemble(mixed, K, formulation=on_mixed)
n_cfie = int(np.sum(on_mixed.weight != 1.0))
print('   sphere %d unknowns; cube and plate %d, %d of them on the CFIE'
      % (sphere.n, mixed.n, n_cfie))

# ---- 1: single rows ----------------------------------------------------------
which = np.array([0, 7, 900, n_cfie - 1, n_cfie, mixed.n - 1])
err = np.abs(dense.rows(mixed, K, which, formulation=on_mixed)
             - z_mixed[which]).max() / np.abs(z_mixed[which]).max()
check("dense.rows with a formulation: the oracle's rows", err < 1e-13,
      '%.1e, %d CFIE rows and %d EFIE'
      % (err, np.sum(on_mixed.weight[which] != 1),
         np.sum(on_mixed.weight[which] == 1)))

# ---- 2: the near matrix ------------------------------------------------------
op_s = mlfmm.Operator(sphere, K, formulation=on_sphere, rules=ORACLE)
op_m = mlfmm.Operator(mixed, K, formulation=on_mixed, rules=ORACLE)
for name, op, z in (('sphere', op_s, z_sphere),
                    ('cube and plate', op_m, z_mixed)):
    zs, zfar, touching = split(op, z)
    near = op.near.toarray()
    # the stored pattern, not the non-zero entries: on the sphere a few
    # entries between touching boxes are zero by symmetry
    pattern = np.zeros(zs.shape, dtype=bool)
    pattern[np.repeat(np.arange(op.n), np.diff(op.near.indptr)),
            op.near.indices] = True
    err = rel(near[touching], zs[touching])
    check("near matrix, %s: the oracle's entries" % name,
          err < 1e-13 and np.array_equal(pattern, touching), '%.1e' % err)

# ---- 3: the far part ---------------------------------------------------------
u = randc(sphere.n)
far = {}
for leaf in (0.5, 0.25):
    op = (op_s if leaf == 0.25
          else mlfmm.Operator(sphere, K, leaf * LAM, formulation=on_sphere,
                              rules=ORACLE))
    zs, zfar, touching = split(op, z_sphere)
    far[leaf] = rel(op.far_sorted(u[op.order]), zfar @ u[op.order])
    print('   sphere, %.2f-wavelength leaves, %d level(s): far part %.1e'
          % (leaf, op.tree.levels, far[leaf]))
check('far part with CFIE rows, half-wavelength leaves', far[0.5] < 3e-3,
      '%.1e' % far[0.5])
check('... and quarter-wavelength leaves', far[0.25] < 2.5e-2,
      '%.1e' % far[0.25])

# ---- 4: the whole matvec -----------------------------------------------------
ve, vm = exc.plane_wave(sphere, K, [0, 0, 1], [1, 0, 0])
v_s = dense.combine(ve, vm, on_sphere.weight)
i_s = np.linalg.solve(z_sphere, v_s)
rhat, that, phat = ff.directions(np.radians(60.0), np.radians(20.0))
vem, vmm = exc.plane_wave(mixed, K, -rhat, that)
v_m = dense.combine(vem, vmm, on_mixed.weight)
i_m = np.linalg.solve(z_mixed, v_m)
e_s = (rel(op_s @ u, z_sphere @ u), rel(op_s @ i_s, v_s))
um = randc(mixed.n)
e_m = (rel(op_m @ um, z_mixed @ um), rel(op_m @ i_m, v_m))
check('matvec against Z x, sphere: random, and a driven current',
      e_s[0] < 2e-3 and e_s[1] < 5e-3, '%.1e, %.1e' % e_s)
check('... cube on the CFIE and plate on the EFIE',
      e_m[0] < 2e-3 and e_m[1] < 5e-3, '%.1e, %.1e' % e_m)

# ---- 5: stored patterns, single precision -------------------------------------
op_single = mlfmm.Operator(sphere, K, formulation=on_sphere, single=True,
                           store=6, near=op_s.near.astype(np.complex64))
e_single = rel(op_single @ u, z_sphere @ u)
check('patterns stored at order 6, single precision: no worse',
      e_single < 1.2 * e_s[0], '%.1e for %.1e' % (e_single, e_s[0]))

# ---- 6: no CFIE asked for; refusals --------------------------------------------
plain = mlfmm.Operator(mixed, K, rules=ORACLE)
asked = mlfmm.Operator(mixed, K, formulation=Formulation(mixed, K),
                       rules=ORACLE)
check('a formulation with no CFIE piece: the EFIE operator',
      asked.rpat is None and plain.rpat is None
      and np.array_equal(asked.near.data, plain.near.data)
      and np.array_equal(asked @ um, plain @ um))
refused = 0
for bad in (on_sphere, Formulation(mixed, 1.1 * K)):
    try:
        mlfmm.Operator(mixed, K, formulation=bad)
    except ValueError:
        refused += 1
check('a formulation for another basis or wavenumber is refused',
      refused == 2)

# ---- 7: three levels, against sampled rows ------------------------------------
big = tm.RWG(tm.icosphere(2.0 * LAM, 20))
on_big = Formulation(big, K, cfie='all')          # the default weight
op_big = mlfmm.Operator(big, K, formulation=on_big, single=True, store=6,
                        rules=ORACLE)
ub = randc(big.n)
which = rng.choice(big.n, 24, replace=False)
exact = dense.rows(big, K, which, formulation=on_big) @ ub
err = rel((op_big @ ub)[which], exact)
check('sphere four wavelengths across, %d levels: sampled rows'
      % op_big.tree.levels, op_big.tree.levels == 3 and err < 2e-3,
      '%d unknowns, %.1e' % (big.n, err))

# ---- 8: the near inverse on a matrix that is not symmetric ---------------------
m_near = op_m.preconditioner('near')
near, start = op_m.near, op_m.tree.start
right = m_near.mat.tocsc()
worst = wrong = 0.0
for bx in range(len(start) - 1):
    lo = near.indptr[start[bx]]
    cols = near.indices[lo:near.indptr[start[bx] + 1]]
    group = near[cols][:, cols].toarray()
    mine = right[:, start[bx]:start[bx + 1]][cols].toarray()
    eye = np.zeros_like(mine)
    own = np.searchsorted(cols, np.arange(start[bx], start[bx + 1]))
    eye[own, np.arange(len(own))] = 1.0
    worst = max(worst, np.abs(group @ mine - eye).max())
    wrong = max(wrong, np.abs(mine.T @ group - eye.T).max())
check("near inverse: a box's columns invert the near matrix on its group",
      worst < 1e-8, '%.1e' % worst)
check('... and its rows would not: the matrix is not symmetric',
      wrong > 1e-3, '%.1e' % wrong)

# ---- 9: the sphere, solved -----------------------------------------------------


def planes(coef):
    out = []
    for phi, pick in ((0.0, 1), (0.5 * np.pi, 2)):
        d = ff.directions(THETA, phi)
        f = ff.far_field(sphere, coef, K, d[0])
        s = ff.rcs(np.einsum('dk,dk->d', f, d[pick]))
        ref = mie.rcs(K, A, THETA, phi)[pick - 1]
        out.append(np.sqrt(np.sum((s - ref) ** 2) / np.sum(ref ** 2)))
    return out


its, cur = {}, {}
for name in ('near', 'block', None):
    cur[name], its[name], _ = op_s.solve(v_s, preconditioner=name)
worst = max(rel(c, i_s) for c in cur.values())
print('   sphere: %d iterations with the near inverse, %d with the block '
      'diagonal, %d with none' % (its['near'], its['block'], its[None]))
check("the sphere solved: the oracle's current, whatever the preconditioner",
      worst < 5e-3, '%.1e' % worst)
check('... the near inverse takes the fewest iterations',
      its['near'] < its['block'] and its['near'] < its[None],
      '%d, %d, %d' % (its['near'], its['block'], its[None]))
mie_fast, mie_oracle = planes(cur['near']), planes(i_s)
check("... and its RCS is as far from Mie as the oracle's",
      max(abs(a - b) for a, b in zip(mie_fast, mie_oracle)) < 2e-3
      and max(mie_fast) < 3e-2,
      'E %.2e (oracle %.2e), H %.2e (%.2e)'
      % (mie_fast[0], mie_oracle[0], mie_fast[1], mie_oracle[1]))

# ---- 10: the cube and the plate, solved ----------------------------------------
x, it_m, _ = op_m.solve(v_m)
cf = on_mixed.weight != 1.0
check("cube and plate solved: the oracle's current on both kinds of row",
      rel(x[cf], i_m[cf]) < 5e-3 and rel(x[~cf], i_m[~cf]) < 5e-3,
      '%d iterations; CFIE rows %.1e, EFIE rows %.1e'
      % (it_m, rel(x[cf], i_m[cf]), rel(x[~cf], i_m[~cf])))

# ---- 11: the default rules of the near matrix ----------------------------------
op_d = mlfmm.Operator(mixed, K, formulation=on_mixed)       # no rules given
cf_s = cf[op_d.order]                                       # box order
dn = (op_d.near - op_m.near).tocsr()
e_c = float(np.linalg.norm(dn[cf_s].data)
            / np.linalg.norm(op_m.near[cf_s].data))
e_e = float(np.linalg.norm(dn[~cf_s].data)
            / np.linalg.norm(op_m.near[~cf_s].data))
xd, it_d, _ = op_d.solve(v_m)
check('default rules: the near matrix to 5e-5, CFIE rows and EFIE rows',
      0.0 < e_c < 5e-5 and 0.0 < e_e < 5e-5, '%.1e and %.1e' % (e_c, e_e))
check('... and the same solve', it_d == it_m and rel(xd, x) < 2e-4,
      '%d iterations, current %.1e apart' % (it_d, rel(xd, x)))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
