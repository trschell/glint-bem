# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""The multilevel fast multipole operator (src/mlfmm.py) against the
dense oracle.

Two bodies at 10 GHz, meshed at lambda/10: a pole 10 mm across and 0.30 m
long (3060 unknowns; a line of boxes, four levels deep on half-wavelength
leaves) and half a cylinder two wavelengths across and as tall (1809
unknowns; a surface).

Gates
-----
1. The tree. Every ordered pair of leaf boxes is either touching, and
   then no level translates it, or apart, and then exactly one level
   does. Checked pair by pair on a line, a surface and a cloud of points
   filling a cube.
2. Exact resampling by FFT (``mlfmm.Resampler``) is the matrix of
   ``planewave.interpolation``, and its transpose, to rounding.
3. The near matrix holds exactly the entries between functions in
   touching boxes, and they are the oracle's (1e-13); worked in many
   small batches of boxes in place of one, they are the same.
4. ``dense.rows`` gives single rows of the oracle's matrix (1e-13).
5. The far part against the oracle's far entries, as the truncation rule
   is tightened. Measured 2026-12-10 on the pole, error over the norm of
   the far part: half-wavelength leaves, four levels, 2.1e-4, 6.4e-5 and
   4.4e-5 at 3, 4.5 and 6 digits; one-wavelength leaves, three levels,
   1.3e-6, 3.7e-7 and 2.3e-7. Right to 2.3e-7 through three levels is
   what no mistake in a shift, a translator or a resampling would
   survive. The half cylinder: 4.5e-4 on half-wavelength leaves and
   7.9e-3 on quarter-wavelength ones (functions overhang small boxes).
6. The whole matvec against ``Z x`` for a random vector and for the
   current a plane wave drives. Measured on the half cylinder: 1.3e-5
   and 5.1e-5 on half-wavelength leaves, 4.3e-4 and 1.2e-3 on quarter-
   wavelength ones.
7. Leaf patterns stored on a coarser rule, and everything held in single
   precision: what each costs in the far part. Measured: stored at order
   10 (242 samples for 392) 2.1e-4, the same; at order 8, 5.2e-4; single
   precision 2.2e-4; both together 2.3e-4.
8. The far part is complex-symmetric to rounding, as the EFIE is: a
   check that needs no oracle and so works at any size. Measured 2e-15
   of |u| |Zw| at the 3-digit rule.
9. Solved with GMRES through the operator (to 1e-5), the half cylinder's
   backscatter from its bulge and into its hollow is the oracle's.
   Measured: the current to 1.2e-4, the backscatter to 0.0001 dB.
10. The rules of the near matrix. Gates 3 to 9 are made with the
    oracle's own (``dense.Rules()``), so that they test the method and
    not the quadrature. The operator's default (``mlfmm.NEAR_RULES``,
    ruled 2026-12-11) is cheaper: the near matrix it gives is within
    5e-5 of the oracle's as a whole and row by row, and the solve of
    gate 9 takes the same iterations and gives the same backscatter to
    0.001 dB. Measured: 2.0e-5, worst row 2.4e-5; 0.00001 dB.
"""
import sys

import numpy as np

import dense
import excitation as exc
import farfield as ff
import krylov
import mlfmm
import planewave as pw
import surfmesh as tm

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
ORACLE = dense.Rules()      # the oracle's rules in the near matrix: what the
#                             numbers recorded above were measured with
rng = np.random.default_rng(11)


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def randc(*shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---- 1: the tree -------------------------------------------------------------
def tree_ok(points, leaf):
    tree = mlfmm.Tree(points, leaf)
    nb = len(tree.boxes[0])
    count = np.zeros((nb, nb), dtype=np.int64)
    anc = np.arange(nb)
    for lev in range(tree.levels):
        dest, src, vec = tree.far[lev]
        pair = np.zeros((len(tree.boxes[lev]),) * 2, dtype=np.int64)
        np.add.at(pair, (dest, src), 1)
        off = tree.boxes[lev][dest] - tree.boxes[lev][src]
        if not np.array_equal(off, tree.offsets[lev][vec]):
            return False, tree
        count += pair[np.ix_(anc, anc)]
        if lev + 1 < tree.levels:
            anc = tree.parent[lev][anc]
    b = tree.boxes[0]
    touching = np.abs(b[:, None, :] - b[None, :, :]).max(axis=2) <= 1
    near = np.zeros((nb, nb), dtype=bool)
    near[tree.near] = True
    ok = (np.array_equal(near, touching)
          and np.array_equal(count, (~touching).astype(np.int64))
          and np.array_equal(tree.boxes[0][tree.box],
                             np.floor((points - tree.origin)
                                      / leaf).astype(np.int64)))
    return ok, tree


line = np.stack([np.zeros(400), np.zeros(400), np.linspace(0, 23.3, 400)], 1)
ok_l, t_l = tree_ok(line, 1.0)
sheet = tm.cylinder_arc(3.0, 6.0, 40, 30).centroid
ok_s, t_s = tree_ok(sheet, 0.5)
ok_c, t_c = tree_ok(rng.uniform(0, 5.0, (3000, 3)), 0.55)
check('tree: every leaf pair is near, or far at exactly one level',
      ok_l and ok_s and ok_c,
      'levels %d, %d, %d; boxes %d, %d, %d'
      % (t_l.levels, t_s.levels, t_c.levels, len(t_l.boxes[0]),
         len(t_s.boxes[0]), len(t_c.boxes[0])))
lonely = mlfmm.Tree(rng.uniform(0, 1.0, (50, 3)), 0.6)
check('tree: a body two boxes across has no far field',
      lonely.levels == 0 and len(lonely.near[0]) == len(lonely.boxes[0]) ** 2)

# ---- 2: resampling -----------------------------------------------------------
worst = 0.0
for ls, ld in ((13, 20), (20, 33), (10, 13), (8, 8), (9, 14)):
    src, dst = pw.Sphere(ls), pw.Sphere(ld)
    mat = pw.interpolation(src, dst)
    rs = mlfmm.Resampler(src, dst)
    f, h = randc(3, 2, *src.shape), randc(3, 2, *dst.shape)
    up = (f.reshape(3, 2, -1) @ mat.T).reshape(h.shape)
    down = (h.reshape(3, 2, -1) @ mat).reshape(f.shape)
    worst = max(worst, rel(rs.up(f), up), rel(rs.down(h), down))
check('resampling by FFT is the exact matrix and its transpose',
      worst < 1e-13, '%.1e' % worst)

# ---- the two bodies and their oracles ----------------------------------------
pole = tm.RWG(tm.cylinder(0.005, 0.30, 10, 100))
z_pole = dense.assemble(pole, K)
a = LAM
half = tm.RWG(tm.cylinder_arc(a, 2 * a, int(round(np.pi * a / (0.1 * LAM))),
                              20))
z_half = dense.assemble(half, K)


def split(op, z):
    """The oracle in box order, and its far part."""
    o = op.order
    zs = z[np.ix_(o, o)]
    b = op.tree.boxes[0][op.tree.box[o]]
    touching = np.abs(b[:, None, :] - b[None, :, :]).max(axis=2) <= 1
    return zs, np.where(touching, 0.0, zs), touching


# ---- 3: the near matrix ------------------------------------------------------
op_half = mlfmm.Operator(half, K, 0.5 * LAM, rules=ORACLE)
zs, zfar_half, touching = split(op_half, z_half)
near = op_half.near.toarray()
pattern = np.zeros(zs.shape, dtype=bool)
pattern[op_half.near.nonzero()] = True
err = rel(near[touching], zs[touching])
check('near matrix: the entries of touching boxes, and only those',
      np.array_equal(pattern, touching) and np.all(near[~touching] == 0),
      '%.0f a row, %.0f %% of the matrix'
      % (touching.sum() / half.n, 100.0 * touching.mean()))
check("near matrix: the oracle's entries", err < 1e-13, '%.1e' % err)
pieces = {}
many = mlfmm.near_matrix(half, K, op_half.tree, rules=ORACLE, batch=100_000,
                         stats=pieces)
err = rel(many.toarray()[touching], zs[touching])
check('... and the same worked in many batches of boxes',
      err < 1e-13 and np.array_equal(many.indices, op_half.near.indices),
      '%.1e' % err)

# ---- 4: single rows of the oracle --------------------------------------------
which = np.array([0, 3, 611, 1808])
err = np.abs(dense.rows(half, K, which) - z_half[which]).max() \
    / np.abs(z_half[which]).max()
check("dense.rows: single rows of the oracle's matrix", err < 1e-13,
      '%.1e' % err)

# ---- 5: the far part ---------------------------------------------------------
print('   far part against the oracle (error over the norm of the far part)')
x_p = randc(pole.n)
table = {}
for leaf in (0.5, 1.0):
    near_p = None
    for digits in (3.0, 4.5, 6.0):
        op = mlfmm.Operator(pole, K, leaf * LAM, digits=digits,
                            near=False if near_p is None else near_p,
                            rules=ORACLE)
        if near_p is None:
            zs_p, zfar_p, _ = split(op, z_pole)
            near_p = False
        table[leaf, digits] = rel(op.far_sorted(x_p[op.order]),
                                  zfar_p @ x_p[op.order])
        print('     pole, leaves %.1f lambda, %.1f digits: levels %d, '
              'orders %s: %.1e'
              % (leaf, digits, op.tree.levels,
                 [s.order for s in op.spheres], table[leaf, digits]))
        if leaf == 0.5 and digits == 3.0:
            op_pole, zfar_pole = op, zfar_p
            levels_pole = op.tree.levels
check('pole, half-wavelength leaves, four levels: 3-digit rule',
      levels_pole == 4 and table[0.5, 3.0] < 1e-3, '%.1e' % table[0.5, 3.0])
check('... tighter rules do not make it worse',
      table[0.5, 6.0] <= table[0.5, 3.0] and table[1.0, 6.0] < table[1.0, 3.0],
      '%.1e, %.1e, %.1e' % tuple(table[0.5, d] for d in (3.0, 4.5, 6.0)))
check('one-wavelength leaves, 6-digit rule: right to 1e-6',
      table[1.0, 6.0] < 1e-6, '%.1e' % table[1.0, 6.0])
x_h = randc(half.n)
far3 = rel(op_half.far_sorted(x_h[op_half.order]),
           zfar_half @ x_h[op_half.order])
check('half cylinder, half-wavelength leaves, 3-digit rule', far3 < 1e-3,
      '%.1e' % far3)
op_q = mlfmm.Operator(half, K, 0.25 * LAM, rules=ORACLE)
zs_q, zfar_q, _ = split(op_q, z_half)
far_q = rel(op_q.far_sorted(x_h[op_q.order]), zfar_q @ x_h[op_q.order])
check('half cylinder, quarter-wavelength leaves (two levels)',
      op_q.tree.levels == 2 and far_q < 2e-2, '%.1e' % far_q)
op_d = mlfmm.Operator(half, K, near=False)
check('... which is the default leaf size',
      abs(op_d.tree.leaf / LAM - 0.25) < 1e-12
      and np.array_equal(op_d.order, op_q.order))

# ---- 6: the whole matvec -----------------------------------------------------
v_bulge = exc.plane_wave(half, K, [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])[0]
v_hollow = exc.plane_wave(half, K, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])[0]
i_hollow = np.linalg.solve(z_half, v_hollow)
e_rand = rel(op_half @ x_h, z_half @ x_h)
e_phys = rel(op_half @ i_hollow, v_hollow)
check('matvec against Z x: a random vector', e_rand < 1e-4, '%.1e' % e_rand)
check('matvec against Z x: the current a plane wave drives', e_phys < 1e-3,
      '%.1e' % e_phys)
e_q = (rel(op_q @ x_h, z_half @ x_h), rel(op_q @ i_hollow, v_hollow))
check('... on quarter-wavelength leaves', max(e_q) < 1e-2,
      '%.1e, %.1e' % e_q)

# ---- 7: coarser storage, single precision ------------------------------------
base = table[0.5, 3.0]
xo = x_p[op_pole.order]
ref = zfar_pole @ xo
res = {}
for name, kw in (('stored at order 10', dict(store=10)),
                 ('stored at order 8', dict(store=8)),
                 ('single precision', dict(single=True)),
                 ('order 10 and single', dict(store=10, single=True))):
    op = mlfmm.Operator(pole, K, 0.5 * LAM, near=False, **kw)
    res[name] = rel(op.far_sorted(xo), ref)
    print('     pole, %-20s %.1e (%.1e as integrated, in double)'
          % (name + ':', res[name], base))
check('leaf patterns stored at order 10 lose nothing',
      res['stored at order 10'] < 1.2 * base)
check('... and at order 8 they do',
      res['stored at order 8'] > 1.5 * base)
check('single precision costs under 20 % at the 3-digit rule',
      res['single precision'] < 1.2 * base
      and res['order 10 and single'] < 1.2 * base)

# ---- 8: symmetry -------------------------------------------------------------
u, w = randc(pole.n), randc(pole.n)
fu, fw = op_pole.far_sorted(u), op_pole.far_sorted(w)
sym = abs(u @ fw - w @ fu) / (np.linalg.norm(u) * np.linalg.norm(fw))
check('the far part is complex-symmetric: u.Zw = w.Zu', sym < 1e-12,
      '%.1e of |u| |Zw|' % sym)

# ---- 9: a solve --------------------------------------------------------------
worst_db, worst_i, its = 0.0, 0.0, []
for v in (v_bulge, v_hollow):
    cur, n_it, resid = krylov.gmres(op_half, v, tol=1e-5, maxit=400)
    ref_i = np.linalg.solve(z_half, v)
    s_fast = abs(ff.monostatic(v, cur, K)) ** 2
    s_ref = abs(ff.monostatic(v, ref_i, K)) ** 2
    worst_db = max(worst_db, abs(10 * np.log10(s_fast / s_ref)))
    worst_i = max(worst_i, rel(cur, ref_i))
    its.append(n_it)
check('GMRES through the operator: the current is the oracle\'s',
      worst_i < 2e-3, '%.1e, %d and %d iterations' % (worst_i, *its))
check('... and so is the backscatter, bulge and hollow', worst_db < 0.005,
      '%.4f dB' % worst_db)

# ---- 10: the default rules of the near matrix ---------------------------------
shipped = mlfmm.NEAR_RULES
op_dflt = mlfmm.Operator(half, K, 0.5 * LAM)          # no rules given
d = op_dflt.near - op_half.near
row = np.sqrt(np.asarray(abs(d).power(2).sum(axis=1)).ravel()
              / np.asarray(abs(op_half.near).power(2).sum(axis=1)).ravel())
whole = rel(op_dflt.near.data, op_half.near.data)
check('default rules: touch 6, near 6, inner 6, near factor 1.5',
      (shipped.touch, shipped.near, shipped.inner, shipped.near_factor)
      == (6, 6, 6, 1.5) and whole > 0.0)
check("... the near matrix is the oracle's to 5e-5, row by row",
      whole < 5e-5 and row.max() < 5e-5,
      '%.1e, worst row %.1e' % (whole, row.max()))
same, off = True, 0.0
for v, n_ref in zip((v_bulge, v_hollow), its):
    cur_o = krylov.gmres(op_half, v, tol=1e-5, maxit=400)[0]
    cur, n_it, resid = krylov.gmres(op_dflt, v, tol=1e-5, maxit=400)
    same = same and n_it == n_ref
    off = max(off, abs(20 * np.log10(abs(ff.monostatic(v, cur, K)
                                         / ff.monostatic(v, cur_o, K)))))
check('... and the solve is the same: iterations, backscatter',
      same and off < 1e-3, '%.5f dB' % off)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
