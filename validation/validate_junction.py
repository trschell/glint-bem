# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Junctions: mesh edges where three or more surfaces meet.

An edge shared by ``c`` triangles carries ``c - 1`` RWG functions, each
on two of its triangles (src/surfmesh.py). What is closed is decided
triangle by triangle, a part fastened to a body along a line is a piece
of its own, and the functions that join it to the body are EFIE rows
whatever the body has (src/formulation.py). All at 10 GHz; everything
here runs on the NumPy code (``validate_junction_kernels.py`` holds the
compiled kernels to it).

The shapes: a TEE, a plate one wavelength square with a fin half a
wavelength high standing on its centre line; a CROSS, two such plates
through each other; a BOX 0.78 wavelengths on a side with a FIN on its
lid, with a WALL across its inside, with a BAFFLE standing on its floor
inside, and with an open square TUBE standing on its lid; and TWO BOXES
with a face in common.

Gates
-----
Mesh and basis
1. ``weld`` joins meshes at the vertices they share: the tee's foot is
   edges of three triangles, the cross's of four; a face two boxes both
   have is kept once.
2. What is closed. Tee and cross are one open piece each. The box is a
   closed piece under a fin, round a wall, round a baffle and under a
   tube (the lid inside the tube's foot included); what stands on it or
   in it is an open piece of its own. The outside of two boxes with a
   face in common is one closed piece and the face between them an open
   one. (On meshes without junctions the rule comes to every edge of
   a piece having two triangles: ``validate_formulation.py``, gate 1.)
3. ``orient()`` from a mesh with half its triangles flipped at random:
   every closed triangle ends with its normal away from the body's
   inside, and the mesh is taken by the basis. A box whose part on one
   side of an inner wall is turned inward is caught (``inward()``), and
   the CFIE is refused on it.
4. The basis. An edge of ``c`` triangles has ``c - 1`` functions, and
   they are independent. For any coefficients the current's component
   across an edge is constant along it, zero at a free edge, and its sum
   over the triangles of the edge is zero, junction or not: no charge on
   a line (1e-12). On the box with a fin every junction edge has one
   function on the box's two triangles and one that joins box and fin.
5. The equation. With the CFIE asked for on the box under a fin, a row
   is a CFIE row where both its triangles are the box's and an EFIE row
   otherwise: the fin's functions and the ones that join, so that eight
   triangles of the box have rows of both kinds. The fin cannot be given
   the CFIE.

The oracle (EFIE unless said)
6. The tee, a wave from above with E across the fin, for which the fin
   lies in a plane of symmetry: the fin carries nothing and the plate's
   current is the plate's alone. Measured 2026-12-14: 2.0e-9 of the
   largest current, and 5.6e-10. With E along the fin's foot the fin
   carries as much as the plate and the backscatter is -29.12 dBsm for
   the plate's -20.16.
7. The same current whichever triangles are paired: the tee and the
   cross with their triangles renumbered at random, which changes the
   pairs at every junction edge and the sense of the functions.
   Measured: 3.5e-15. (The CFIE is not gated on this. Which triangle of
   the box is paired with the fin decides which function the EFIE is
   tested with there, and the answer moves by a part of the CFIE's own
   error: 7.5e-3 on the box with a fin, where CFIE and EFIE are 3.9e-2
   apart.)
8. The backscatter by reciprocity (the right-hand side) is the far field
   of the current (``current_at``), to 1e-12; scattered power equals
   extinction to 1e-6; two unrelated waves are reciprocal to 1e-6. Tee
   and cross. Measured: 1.3e-15, 2.2e-8, 8.2e-9.
9. A wall across the inside of a closed box. The outside does not see
   it: backscatter within 0.01 dB of the box alone, and the wall's
   current is the mesh's error. Measured at 8 edges a side: -33.454
   dBsm for both; the wall's rms current 1.0e-2 of the outside's, the
   outside's current 3.6e-3 from the box alone (``studies/junction.py
   wall`` has both falling with the mesh).
10. The CFIE on a box with a fin (the fin and the joining rows on the
    EFIE): the current is as far from the EFIE's as the plain box's two
    are from each other. Measured: 3.9e-2 for 4.1e-2, and 0.025 dB in
    the backscatter. Swept through the box's first cavity resonance
    (sides of 0.68 to 0.74 wavelengths, alpha = 0.5) the EFIE's
    condition number peaks and the CFIE's does not. Measured: EFIE 34
    to 315, CFIE 32 to 37.
11. ``dense.rows`` gives the oracle's rows, junction rows included, for
    the EFIE and for the CFIE on the box (1e-13).

The fast operator (NumPy; leaves a quarter wavelength)
12. A tee 2.4 wavelengths square with a fin 0.6 high (2106 unknowns,
    three levels): the near matrix is the oracle's on its pattern (1e-13
    with the oracle's rules), and the product is as close to the
    oracle's as on the plate alone. Measured: 4.2e-4 for 3.8e-4.
13. A box 1.2 wavelengths on a side with a fin (2697 unknowns), the
    CFIE on the box: the same, with rows of both kinds on the twelve
    triangles at the junction. Measured: 4.4e-4.
14. Solved: the tee's and the box's currents are the oracle's, with the
    near inverse as the preconditioner. Measured: 23 iterations, 2.3e-3,
    -28.28 dBsm for the oracle's -28.29; 16 iterations, 2.0e-3 on the
    CFIE rows and 2.7e-3 on the EFIE rows.
"""
import sys
import warnings

import numpy as np
from numpy.polynomial.legendre import leggauss

import dense
import excitation as exc
import farfield as ff
import mlfmm
import surfmesh as tm
from formulation import Formulation
from junction_shapes import (box_baffle, box_fin, box_tube, box_wall, cross,
                             tee, two_boxes)

fails = []
LAM = dense.C0 / 10e9
K = 2 * np.pi / LAM
ORACLE = dense.Rules()
rng = np.random.default_rng(23)
BARY = np.array([[4.0, 1.0, 1.0], [1.0, 4.0, 1.0], [1.0, 1.0, 4.0]]) / 6.0


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def dbsm(v, cur):
    return 10.0 * np.log10(4.0 * np.pi * abs(ff.monostatic(v, cur, K)) ** 2)


def counts(mesh):
    """How many edges have 1, 2, 3 and 4 triangles."""
    c = np.bincount(mesh._edges()[2], minlength=5)
    return c[1:5].tolist()


A = 0.78 * LAM
shapes = {'tee': tee(LAM, 10), 'cross': cross(LAM, 10), 'fin': box_fin(A, 8),
          'wall': box_wall(A, 8), 'baffle': box_baffle(A, 8),
          'tube': box_tube(A, 8), 'two': two_boxes(A, 8)}
basis = {name: tm.RWG(m) for name, m in shapes.items()}

# ---- 1: weld ------------------------------------------------------------------
check('weld: the foot of the tee is 10 edges of three triangles',
      counts(shapes['tee']) == [40 + 20, 270 + 135, 10, 0]
      and shapes['tee'].nt == 300, str(counts(shapes['tee'])))
check('... and the line where two plates cross is 10 of four',
      counts(shapes['cross'])[2:] == [0, 10] and shapes['cross'].nt == 400,
      str(counts(shapes['cross'])))
one = tm.box(A, A, A, 8)
check('... a face that two boxes both have is kept once',
      shapes['two'].nt == 2 * one.nt - 128
      and counts(shapes['two'])[2:] == [32, 0],
      '%d triangles' % shapes['two'].nt)

# ---- 2: what is closed ----------------------------------------------------------
for name in ('tee', 'cross'):
    label, closed = shapes[name].components()
    check('the %s is one open piece' % name, closed.tolist() == [False]
          and not basis[name].on_closed.any())
nbox = one.nt
for name, what in (('fin', 'under a fin'), ('wall', 'round a wall inside it'),
                   ('baffle', 'round a baffle inside it'),
                   ('tube', 'under an open tube')):
    m = shapes[name]
    label, closed = m.components()
    ok = (closed.tolist() == [True, False] and np.all(label[:nbox] == 0)
          and np.all(label[nbox:] == 1)
          and abs(m.piece_volumes()[0] / A ** 3 - 1.0) < 1e-12)
    check('the box is a closed piece %s' % what, ok,
          '%d and %d triangles' % (nbox, m.nt - nbox))
m = shapes['two']
label, closed = m.components()
between = np.abs(m.centroid[:, 0] - 0.5 * A) < 1e-9 * A
check('two boxes with a face in common: one closed outside',
      closed.tolist() == [True, False] and np.array_equal(label == 1, between)
      and abs(m.piece_volumes()[0] / A ** 3 - 2.0) < 1e-12,
      '%d triangles between them' % between.sum())

# ---- 3: orient ------------------------------------------------------------------
worst_in, taken = 0, True
for name, m in shapes.items():
    t = m.t.copy()
    f = rng.random(m.nt) < 0.5
    t[f] = t[f][:, [0, 2, 1]]
    mixed = tm.TriMesh(m.v, t)
    try:
        tm.RWG(mixed)
        taken = False                      # it should have been refused
    except ValueError:
        pass
    mixed.orient()
    again = tm.RWG(mixed)
    taken = taken and again.n == basis[name].n and mixed.is_oriented()
    cl = again.tri_closed
    if cl.any():
        # away from the inside: for a box (or two), away from its centre
        c = mixed.centroid[cl].copy()
        if name == 'two':
            c[:, 0] -= np.where(c[:, 0] > 0.5 * A, A, 0.0)
        face = np.argmax(np.abs(c), axis=1)
        out = np.sign(c[np.arange(len(c)), face])
        worst_in += int(np.sum(mixed.normal[cl][np.arange(len(c)), face]
                               * out < 0.5))
    worst_in += int(mixed.inward().sum())
check('orient(): closed triangles outward from a half-flipped mesh',
      worst_in == 0 and taken, 'on all %d shapes' % len(shapes))
m = shapes['wall']
low = (np.arange(m.nt) < nbox) & (m.centroid[:, 2] < -0.5 * A + 0.74 * A)
t = m.t.copy()
t[low] = t[low][:, [0, 2, 1]]
turned = tm.TriMesh(m.v, t)
try:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Formulation(tm.RWG(turned), K, cfie='closed')
    refused = False
except ValueError as err:
    refused = 'inward normals' in str(err)
check('a part turned inward behind a wall is caught, the CFIE refused',
      refused and np.array_equal(turned.inward(), low),
      '%d triangles' % low.sum())

# ---- 4: the basis -----------------------------------------------------------------
gl = np.array([0.1127016653792583, 0.5, 0.8872983346207417])
worst_const = worst_sum = 0.0
indep = True
for name, m in shapes.items():
    b = basis[name]
    pairs, inv, cnt, fwd = m._edges()
    indep = indep and b.n == int((cnt - 1).sum())
    coef = rng.standard_normal(b.n)
    flux = np.zeros((m.nt, 3))
    for i in range(3):                    # local edge i, points along it
        j, k = (i + 1) % 3, (i + 2) % 3
        bary = np.zeros((3, 3))
        bary[:, j], bary[:, k] = 1 - gl, gl
        cur = b.current_at(coef, bary)                       # (nt, 3, 3)
        edge = m.tv[:, k] - m.tv[:, j]
        out_n = np.cross(edge, m.normal)
        out_n /= np.linalg.norm(out_n, axis=1)[:, None]
        jn = np.einsum('nqk,nk->nq', cur, out_n)             # (nt, 3 points)
        worst_const = max(worst_const, np.ptp(jn, axis=1).max())
        flux[:, i] = jn[:, 1]
    total = np.bincount(inv.ravel(), weights=flux.ravel(), minlength=len(cnt))
    worst_sum = max(worst_sum, np.abs(total).max() / np.abs(flux).max())
    if name in ('tee', 'cross'):          # independent: full rank
        c = np.zeros((3 * m.nt, b.n))
        for s in range(b.slots):
            f = b.tri_fun[:, :, s].ravel()
            ok = f >= 0
            c[np.flatnonzero(ok), f[ok]] = b.tri_sign[:, :, s].ravel()[ok]
        indep = indep and np.linalg.matrix_rank(c) == b.n
check('basis: an edge of c triangles has c - 1 functions, independent',
      indep, 'tee %d, cross %d functions (%d and %d on junction edges)'
      % (basis['tee'].n, basis['cross'].n, basis['tee'].junction.sum(),
         basis['cross'].junction.sum()))
check('... the current across an edge is constant along it',
      worst_const < 1e-12, '%.1e' % worst_const)
check('... and sums to zero over the triangles of every edge',
      worst_sum < 1e-12, '%.1e of the largest' % worst_sum)
b = basis['fin']
jf = b.junction
same = b.tri_piece[b.tri_p] == b.tri_piece[b.tri_m]
check('box with a fin: each junction edge has one function on the box',
      int(jf.sum()) == 16 and int((jf & same & b.on_closed).sum()) == 8
      and int((jf & ~same).sum()) == 8 and not (~jf & ~same).any(),
      '8 edges: 8 on the box, 8 joining')

# ---- 5: the equation ------------------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_fin = Formulation(b, K, cfie='closed')
on_box = b.tri_closed[b.tri_p] & b.tri_closed[b.tri_m]
check('CFIE on the box: a CFIE row where both triangles are the box',
      np.array_equal(on_fin.weight != 1.0, on_box) and on_fin.joining == 8
      and np.array_equal(on_fin.tri_weight != 1.0, b.tri_closed)
      and int(on_box.sum()) == tm.RWG(one).n,
      '%d CFIE rows, %d EFIE (8 joining)'
      % (on_box.sum(), (~on_box).sum()))
split = dense.row_weights(b, on_fin.weight)
check('... and 8 triangles of the box have rows of both kinds',
      int((split < 0).sum()) == 8 and np.all(b.tri_closed[split < 0])
      and np.all(split[~b.tri_closed] == 1.0), '%d' % (split < 0).sum())
try:
    Formulation(b, K, cfie=[1])
    refused = False
except ValueError as err:
    refused = 'open' in str(err)
check('... the fin cannot have the CFIE', refused)
check('... the table says so', 'join' in str(on_fin) and 'open' in str(on_fin))


# ---- the oracle ---------------------------------------------------------------
def solved(rwg, z, d, p, weight=None):
    ve, vm = exc.plane_wave(rwg, K, unit(d), unit(p))
    v = ve if weight is None else dense.combine(ve, vm, weight)
    return ve, np.linalg.solve(z, v)


# ---- 6: the fin in a plane of symmetry -------------------------------------------
t_mesh, t_rwg = shapes['tee'], basis['tee']
z_tee = dense.assemble(t_rwg, K)
plate = tm.RWG(tm.plate(LAM, LAM, 10, 10))
z_plate = dense.assemble(plate, K)
fin_tri = np.arange(t_mesh.nt) >= plate.mesh.nt
v, cur = solved(t_rwg, z_tee, [0, 0, -1], [0, 1, 0])
v0, cur0 = solved(plate, z_plate, [0, 0, -1], [0, 1, 0])
j, j0 = t_rwg.current_at(cur, BARY), plate.current_at(cur0, BARY)
on_f = np.abs(j[fin_tri]).max() / np.abs(j).max()
check('tee, E across the fin: the fin carries nothing', on_f < 1e-7,
      '%.1e of the largest' % on_f)
check("... and the plate's current is the plate's alone",
      rel(j[~fin_tri], j0) < 1e-7, '%.1e' % rel(j[~fin_tri], j0))
v, cur = solved(t_rwg, z_tee, [0, 0, -1], [1, 0, 0])
v0, cur0 = solved(plate, z_plate, [0, 0, -1], [1, 0, 0])
j = t_rwg.current_at(cur, BARY)
on_f = np.abs(j[fin_tri]).max() / np.abs(j).max()
s_tee, s_plate = dbsm(v, cur), dbsm(v0, cur0)
check('tee, E along the foot: the fin carries current', on_f > 0.5
      and abs(s_tee + 29.12) < 0.02 and abs(s_plate + 20.16) < 0.02,
      '%.2f dBsm for the plate\'s %.2f' % (s_tee, s_plate))

# ---- 7: whichever triangles are paired -------------------------------------------
D_OBL, P_OBL = unit([0.3, np.sin(0.7), -np.cos(0.7)]), None
P_OBL = unit(np.cross(D_OBL, [1.0, 0.2, 0.1]))
worst = 0.0
z_cross = dense.assemble(basis['cross'], K)
for name, z in (('tee', z_tee), ('cross', z_cross)):
    m, b = shapes[name], basis[name]
    j = b.current_at(solved(b, z, D_OBL, P_OBL)[1], BARY)
    perm = rng.permutation(m.nt)
    other = tm.RWG(tm.TriMesh(m.v, m.t[perm]))
    moved = (not np.array_equal(other.tri_p[other.junction], np.argsort(perm)[
        b.tri_p[b.junction]]))
    j2 = other.current_at(solved(other, dense.assemble(other, K), D_OBL,
                                 P_OBL)[1], BARY)
    worst = max(worst, rel(j2, j[perm]))
    if not moved:
        worst = np.inf
check('the same current with the triangles renumbered', worst < 1e-9,
      '%.1e, tee and cross' % worst)

# ---- 8: far field, power, reciprocity ------------------------------------------
mu, wmu = leggauss(40)
nphi = 80
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
T, P = np.meshgrid(np.arccos(mu), phi, indexing='ij')
rh_all = ff.directions(T.ravel(), P.ravel())[0]
w_all = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()
D2 = unit([-0.7, 0.2, -0.4])
P2 = unit(np.cross(D2, [0.0, 0.3, 1.0]))
w_ff = w_pow = w_rec = 0.0
for name, z in (('tee', z_tee), ('cross', z_cross)):
    b = basis[name]
    v1, c1 = solved(b, z, D_OBL, P_OBL)
    v2, c2 = solved(b, z, D2, P2)
    f_dir = ff.far_field(b, c1, K, -D_OBL[None, :])[0] @ P_OBL
    w_ff = max(w_ff, abs(f_dir - ff.monostatic(v1, c1, K)) / abs(f_dir))
    sca = np.sum(ff.rcs(ff.far_field(b, c1, K, rh_all)) * w_all) / (4 * np.pi)
    w_pow = max(w_pow, abs(sca / (np.real(np.vdot(v1, c1)) * dense.ETA0) - 1))
    a12 = ff.far_field(b, c1, K, -D2[None, :])[0] @ P2
    a21 = ff.far_field(b, c2, K, -D_OBL[None, :])[0] @ P_OBL
    w_rec = max(w_rec, abs(a12 - a21) / abs(a12))
check('backscatter by reciprocity = far field of the current',
      w_ff < 1e-12, '%.1e' % w_ff)
check('scattered power = extinction', w_pow < 1e-6, 'ratio - 1 = %.1e' % w_pow)
check('two unrelated waves are reciprocal', w_rec < 1e-6, '%.1e' % w_rec)

# ---- 9: a wall inside a closed box -----------------------------------------------
D_BOX = unit([np.sin(0.5), 0.3, -np.cos(0.5)])
P_BOX = unit(np.array([0.3, -np.sin(0.5), 0.0])
             - (np.array([0.3, -np.sin(0.5), 0.0]) @ D_BOX) * D_BOX)
plain = tm.RWG(one)
z_one = dense.assemble(plain, K)
v0, c0 = solved(plain, z_one, D_BOX, P_BOX)
j0 = plain.current_at(c0, BARY)
w_mesh, w_rwg = shapes['wall'], basis['wall']
z_wall = dense.assemble(w_rwg, K)
v, cur = solved(w_rwg, z_wall, D_BOX, P_BOX)
j = w_rwg.current_at(cur, BARY)
inside = np.arange(w_mesh.nt) >= nbox
sq = (np.abs(j) ** 2).sum(axis=(1, 2)) / 3.0
area = w_mesh.area
rms = np.sqrt(((sq * area)[inside].sum() / area[inside].sum())
              / ((sq * area)[~inside].sum() / area[~inside].sum()))
check('a wall inside a box: the backscatter is the box\'s',
      abs(dbsm(v, cur) - dbsm(v0, c0)) < 0.01,
      '%.3f dBsm, %.4f dB from it' % (dbsm(v, cur),
                                     abs(dbsm(v, cur) - dbsm(v0, c0))))
check('... its current is small, the outside\'s the box\'s',
      rms < 2e-2 and rel(j[~inside], j0) < 1e-2,
      'rms %.1e of the outside\'s; outside %.1e from the box alone'
      % (rms, rel(j[~inside], j0)))

# ---- 10: the CFIE on a box with a fin ---------------------------------------------
f_rwg = basis['fin']
z_fe = dense.assemble(f_rwg, K)
z_fc = dense.assemble(f_rwg, K, formulation=on_fin)
ve, ce = solved(f_rwg, z_fe, D_BOX, P_BOX)
_, cc = solved(f_rwg, z_fc, D_BOX, P_BOX, on_fin.weight)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_one = Formulation(plain, K, cfie='closed')
_, c0c = solved(plain, dense.assemble(plain, K, formulation=on_one), D_BOX,
                P_BOX, on_one.weight)
apart = rel(f_rwg.current_at(cc, BARY), f_rwg.current_at(ce, BARY))
apart0 = rel(plain.current_at(c0c, BARY), j0)
check('CFIE on a box with a fin: as near the EFIE as on the box alone',
      apart < 1.2 * apart0 and abs(dbsm(ve, cc) - dbsm(ve, ce)) < 0.1,
      '%.1e for %.1e; %.3f and %.3f dBsm'
      % (apart, apart0, dbsm(ve, cc), dbsm(ve, ce)))
cond_e, cond_c = [], []
for side in np.linspace(0.68, 0.74, 7):
    sw = tm.RWG(box_fin(side * LAM, 6))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ch = Formulation(sw, K, cfie='closed', alpha=0.5)
    cond_e.append(np.linalg.cond(dense.assemble(sw, K)))
    cond_c.append(np.linalg.cond(dense.assemble(sw, K, formulation=ch)))
check('... at the cavity resonance the EFIE is nearly singular',
      max(cond_e) > 5 * min(cond_e),
      'condition %.0f to %.0f' % (min(cond_e), max(cond_e)))
check('... and the CFIE on the box is not', max(cond_c) < 1.5 * min(cond_c),
      '%.1f to %.1f' % (min(cond_c), max(cond_c)))

# ---- 11: single rows --------------------------------------------------------------
which = np.r_[np.flatnonzero(t_rwg.junction)[::3], [0, 77, t_rwg.n - 1]]
err_e = (np.abs(dense.rows(t_rwg, K, which) - z_tee[which]).max()
         / np.abs(z_tee).max())
which = np.r_[np.flatnonzero(f_rwg.junction), [0, 500, f_rwg.n - 1]]
err_c = (np.abs(dense.rows(f_rwg, K, which, formulation=on_fin) - z_fc[which])
         .max() / np.abs(z_fc).max())
check("dense.rows: the oracle's rows at a junction, EFIE and CFIE",
      err_e < 1e-13 and err_c < 1e-13, '%.1e and %.1e' % (err_e, err_c))


# ---- the fast operator ----------------------------------------------------------
def near_error(op, z):
    """The near matrix against the oracle's entries on its pattern."""
    o = op.order
    zs = z[np.ix_(o, o)]
    coo = op.near.tocoo()
    return float(np.abs(coo.data - zs[coo.row, coo.col]).max()
                 / np.abs(zs).max())


def fast(rwg, formulation=None, **kw):
    return mlfmm.Operator(rwg, K, leaf=0.25 * LAM, formulation=formulation,
                          compiled=False, device=False, device_tree=False,
                          **kw)


def randc(n):
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


# ---- 12: a tee of 2.4 wavelengths --------------------------------------------------
big = tm.RWG(tee(2.4 * LAM, 24, h=0.25))
z_big = dense.assemble(big, K)
op = fast(big, rules=ORACLE)
err_n = near_error(op, z_big)
check("tee: the near matrix is the oracle's on its pattern", err_n < 1e-13,
      '%.1e, %d unknowns, %d on junction edges'
      % (err_n, big.n, big.junction.sum()))
x = randc(big.n)
err_p = rel(op.matvec(x), z_big @ x)
flat = tm.RWG(tm.plate(2.4 * LAM, 2.4 * LAM, 24, 24))
xf = randc(flat.n)
err_f = rel(fast(flat, rules=ORACLE).matvec(xf),
            dense.assemble(flat, K) @ xf)
check('... and the product is as good as on the plate alone',
      err_p < 2e-3 and err_p < 2.0 * err_f,
      '%.1e for %.1e, %d levels' % (err_p, err_f, op.tree.levels))
v_big, i_big = solved(big, z_big, [0.2, 0.0, -1.0], [1.0, 0.0, 0.2])
x_big, it_big, _ = op.solve(v_big)

# ---- 13: a box with a fin, the CFIE on the box --------------------------------------
bf = tm.RWG(box_fin(1.2 * LAM, 12, h=0.25))
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    on_bf = Formulation(bf, K, cfie='closed')
z_bf = dense.assemble(bf, K, formulation=on_bf)
op_c = fast(bf, on_bf, rules=ORACLE)
err_n = near_error(op_c, z_bf)
both = int((dense.row_weights(bf, on_bf.weight) < 0).sum())
check("box and fin, CFIE: the near matrix is the oracle's", err_n < 1e-13,
      '%.1e, %d unknowns, %d triangles with rows of both kinds'
      % (err_n, bf.n, both))
x = randc(bf.n)
err_p = rel(op_c.matvec(x), z_bf @ x)
check('... and the product', err_p < 2e-3,
      '%.1e, %d levels' % (err_p, op_c.tree.levels))

# ---- 14: solved ----------------------------------------------------------------------
check("tee solved: the oracle's current", rel(x_big, i_big) < 5e-3,
      '%d iterations, %.1e; %.2f dBsm for %.2f'
      % (it_big, rel(x_big, i_big), dbsm(v_big, x_big), dbsm(v_big, i_big)))
ve, vm = exc.plane_wave(bf, K, D_BOX, P_BOX)
rhs = dense.combine(ve, vm, on_bf.weight)
i_bf = np.linalg.solve(z_bf, rhs)
x_bf, it_bf, _ = op_c.solve(rhs)
cf = on_bf.weight != 1.0
check("box and fin solved: the oracle's current on both kinds of row",
      rel(x_bf[cf], i_bf[cf]) < 5e-3 and rel(x_bf[~cf], i_bf[~cf]) < 5e-3,
      '%d iterations; CFIE rows %.1e, EFIE rows %.1e'
      % (it_bf, rel(x_bf[cf], i_bf[cf]), rel(x_bf[~cf], i_bf[~cf])))

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
