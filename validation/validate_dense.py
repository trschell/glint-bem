# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Dense MoM blocks against brute-force double integrals.

The reference is the definition itself -- a 121 x 121 point product rule
on two triangles that do not touch -- and shares nothing with the
singularity extraction, the moment algebra of the far pass or the closed
forms. Touching pairs have no such reference, so they are held to two
internal ones: reciprocity (the EFIE block of (p, q) is the transpose of
the block of (q, p), and the two are computed with different outer
triangles) and convergence under a much larger outer rule.

Gates
-----
A. The smooth kernel remainders equal their power series across the
   switch between the series and the direct form.
B. Singularity extraction on pairs that do not touch, EFIE and MFIE
   blocks, against brute force: exact algebra (1e-9 with a high outer
   rule) and the default rules (1e-5).
C. The far pass against brute force at the near/far boundary and beyond:
   the moment algebra to 1e-10 with a degree-8 rule ten radii away, and
   the default degree-5 rule to what a degree-5 rule can give.
D. Touching pairs, EFIE: block(p, q) = block(q, p)^T.
E. Touching pairs, EFIE and MFIE: the default corner rule against one
   with 18 points per direction.
F. MFIE blocks vanish for coplanar triangles and for a triangle against
   itself (the principal value).
G. The assembled matrix: serial and threaded runs are bit-identical,
   'both' equals the separate assemblies, the CFIE is the stated
   combination, Z_E is symmetric, the Gram matrix is symmetric positive
   definite and equals its definition, and the in-place factor/solve pair
   gives the plain solve's answer.
"""
import math
import sys

import numpy as np

import dense
import quadrature as quad
import surfmesh as tm

rng = np.random.default_rng(424242)
fails = []
LAM = 1.0
K = 2 * np.pi / LAM
ETA = dense.ETA0


def check(name, ok, detail=''):
    print('%-60s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def two(tp, tq):
    """A two-triangle mesh and the geometry record the passes use."""
    v, inv = np.unique(np.concatenate([tp, tq]).round(14), axis=0,
                       return_inverse=True)
    mesh = tm.TriMesh(v, inv.reshape(2, 3))
    return mesh, dense._Geom(tm.RWG(mesh))


def brute(tp, tq, k=K, eta=ETA, n=11):
    """EFIE and MFIE 3x3 blocks straight from their definitions."""
    bo, wo = quad.conical(n)
    r, rp = bo @ tp, bo @ tq
    n_p = np.cross(tp[1] - tp[0], tp[2] - tp[0])
    n_p /= np.linalg.norm(n_p)
    d = r[:, None, :] - rp[None, :, :]
    R = np.linalg.norm(d, axis=2)
    W = np.outer(wo, wo)
    G = np.exp(-1j * k * R) / (4 * np.pi * R) * W
    gg = (1 + 1j * k * R) * np.exp(-1j * k * R) / (4 * np.pi * R**3) * W
    e = np.zeros((3, 3), complex)
    m = np.zeros((3, 3), complex)
    for i in range(3):
        li = np.linalg.norm(tp[(i + 2) % 3] - tp[(i + 1) % 3])
        ai = r - tp[i]
        ti = np.cross(ai, n_p)
        for j in range(3):
            lj = np.linalg.norm(tq[(j + 2) % 3] - tq[(j + 1) % 3])
            bj = rp - tq[j]
            e[i, j] = li * lj * np.sum(
                G * (0.25j * k * eta * (ai @ bj.T) - 1j * eta / k))
            cr = np.cross(bj[None, :, :], d)              # (Na, Nb, 3)
            m[i, j] = -0.25 * li * lj * np.sum(
                gg * np.einsum('ak,abk->ab', ti, cr))
    return e, m


def random_triangle(size):
    while True:
        t = rng.normal(size=(3, 3)) * size * 0.5
        a = 0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))
        lmax = max(np.linalg.norm(t[i] - t[(i + 1) % 3]) for i in range(3))
        if a > 0.2 * lmax * lmax:
            return t


def placed_pair(ratio, size=0.1 * LAM):
    """Two random triangles with centroid gap = ratio * (r_p + r_q).

    ``r`` is the radius of the centroid-centred ball holding a triangle,
    so the balls are apart for ratio > 1 and the triangles cannot touch.
    """
    tp, tq = random_triangle(size), random_triangle(size)
    rp = np.linalg.norm(tp - tp.mean(0), axis=1).max()
    rq = np.linalg.norm(tq - tq.mean(0), axis=1).max()
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    tq = tq - tq.mean(0) + tp.mean(0) + u * ratio * (rp + rq)
    return tp, tq


# ---- A: kernel remainders ------------------------------------------------
R = np.concatenate([np.linspace(1e-9, 0.02, 400), np.linspace(0.02, 0.6, 400)])
x = K * R
e_ser = sum((-1j) ** n / math.factorial(n) * x ** (n - 1)
            for n in range(1, 60) if n not in (2, 4)) * K
m_ser = sum((-1j) ** n * (1 - n) / math.factorial(n) * x ** (n - 3)
            for n in range(3, 60) if n != 4) * K**3
ee = np.max(np.abs(dense.efie_smooth(R, K) - e_ser) / np.abs(e_ser))
em = np.max(np.abs(dense.mfie_smooth(R, K) - m_ser) / np.abs(m_ser))
check('A. EFIE remainder = its series, kR from 0 to 3.8', ee < 1e-13,
      'max rel %.1e' % ee)
check('A. MFIE remainder = its series, kR from 0 to 3.8', em < 1e-10,
      'max rel %.1e' % em)
z = np.zeros(3)
check('A. both finite at R = 0: -jk and -j k^3 / 3',
      np.allclose(dense.efie_smooth(z, K), -1j * K)
      and np.allclose(dense.mfie_smooth(z, K), -1j * K**3 / 3))

# ---- B: extraction on pairs that do not touch ----------------------------
default = dense.Rules()
high = dense.Rules(near=20, inner=20)
print('   extraction vs brute force, worst relative block error, 5 pairs:')
print('   %-22s %-20s %s' % ('centroid gap / (rp+rq)', 'high rules',
                             'default rules     (EFIE / MFIE)'))
worst = {'e_hi': 0.0, 'm_hi': 0.0, 'e_def': 0.0, 'm_def': 0.0}
for ratio in (1.05, 1.25, 1.5, 2.0):
    row = {'e_hi': 0.0, 'm_hi': 0.0, 'e_def': 0.0, 'm_def': 0.0}
    for _ in range(5):
        tp, tq = placed_pair(ratio)
        e_ref, m_ref = brute(tp, tq, n=24)
        mesh, g = two(tp, tq)
        for tag, rules in (('hi', high), ('def', default)):
            bo, wo = quad.symmetric(rules.near)
            e, m = dense._near_group(g, np.array([0]), np.array([1]), bo, wo,
                                     K, ETA, rules, True, True, False)
            row['e_' + tag] = max(row['e_' + tag], rel(e[0], e_ref))
            row['m_' + tag] = max(row['m_' + tag], rel(m[0], m_ref))
    print('   %-22s %.1e / %.1e    %.1e / %.1e'
          % ('%g' % ratio, row['e_hi'], row['m_hi'],
             row['e_def'], row['m_def']))
    for key in worst:
        worst[key] = max(worst[key], row[key])
check('B. extraction, EFIE block, high rules (algebra)',
      worst['e_hi'] < 1e-9, 'worst %.1e' % worst['e_hi'])
check('B. extraction, MFIE block, high rules (algebra)',
      worst['m_hi'] < 1e-9, 'worst %.1e' % worst['m_hi'])
check('B. extraction, EFIE block, default rules',
      worst['e_def'] < 1e-5, 'worst %.1e' % worst['e_def'])
check('B. extraction, MFIE block, default rules',
      worst['m_def'] < 1e-5, 'worst %.1e' % worst['m_def'])

# ---- C: the far pass ------------------------------------------------------
print('   far pass, worst relative block error over 6 random pairs:')
print('   %-22s %s' % ('centroid gap / (rp+rq)',
                       '  '.join('degree %d       ' % d for d in (2, 5, 8))))
far_err = {}
for ratio in (1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
    row = []
    pairs = [placed_pair(ratio) for _ in range(6)]
    refs = [brute(tp, tq, n=24 if ratio < 2 else 11) for tp, tq in pairs]
    for deg in (2, 5, 8):
        we = wm = 0.0
        for (tp, tq), (e_ref, m_ref) in zip(pairs, refs):
            mesh, g = two(tp, tq)
            bo, wo = quad.symmetric(deg)
            y = np.einsum('ab,qbk->qak', bo, g.tv) - g.c[:, None, :]
            y2 = np.einsum('qbk,qbk->qb', y, y)
            e, m = dense._far_chunk(g, 0, 1, K, ETA, bo, wo, y, y2,
                                    np.outer(wo, wo), True, True)
            we = max(we, rel(e[0, :, 1, :], e_ref))
            wm = max(wm, rel(m[0, :, 1, :], m_ref))
        far_err[ratio, deg] = (we, wm)
        row.append('%.1e / %.1e' % (we, wm))
    print('   %-22s %s    (EFIE / MFIE)' % ('%g' % ratio, '  '.join(row)))
e2, m2 = far_err[default.near_factor, default.far]
check('C. far pass at the near/far boundary, default rules',
      e2 < 1e-5 and m2 < 2e-4, 'EFIE %.1e, MFIE %.1e' % (e2, m2))
e10, m10 = far_err[10.0, default.far]
check('C. far pass ten radii away, default rules',
      e10 < 1e-6 and m10 < 1e-5, 'EFIE %.1e, MFIE %.1e' % (e10, m10))
e8, m8 = far_err[10.0, 8]
check('C. far pass ten radii away, degree 8 (moment algebra)',
      e8 < 1e-10 and m8 < 1e-10, 'EFIE %.1e, MFIE %.1e' % (e8, m8))


# ---- D, E: touching pairs --------------------------------------------------
def hinge(angle_deg, h=0.1 * LAM):
    a, b = np.array([0., 0, 0]), np.array([1., 0, 0]) * h
    c = np.array([0.4, 0.8, 0.0]) * h
    th = np.radians(angle_deg)
    d = np.array([0.6, -0.7 * np.cos(th), 0.7 * np.sin(th)]) * h
    return np.stack([a, b, c]), np.stack([b, a, d])


def fan(angle_deg, h=0.1 * LAM):
    th = np.radians(angle_deg)
    p = np.array([[0., 0, 0], [1, 0, 0], [0.3, 0.9, 0]]) * h
    q = np.array([[0., 0, 0],
                  [-0.8, -0.5 * np.cos(th), 0.5 * np.sin(th)],
                  [-0.2, -1.0 * np.cos(th), 1.0 * np.sin(th)]]) * h
    return p, q


def touching_blocks(tp, tq, rules):
    """Blocks of (0, 1) and (1, 0) of a two-triangle mesh, by its class."""
    mesh, g = two(tp, tq)
    p, q, kind, loc = dense.near_pairs(mesh, rules.near_factor)
    out = {}
    n = rules.touch
    for a, b_, kk, ll in zip(p, q, kind, loc):
        if a == b_:
            rule = quad.self_rule(n, n, rules.touch_q, rules.touch_q)
        elif kk == 2:
            rule = quad.edge_rule(ll, n, n, rules.touch_q, rules.touch_q)
        elif kk == 1:
            rule = quad.vertex_rule(ll, n, n, rules.touch_q)
        else:
            raise AssertionError('the test pair does not touch')
        out[a, b_] = dense._near_group(g, np.array([a]), np.array([b_]),
                                       rule[0], rule[1], K, ETA, rules,
                                       True, True, a == b_)
    return out, int(kind[(p == 0) & (q == 1)][0])


big = dense.Rules(touch=18, inner=14)
w_sym = w_e = w_m = 0.0
cases = [('edge %3d deg' % a, hinge(a)) for a in (0, 30, 90, 150)] \
    + [('vertex %3d deg' % a, fan(a)) for a in (0, 45, 120)]
print('   touching pairs: reciprocity, then default vs 18-point rule')
for name, (tp, tq) in cases:
    blk, kind = touching_blocks(tp, tq, default)
    ref, _ = touching_blocks(tp, tq, big)
    sym = rel(blk[0, 1][0][0], blk[1, 0][0][0].T)
    ce = max(rel(blk[key][0][0], ref[key][0][0]) for key in blk)
    off = [key for key in blk if key[0] != key[1]]
    scale = max(np.abs(ref[key][1][0]).max() for key in off)
    cm = max(np.abs(blk[key][1][0] - ref[key][1][0]).max() for key in off)
    cm_rel = cm / scale if scale > 0 else 0.0
    # MFIE blocks are measured against the Gram block they sit beside
    gram_scale = 0.5 * np.linalg.norm(tp[1] - tp[0]) ** 2 / 12.0
    print('   %-15s |E_pq - E_qp^T| %.1e   EFIE conv %.1e   '
          'MFIE conv %.1e (%.1e of the Gram term)'
          % (name, sym, ce, cm_rel, cm / gram_scale))
    w_sym, w_e, w_m = max(w_sym, sym), max(w_e, ce), max(w_m, cm / gram_scale)
check('D. touching pairs: EFIE block(p,q) = block(q,p)^T', w_sym < 1e-6,
      'worst %.1e' % w_sym)
check('E. touching pairs: EFIE, default vs 18-point rule', w_e < 1e-6,
      'worst %.1e' % w_e)
check('E. touching pairs: MFIE, the same, against the Gram term',
      w_m < 5e-5, 'worst %.1e' % w_m)

# ---- F: MFIE principal value ---------------------------------------------
tp, tq = hinge(0.0)                                  # coplanar, shared edge
blk, _ = touching_blocks(tp, tq, default)
gram_scale = 0.5 * np.linalg.norm(tp[1] - tp[0]) ** 2 / 12.0
cop = max(np.abs(blk[key][1][0]).max() for key in blk) / gram_scale
check('F. MFIE blocks vanish for coplanar triangles and for self',
      cop < 1e-12, 'max / Gram term %.1e' % cop)
tp, tq = placed_pair(1.5)
nrm = np.cross(tp[1] - tp[0], tp[2] - tp[0])
nrm /= np.linalg.norm(nrm)
tq = tq - ((tq - tp[0]) @ nrm)[:, None] * nrm         # into p's plane
mesh, g = two(tp, tq)
bo, wo = quad.symmetric(default.near)
_, m = dense._near_group(g, np.array([0]), np.array([1]), bo, wo, K, ETA,
                         default, False, True, False)
_, m_ref = brute(tp, tq)
check('F. ... and for coplanar triangles that are apart',
      np.abs(m).max() / gram_scale < 1e-12 and np.abs(m_ref).max() < 1e-15,
      'max / Gram term %.1e' % (np.abs(m).max() / gram_scale))

# ---- G: the assembled matrix ----------------------------------------------
mesh = tm.icosphere(0.25 * LAM, 3)
rwg = tm.RWG(mesh)
ze, zm = dense.assemble(rwg, K, formulation='both')
ze1, zm1 = dense.assemble(rwg, K, formulation='both', workers=1)
check('G. threaded = serial, bit for bit',
      np.array_equal(ze, ze1) and np.array_equal(zm, zm1))
ze_only = dense.assemble(rwg, K, formulation='efie')
zm_only = dense.assemble(rwg, K, formulation='mfie')
check("G. 'both' = the separate assemblies",
      np.array_equal(ze, ze_only) and np.array_equal(zm, zm_only))
zc = dense.assemble(rwg, K, formulation='cfie', alpha=0.3)
check('G. CFIE = alpha Z_E + (1 - alpha) eta Z_M',
      rel(zc, 0.3 * ze + 0.7 * ETA * zm) < 1e-14,
      'rel %.1e' % rel(zc, 0.3 * ze + 0.7 * ETA * zm))
sym = rel(ze, ze.T)
check('G. Z_E symmetric', sym < 1e-6, '|Z - Z^T| / |Z| = %.1e' % sym)
gm = dense.gram(rwg)
ev = np.linalg.eigvalsh(gm)
check('G. Gram matrix symmetric positive definite',
      rel(gm, gm.T) < 1e-15 and ev.min() > 0,
      'cond %.1f' % (ev.max() / ev.min()))
bq, wq = quad.symmetric(8)
cur = rwg.current_at(np.eye(rwg.n), bq)                   # (nt, nq, 3, n)
wts = mesh.area[:, None] * wq[None, :]
gm_ref = np.einsum('tq,tqkm,tqkn->mn', wts, cur, cur)
check('G. Gram matrix = Int f_m . f_n by quadrature', rel(gm, gm_ref) < 1e-13,
      'rel %.1e' % rel(gm, gm_ref))
vv = rng.normal(size=(rwg.n, 2)) + 1j * rng.normal(size=(rwg.n, 2))
x_ref = np.linalg.solve(zc, vv)
zc_work = zc.copy()
x = dense.solve(dense.factor(zc_work), vv)
check('G. factor/solve (in place) = a plain solve',
      rel(x, x_ref) < 1e-12, 'rel %.1e' % rel(x, x_ref))
try:
    dense.assemble(tm.RWG(tm.plate(0.3, 0.3, 2, 2)), K, formulation='mfie')
    refused = False
except ValueError:
    refused = True
check('G. the MFIE refuses an open surface', refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
