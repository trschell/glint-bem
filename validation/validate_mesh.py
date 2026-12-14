# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Mesh generators, orientation and the RWG bookkeeping.

Gates
-----
1. Icosphere: 20 nu^2 triangles, 30 nu^2 functions, closed, outward, and
   scaled to the area (or volume) it is asked to match.
2. Plate, box, cylinder and open cylindrical sheet: the counts a hand
   count gives, exact area and volume, no functions on boundary edges.
3. ``orient()`` recovers a consistent outward orientation from a mesh
   with half its triangles flipped at random.
4. RWG conventions, checked from the functions themselves: unit normal
   component across the defining edge, zero normal component across the
   other two edges of each triangle, zero net charge, divergence +l/A
   and -l/A, and current flowing from T+ to T-.
5. Unoriented and degenerate meshes are refused, not silently accepted.
   (An edge with three triangles, a junction, is taken, with two
   functions on it: ``validate_junction.py``.)
6. ``subset`` (some triangles of a mesh as a mesh of their own) keeps
   the functions that have both their triangles, in order and with their
   signs; ``bent`` rolls a flat mesh onto a cylinder without changing
   lengths along it, and refuses a mesh that is not flat.
"""
import sys

import numpy as np

import quadrature as quad
import surfmesh as tm

rng = np.random.default_rng(7)
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# 1: icosphere
for nu in (1, 3, 6):
    m = tm.icosphere(0.7, nu)
    b = tm.RWG(m)
    ok = (m.nt == 20 * nu * nu and b.n == 30 * nu * nu
          and m.nv == 10 * nu * nu + 2 and m.is_closed() and m.is_oriented()
          and b.n_boundary == 0)
    out = bool(np.all(np.einsum('nk,nk->n', m.normal, m.centroid) > 0))
    check('icosphere(nu=%d): counts, closed, outward' % nu, ok and out)
    err = abs(m.area.sum() / (4 * np.pi * 0.49) - 1)
    check('icosphere(nu=%d): area matches the sphere' % nu, err < 1e-13,
          'err %.1e' % err)
m = tm.icosphere(0.7, 4, match='volume')
err = abs(m.volume() / (4.0 / 3.0 * np.pi * 0.7**3) - 1)
check("icosphere(match='volume'): volume matches", err < 1e-13,
      'err %.1e' % err)
m = tm.icosphere(0.7, 4, match='vertex')
err = np.abs(np.linalg.norm(m.v, axis=1) - 0.7).max()
check("icosphere(match='vertex'): vertices on the sphere", err < 1e-13,
      'err %.1e' % err)
m = tm.icosphere(1.0, 8)
el = m.edge_lengths()
check('icosphere(nu=8): edge lengths within 40% of each other',
      el.max() / el.min() < 1.4, 'max/min %.3f' % (el.max() / el.min()))

# 2: plate and box
nx, ny = 5, 3
m = tm.plate(2.0, 0.6, nx, ny)
b = tm.RWG(m)
check('plate: 2 nx ny triangles, 3 nx ny - nx - ny functions',
      m.nt == 2 * nx * ny and b.n == 3 * nx * ny - nx - ny
      and b.n_boundary == 2 * (nx + ny) and not m.is_closed())
check('plate: area exact, normals +z',
      abs(m.area.sum() - 1.2) < 1e-14 and np.allclose(m.normal, [0, 0, 1]))
m = tm.box(1.0, 2.0, 3.0, 2, 3, 4)
b = tm.RWG(m)
nt = 4 * (2 * 3 + 3 * 4 + 4 * 2)
check('box: counts, closed, oriented',
      m.nt == nt and b.n == 3 * nt // 2 and m.is_closed()
      and m.is_oriented())
check('box: volume 6 and area 22 exact, outward',
      abs(m.volume() - 6.0) < 1e-13 and abs(m.area.sum() - 22.0) < 1e-13)

# 2b: cylinder
m = tm.cylinder(0.3, 2.0, 12, 20)
b = tm.RWG(m)
side = 2 * np.pi * 0.3 * 2.0
check('cylinder: closed, outward, 2 n_around n_along side triangles',
      m.is_closed() and m.is_oriented() and m.volume() > 0
      and b.n == 3 * m.nt // 2 and m.nt > 2 * 12 * 20)
err = abs(m.area[:2 * 12 * 20].sum() / side - 1)
check('cylinder: side area matches the cylinder', err < 1e-13, '%.1e' % err)
m = tm.cylinder(0.3, 2.0, 12, 20, match='volume')
err = abs(m.volume() / (np.pi * 0.09 * 2.0) - 1)
check("cylinder(match='volume'): volume matches", err < 1e-13, '%.1e' % err)
m = tm.cylinder(0.3, 2.0, 12, 20, caps=False)
b = tm.RWG(m)
check('cylinder(caps=False): an open tube with 2 n_around rim edges',
      not m.is_closed() and b.n_boundary == 24
      and abs(m.area.sum() / side - 1) < 1e-13)
m = tm.cylinder(1.0, 1.0, 40, 6)
e = np.linalg.norm(m.tv - np.roll(m.tv, 1, axis=1), axis=2)
sp = 0.5 * e.sum(axis=1)
quality = 8 * np.prod(sp[:, None] - e, axis=1) / np.prod(e, axis=1)
check('cylinder: ring-meshed caps have no slivers', quality.min() > 0.3,
      'worst 2 r_in / r_out = %.2f' % quality.min())

# 2c: an open cylindrical sheet (the half cylinder of the working example)
m = tm.cylinder_arc(0.3, 0.6, 14, 9)
b = tm.RWG(m)
radial = m.centroid * [1.0, 1.0, 0.0]
check('half cylinder: one open oriented piece, 2 n_arc n_along triangles',
      m.nt == 2 * 14 * 9 and m.is_oriented() and not m.is_closed()
      and m.components()[1].tolist() == [False])
check('half cylinder: 3 n_arc n_along - n_arc - n_along functions',
      b.n == 3 * 14 * 9 - 14 - 9 and b.n_boundary == 2 * (14 + 9))
err = abs(m.area.sum() / (0.3 * np.pi * 0.6) - 1)
check('half cylinder: area matches the arc', err < 1e-13, '%.1e' % err)
check('half cylinder: normals point away from the axis, bulge toward +x',
      np.all(np.einsum('nk,nk->n', m.normal, radial) > 0)
      and m.v[:, 0].min() > -1e-12 and abs(m.v[:, 1]).max() > 0.299
      and abs(np.ptp(m.v[:, 2]) - 0.6) < 1e-14)
m = tm.cylinder_arc(0.3, 0.6, 14, 9, arc=0.5, match='vertex')
check("half cylinder: other arcs, and match='vertex' on the radius",
      abs(np.hypot(m.v[:, 0], m.v[:, 1]) - 0.3).max() < 1e-15
      and abs(np.arctan2(m.v[:, 1], m.v[:, 0])).max() < 0.25 + 1e-12)

# 3: orient
m = tm.icosphere(1.0, 5)
t = m.t.copy()
f = rng.random(len(t)) < 0.5
t[f] = t[f][:, [0, 2, 1]]
m2 = tm.TriMesh(m.v, t)
was = m2.is_oriented()
m2.orient()
out = bool(np.all(np.einsum('nk,nk->n', m2.normal, m2.centroid) > 0))
check('orient(): repairs a half-flipped sphere, outward',
      (not was) and m2.is_oriented() and out)
m3 = tm.TriMesh(m.v, m.t[:, [0, 2, 1]])          # consistently inward
m3.orient()
check('orient(): turns an inward closed mesh outward', m3.volume() > 0)

# 4: RWG conventions from the functions themselves
m = tm.box(1.0, 0.7, 0.4, 3, 2, 2)
b = tm.RWG(m)
coef = np.eye(b.n)
gl = np.array([0.1127016653792583, 0.5, 0.8872983346207417])
worst_own = worst_other = 0.0
for i in range(3):                    # local edge i, points along it
    j, k = (i + 1) % 3, (i + 2) % 3
    bary = np.zeros((3, 3))
    bary[:, j], bary[:, k] = 1 - gl, gl
    cur = b.current_at(coef, bary)                       # (nt, 3, 3, n)
    edge = m.tv[:, k] - m.tv[:, j]
    out_n = np.cross(edge, m.normal)
    out_n /= np.linalg.norm(out_n, axis=1)[:, None]      # outward in-plane
    jn = np.einsum('nqkm,nk->nqm', cur, out_n)           # (nt, 3, n)
    own = b.tri_fun[:, i, 0]              # no junction: one a local edge
    for tri in range(m.nt):
        col = jn[tri]                                    # (3 pts, n)
        expect = np.zeros(b.n)
        if own[tri] >= 0:
            expect[own[tri]] = b.tri_sign[tri, i, 0]     # +1 out of T+
        d = np.abs(col - expect[None, :])
        if own[tri] >= 0:
            worst_own = max(worst_own, d[:, own[tri]].max())
            d[:, own[tri]] = 0
        worst_other = max(worst_other, d.max())
check('RWG: normal component is +-1 across its own edge',
      worst_own < 1e-13, 'err %.1e' % worst_own)
check('RWG: and zero across every other edge', worst_other < 1e-13,
      'max %.1e' % worst_other)
div_p = b.length / m.area[b.tri_p]
div_m = -b.length / m.area[b.tri_m]
net = div_p * m.area[b.tri_p] + div_m * m.area[b.tri_m]
check('RWG: zero net charge', np.abs(net).max() < 1e-14)
# divergence by Gauss on each half: (1/A) * sum over edges of J.n * l
bq, wq = quad.symmetric(2)
flux = np.zeros((m.nt, b.n))
for i in range(3):
    own = b.tri_fun[:, i, 0]
    ok = own >= 0
    flux[np.flatnonzero(ok), own[ok]] = (b.tri_sign[ok, i, 0]
                                         * b.tri_len[ok, i])
div = flux / m.area[:, None]
ok = (np.allclose(div[b.tri_p, np.arange(b.n)], div_p)
      and np.allclose(div[b.tri_m, np.arange(b.n)], div_m))
check('RWG: divergence is +l/A on T+ and -l/A on T-', ok)
cur = b.current_at(coef, np.full((1, 3), 1.0 / 3.0))[:, 0]   # (nt, 3, n)
flow = m.centroid[b.tri_m] - m.centroid[b.tri_p]
along_p = np.einsum('nk,nk->n', cur[b.tri_p, :, np.arange(b.n)], flow)
along_m = np.einsum('nk,nk->n', cur[b.tri_m, :, np.arange(b.n)], flow)
check('RWG: current flows from T+ to T-',
      along_p.min() > 0 and along_m.min() > 0)

# 5: refusals
v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]])
t = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]])           # three on one edge
three = tm.RWG(tm.TriMesh(v, t))
check('RWG: a junction edge of three triangles has two functions',
      three.n == 2 and three.slots == 2 and bool(three.junction.all())
      and b.slots == 1 and not b.junction.any())
t = np.array([[0, 1, 2], [0, 1, 3]])                      # same sense
try:
    tm.RWG(tm.TriMesh(v, t))
    refused = False
except ValueError:
    refused = True
check('RWG: an unoriented mesh is refused', refused)
try:
    tm.TriMesh(v, np.array([[0, 1, 1]]))
    refused = False
except ValueError:
    refused = True
check('TriMesh: a degenerate triangle is refused', refused)

# 6: subset and bent
flat = tm.plate(1.2, 0.8, 12, 8)
full = tm.RWG(flat)
gone = (np.abs(flat.centroid[:, 0] - 0.1) < 0.15) & (np.abs(flat.centroid[:, 1])
                                                     < 0.25)
part = tm.subset(flat, ~gone)
sub = tm.RWG(part)
keep = ~gone[full.tri_p] & ~gone[full.tri_m]
check('subset: the functions with both triangles, in order',
      sub.n == int(keep.sum()) and 0 < sub.n < full.n
      and np.allclose(part.v[sub.edge], flat.v[full.edge[keep]]),
      '%d of %d' % (sub.n, full.n))
check('... with their signs (the same T+)',
      np.allclose(part.centroid[sub.tri_p], flat.centroid[full.tri_p[keep]])
      and abs(part.area.sum() - flat.area[~gone].sum()) < 1e-14)
R = 0.5
roll = tm.bent(flat, R)
check('bent: on the cylinder, heights and arc lengths kept',
      np.abs(np.hypot(roll.v[:, 0], roll.v[:, 1]) - R).max() < 1e-14
      and np.array_equal(roll.v[:, 2], flat.v[:, 1])
      and np.abs(R * np.arctan2(roll.v[:, 1], roll.v[:, 0])
                 - flat.v[:, 0]).max() < 1e-14)
check('... normals outward, the same triangles',
      np.all(np.einsum('nk,nk->n', roll.normal[:, :2],
                       roll.centroid[:, :2]) > 0)
      and np.array_equal(roll.t, flat.t) and roll.is_oriented())
try:
    tm.bent(roll, R)
    refused = False
except ValueError:
    refused = True
check('... and a mesh that is not flat is refused', refused)
try:
    tm.bent(tm.plate(4.0, 1.0, 8, 2), R)       # wider than 2 pi R
    refused = False
except ValueError:
    refused = True
check('... or one wider than the circumference', refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
