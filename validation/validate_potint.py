# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Closed-form triangle potential integrals against independent quadrature.

The references here share no code with ``potint.integrals``: brute-force
subdivision of the source triangle for points off it, a collapsed (Duffy)
rule centred on the observation point for points inside it, and two exact
identities.

Gates
-----
A. Off-plane points, 0.15 to 3 triangle sizes away: all eight integrals
   against 4096-piece subdivision.
B. In-plane points outside the triangle: the same, and omega == 0 to
   rounding.
C. In-plane points INSIDE the triangle (the self-term geometry): S and V
   against a Duffy rule about the point.
D. Points on the LINE of an edge, off the segment (R0 = 0, the case the
   three logarithm forms exist for): finite, and equal to brute force.
   Points ON the segment and at a vertex: S and V finite and continuous
   with their neighbourhood.
E. Solid angle: over a closed outward-oriented polyhedron, sum(omega) is
   -4 pi inside and 0 outside, to rounding.
F. Self double integral of 1/R: analytic inner + ``quadrature.self_rule``
   outer against the Eibert-Hansen closed form.
G. Touching pairs: the double integral of 1/R over (p, q) computed with p
   as the outer triangle and again with q as the outer one. The two runs
   use different points and different closed-form evaluations, so their
   difference measures the outer rules for shared edges and vertices.

Measured 2026-12-10 (relative error; n = nr = nv, q = qr = qv):
    self 1/R, worst of three shapes      n=8      n=10     n=12     n=16
        q=2                              7.5e-08  8.7e-09  1.5e-09  1.4e-10
        q=3                              8.9e-07  7.3e-08  1.2e-08  2.1e-10
    shared edge, worst of four folds
        q=2                              5.0e-08  1.3e-07  6.7e-09  2.3e-10
        q=3                              1.4e-06  1.8e-07  5.2e-08  1.5e-11
    shared vertex, worst of three folds
        q=2                              1.3e-09  8.5e-11  9.9e-12  3.3e-13
        q=3                              8.3e-09  6.7e-10  1.9e-11  2.7e-15
The worst shared-edge case is always the 150-degree fold, where the two
triangles nearly lie on top of each other.
"""
import sys

import numpy as np

import potint
import quadrature as quad

rng = np.random.default_rng(20261210)
fails = []


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def subdivide(tri, level):
    tris = np.asarray(tri, float)[None]
    for _ in range(level):
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        tris = np.concatenate([np.stack([a, ab, ca], 1),
                               np.stack([ab, b, bc], 1),
                               np.stack([ca, bc, c], 1),
                               np.stack([ab, bc, ca], 1)])
    return tris


def area_of(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[..., 1, :] - tris[..., 0, :],
                                         tris[..., 2, :] - tris[..., 0, :]),
                                axis=-1)


def cloud(tri, level=6, degree=8):
    """Points and area weights of a brute-force rule on `tri`."""
    tris = subdivide(tri, level)
    bary, w = quad.symmetric(degree)
    pts = np.einsum('ab,nbk->nak', bary, tris).reshape(-1, 3)
    wts = (area_of(tris)[:, None] * w[None, :]).ravel()
    return pts, wts


def brute(r, tri, pts=None, wts=None):
    if pts is None:
        pts, wts = cloud(tri)
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    n /= np.linalg.norm(n)
    w0 = np.dot(r - tri[0], n)
    rho = r - w0 * n
    d = pts - rho
    R = np.linalg.norm(r - pts, axis=1)
    out = {}
    for k in (-1, 1, 3):
        out['S%d' % k] = np.sum(wts * R**k)
        out['V%d' % k] = (wts * R**k) @ d
    out['gs'] = -(wts / R**3) @ d
    out['omega'] = w0 * np.sum(wts / R**3)
    return out


def analytic(r, tri):
    p = potint.integrals(r, tri)
    out = {}
    for k in (-1, 1, 3):
        out['S%d' % k] = p.S[k]
        out['V%d' % k] = p.V[k]
    out['gs'] = p.gs
    out['omega'] = p.omega
    return out


def worst_rel(a, b, keys):
    worst, where = 0.0, ''
    for key in keys:
        x, y = np.atleast_1d(a[key]), np.atleast_1d(b[key])
        scale = max(np.linalg.norm(y), 1e-300)
        e = np.linalg.norm(x - y) / scale
        if e > worst:
            worst, where = e, key
    return worst, where


ALL = ['S-1', 'S1', 'S3', 'V-1', 'V1', 'V3', 'gs', 'omega']


def random_triangle():
    while True:
        t = rng.normal(size=(3, 3))
        a = area_of(t)
        size = max(np.linalg.norm(t[i] - t[j]) for i, j in
                   ((0, 1), (1, 2), (2, 0)))
        if a > 0.15 * size * size:        # not a sliver
            return t, size


def frame(tri):
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    return n / np.linalg.norm(n)


# ---- A: off-plane points -------------------------------------------------
worst, where = 0.0, ''
for _ in range(6):
    tri, size = random_triangle()
    pts, wts = cloud(tri)
    n = frame(tri)
    c = tri.mean(0)
    for _ in range(6):
        lam = rng.dirichlet(np.ones(3)) * 2.2 - 0.4      # in and around
        foot = lam @ tri + (1 - lam.sum()) * c
        h = size * rng.uniform(0.15, 3.0) * rng.choice([-1, 1])
        r = foot + h * n
        e, key = worst_rel(analytic(r, tri), brute(r, tri, pts, wts), ALL)
        if e > worst:
            worst, where = e, key
check('A. off-plane points, 36 cases, 8 integrals', worst < 1e-9,
      'worst %.1e (%s)' % (worst, where))

# ---- B: in-plane, outside ------------------------------------------------
worst, where, omax = 0.0, '', 0.0
for _ in range(6):
    tri, size = random_triangle()
    pts, wts = cloud(tri, level=7)
    c = tri.mean(0)
    done = 0
    while done < 5:
        lam = rng.dirichlet(np.ones(3)) * 4.0 - 1.0
        if lam.min() > -0.25:               # keep clear of the triangle
            continue
        r = lam @ tri
        a = analytic(r, tri)
        e, key = worst_rel(a, brute(r, tri, pts, wts), ALL[:-1])
        omax = max(omax, abs(float(a['omega'])))
        if e > worst:
            worst, where = e, key
        done += 1
check('B. in-plane points outside, 30 cases', worst < 1e-8,
      'worst %.1e (%s)' % (worst, where))
check('B. omega is zero in the plane', omax < 1e-13,
      'max |omega| %.1e' % omax)

# ---- C: in-plane, inside (Duffy reference) -------------------------------
# About the point: r' = r + u * ((1-v) a + v b - r), area element
# 2 A_sub u du dv, R = u |...|. For k >= -1 the integrand u**(k+1) is a
# polynomial in u, so Gauss-Legendre is exact there. In v it is
# 1/|ray(v)|: smooth, but sharply peaked at the foot of the perpendicular
# when the point is near an edge (24 points in v left 5e-3; 96 left
# 4e-9), hence the 800.
from numpy.polynomial.legendre import leggauss
_x, _w = leggauss(8)
gu, gwu = 0.5 * (_x + 1), 0.5 * _w
_x, _w = leggauss(800)
gv, gwv = 0.5 * (_x + 1), 0.5 * _w
worst, where = 0.0, ''
for _ in range(6):
    tri, size = random_triangle()
    for _ in range(5):
        lam = rng.dirichlet(np.ones(3) * 1.5)
        r = lam @ tri
        acc = dict(('S%d' % k, 0.0) for k in (-1, 1, 3))
        acc.update(dict(('V%d' % k, np.zeros(3)) for k in (-1, 1, 3)))
        for i in range(3):
            a_, b_ = tri[(i + 1) % 3], tri[(i + 2) % 3]
            asub = area_of(np.stack([r, a_, b_]))
            U, V = np.meshgrid(gu, gv, indexing='ij')
            W = np.outer(gwu, gwv) * 2.0 * asub * U
            ray = ((1 - V)[..., None] * a_ + V[..., None] * b_) - r
            d = U[..., None] * ray
            R = np.linalg.norm(d, axis=-1)
            for k in (-1, 1, 3):
                acc['S%d' % k] += np.sum(W * R**k)
                acc['V%d' % k] = acc['V%d' % k] + np.einsum(
                    'ij,ijk->k', W * R**k, d)
        e, key = worst_rel(analytic(r, tri), acc,
                           ['S-1', 'S1', 'S3', 'V-1', 'V1', 'V3'])
        if e > worst:
            worst, where = e, key
check('C. in-plane points inside, 30 cases, 6 integrals', worst < 1e-11,
      'worst %.1e (%s)' % (worst, where))

# ---- D: on the line of an edge, off the segment --------------------------
worst, where, finite = 0.0, '', True
for _ in range(4):
    tri, size = random_triangle()
    pts, wts = cloud(tri, level=7)
    n = frame(tri)
    for i in range(3):
        a, b = tri[(i + 1) % 3], tri[(i + 2) % 3]
        for tpar in (-0.9, -0.35, 1.3, 2.1):      # both ends, near and far
            for h in (0.0, 0.4 * size):
                r = a + tpar * (b - a) + h * n
                an = analytic(r, tri)
                finite &= all(np.all(np.isfinite(an[key])) for key in ALL)
                keys = ALL[:-1] if h == 0.0 else ALL
                e, key = worst_rel(an, brute(r, tri, pts, wts), keys)
                if e > worst:
                    worst, where = e, key
check('D. on an edge line, off the segment: finite', finite)
check('D. on an edge line, off the segment, 96 cases', worst < 1e-8,
      'worst %.1e (%s)' % (worst, where))

KEYS_SV = ['S-1', 'S1', 'S3', 'V-1', 'V1', 'V3']
finite, worst = True, 0.0
for _ in range(4):
    tri, size = random_triangle()
    cen = tri.mean(0)
    spots = [0.5 * (tri[0] + tri[1]), 0.3 * tri[1] + 0.7 * tri[2],
             tri[0], tri[2]]
    for r in spots:
        on = analytic(r, tri)
        finite &= all(np.all(np.isfinite(on[key])) for key in KEYS_SV)
        near = analytic(r + 1e-7 * (cen - r), tri)
        e, key = worst_rel(on, near, KEYS_SV)
        worst = max(worst, e)
check('D. ON an edge segment / at a vertex: S and V finite', finite)
check('D. ... and continuous with a point 1e-7 away', worst < 1e-5,
      'worst %.1e' % worst)

# ---- E: solid angle over closed polyhedra --------------------------------
tet_v = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.],
                  [-1., -1., 1.]])
tet_f = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
cube_v = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.)
                   for z in (0., 1.)])
quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
         (0, 2, 6, 4), (1, 5, 7, 3)]
cube_f = []
for a, b, c, d in quads:
    cube_f += [(a, b, c), (a, c, d)]


def outward(v, faces):
    cen = v.mean(0)
    tris = []
    for f in faces:
        t = v[list(f)]
        if np.dot(frame(t), t.mean(0) - cen) < 0:
            t = t[[0, 2, 1]]
        tris.append(t)
    return np.array(tris)


for name, v, faces in (('tetrahedron', tet_v, tet_f),
                       ('cube', cube_v, cube_f)):
    tris = outward(v, faces)
    cen = v.mean(0)
    e_in = e_out = 0.0
    for _ in range(20):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        r_in = cen + 0.25 * rng.uniform() * d * np.ptp(v, axis=0).min()
        r_out = cen + (2.0 + 3.0 * rng.uniform()) * d * np.ptp(v, 0).max()
        e_in = max(e_in, abs(potint.integrals(r_in, tris).omega.sum()
                             + 4 * np.pi))
        e_out = max(e_out, abs(potint.integrals(r_out, tris).omega.sum()))
    check('E. %s: sum(omega) = -4 pi inside' % name, e_in < 1e-12,
          'err %.1e' % e_in)
    check('E. %s: sum(omega) = 0 outside' % name, e_out < 1e-12,
          'err %.1e' % e_out)

# ---- F: the self double integral of 1/R ----------------------------------
shapes = {
    'equilateral': np.array([[0., 0, 0], [1, 0, 0], [.5, np.sqrt(.75), 0]]),
    'right': np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]),
    'skinny 1:6': np.array([[0., 0, 0], [1, 0, 0], [.3, 1 / 6., 0]]),
}
SIZES = (6, 8, 10, 12, 16)
print('   self 1/R, relative error against the closed form '
      '[self_rule(n, n), q=3]:')
print('   %-13s %s' % ('shape', '  '.join('n=%-5d' % n for n in SIZES)))
worst = 0.0
for name, tri in shapes.items():
    exact = potint.self_inverse_distance(tri)
    row = []
    for n in SIZES:
        b, w = quad.self_rule(n, n)
        val = area_of(tri) * np.sum(w * potint.integrals(b @ tri, tri).S[-1])
        row.append(abs(val - exact) / exact)
    print('   %-13s %s' % (name, '  '.join('%.1e' % e for e in row)))
    worst = max(worst, row[SIZES.index(10)])
check('F. self 1/R with self_rule(10,10), three shapes', worst < 5e-7,
      'worst %.1e' % worst)


# ---- G: touching pairs, outer and inner triangle exchanged ---------------
def double_inv(outer, inner, bary, w):
    return area_of(outer) * np.sum(
        w * potint.integrals(bary @ outer, inner).S[-1])


def hinge(angle_deg):
    """Two triangles sharing the edge (0,0,0)-(1,0,0), folded by `angle`.

    0 degrees is coplanar and side by side; 180 would lay q on top of p.
    """
    a, b = np.array([0., 0, 0]), np.array([1., 0, 0])
    c = np.array([0.4, 0.8, 0.0])
    th = np.radians(angle_deg)
    d = np.array([0.6, -0.7 * np.cos(th), 0.7 * np.sin(th)])
    return np.stack([a, b, c]), np.stack([b, a, d])


print('   shared edge, 1/R, |I(p outer) - I(q outer)| / I '
      '[edge_rule(n, n), q=3]:')
print('   %-10s %s' % ('fold', '  '.join('n=%-5d' % n for n in SIZES)))
worst = 0.0
for ang in (0.0, 30.0, 90.0, 150.0):
    p, q = hinge(ang)
    row = []
    for n in SIZES:
        # the shared edge is opposite vertex 2 in both triangles
        b, w = quad.edge_rule(2, n, n)
        i1 = double_inv(p, q, b, w)
        i2 = double_inv(q, p, b, w)
        row.append(abs(i1 - i2) / abs(i1))
    print('   %-10s %s' % ('%g deg' % ang, '  '.join('%.1e' % e
                                                     for e in row)))
    worst = max(worst, row[SIZES.index(10)])
check('G. shared edge with edge_rule(10,10), four folds', worst < 1e-6,
      'worst %.1e' % worst)

print('   shared vertex, 1/R, the same difference '
      '[vertex_rule(n, n), q=3]:')
print('   %-10s %s' % ('fold', '  '.join('n=%-5d' % n for n in SIZES)))
worst = 0.0
for ang in (0.0, 45.0, 120.0):
    th = np.radians(ang)
    p = np.array([[0., 0, 0], [1, 0, 0], [0.3, 0.9, 0]])
    q = np.array([[0., 0, 0],
                  [-0.8, -0.5 * np.cos(th), 0.5 * np.sin(th)],
                  [-0.2, -1.0 * np.cos(th), 1.0 * np.sin(th)]])
    row = []
    for n in SIZES:
        b, w = quad.vertex_rule(0, n, n)       # vertex 0 is the shared one
        i1 = double_inv(p, q, b, w)
        i2 = double_inv(q, p, b, w)
        row.append(abs(i1 - i2) / abs(i1))
    print('   %-10s %s' % ('%g deg' % ang, '  '.join('%.1e' % e
                                                     for e in row)))
    worst = max(worst, row[SIZES.index(10)])
check('G. shared vertex with vertex_rule(10,10), three folds', worst < 1e-8,
      'worst %.1e' % worst)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
