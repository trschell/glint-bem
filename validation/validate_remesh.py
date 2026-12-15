# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""A mesh made on a given surface (``remesh.remesh``).

The surfaces are drawn here the way a CAD program writes them: a box as
twelve triangles, a cylinder as strips from end to end and fans on its
ends, a sphere as rings with needles at its poles. Whether a vertex of
the new mesh lies on the given surface is asked of the surface's planes,
not of the remesher.

Gates
-----
1. Flat faces, exactly. A box of 12 triangles: closed, outward, its area
   and volume to rounding, its 8 corners among the vertices, every
   vertex on a face, and its 12 edges covered by mesh edges from end to
   end. No edge longer than 4/3 h, the mean edge near h, no triangle's
   shape under 0.5 and the median over 0.85.
2. An outline. An L-shaped plate of 4 triangles: its area and the length
   of its outline to rounding, its 6 corners kept (one of them
   re-entrant), every normal still up. A plate with a hole a quarter of
   h across: the hole is still a hole, of three edges or more (edges
   may be drawn together only where that leaves the surface as it was).
   And the last step: turning an edge can make a longer one of it, and
   that one is cut, so that no edge is left over 4/3 h. A vertex that
   leaves a triangle without area where it has been put on the surface
   is taken back and marked as off it.
3. A junction. A plate with a fin on it, 6 triangles: the fin's foot is
   covered from end to end by edges of three triangles, with two
   functions each, and the area is exact.
4. Curved surfaces. A cylinder of 48 strips and a sphere of 96 by 24
   facets: closed, every vertex on the given surface to rounding, the
   cylinder's two rims covered by mesh edges, area and volume within
   1 % under the given (the new facets are chords of it), and the
   needles gone: no triangle's shape under 0.5.
5. Thin, and already meshed. A plate a fifth of h thick stays closed
   with its volume to rounding, every vertex on the face it belongs to.
   A tube whose wall is thinner than a chord of length h sags off the
   outer face, so that the middle of such a chord is nearer to the
   inner face than to its own: every vertex is still on the face it
   belongs to, and the volume is the wall's. With the same tube taken
   as one patch, the search itself is asked: the nearest point that
   faces the way the chord does is on the outer face, the nearest of
   all on the inner. A cylinder given in strips 20 h long and a fifth
   of h wide is still a cylinder (drawn together at its rims with no
   eye on the surface, such strips end as chords through it). A mesh
   that already has edges of h keeps its number of triangles to 5 %.
   Nowhere here is a vertex left off the given surface, which would be
   a warning.

Not gated here, because none of these shapes needs them (taken out, the
checks above still pass): the two rules that keep long triangles to the
surface before they are cut, in the first drawing together and in the
turning of long edges. Their measure is on files (docs/prototype_plan.md,
prototype 18): without the first, one CAD part of 38 comes out with
eleven times its area.
6. ``angle``. An eight-sided column turns by 45 degrees at each of its
   long edges: at the default 40 they are kept and the area is the
   given one to rounding; at 60 they are not and triangles cut across
   them.
7. The given triangles do not show. A square given as 2 triangles and
   as a fan of 400 needles from one corner: meshes of the same number of
   triangles to 10 %, neither with a triangle's shape under 0.5.
8. The solution. The sphere remeshed at a tenth of a wavelength, with
   the CFIE: its RCS over the E plane within 0.15 dB of an icosphere's
   that has its vertices on the sphere as well, and within 0.5 dB of the
   Mie series. The box, the fin on a plate and the cylinder, with the
   EFIE: backscatter under four waves within 0.2, 0.4 and 0.3 dB of the
   structured meshes'. Measured 2026-12-14: 0.08 and 0.31 dB on the
   sphere; 0.05, 0.21 and 0.11 dB.
9. From a file. The cylinder written as a binary STL file in
   millimetres, read and remeshed: closed, on the given surface to
   single precision.
"""
import os
import shutil
import struct
import sys
import tempfile
import warnings

import numpy as np

import dense
import excitation as exc
import farfield as ff
import formulation
import mie
import remesh
import surfmesh as tm
from junction_shapes import tee

# a vertex left off the given surface is a warning from remesh(); on the
# shapes here there is to be none
warnings.filterwarnings('error', message='.*could not be put on the given.*')

fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# ---- surfaces as a CAD program writes them ----------------------------------
def cad_box(lx, ly, lz):
    return tm.box(lx, ly, lz, 1, 1, 1)


def cad_column(r, length, n):
    """A column of ``n`` flat sides, two long triangles each, with a fan
    of triangles from one vertex on either end."""
    ang = 2 * np.pi * np.arange(n) / n
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)
    v = np.concatenate([np.column_stack([ring, np.full(n, -0.5 * length)]),
                        np.column_stack([ring, np.full(n, 0.5 * length)])])
    t = []
    for i in range(n):
        j = (i + 1) % n
        t += [[i, j, n + j], [i, n + j, n + i]]
    for i in range(1, n - 1):
        t += [[0, i + 1, i], [n, n + i, n + i + 1]]
    return tm.TriMesh(v, np.array(t))


def cad_sphere(r, nlon, nlat):
    """Rings of latitude and two poles."""
    v = [[0.0, 0.0, r]]
    for i in range(1, nlat):
        th = np.pi * i / nlat
        for j in range(nlon):
            ph = 2 * np.pi * j / nlon
            v.append([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph),
                      r * np.cos(th)])
    v.append([0.0, 0.0, -r])

    def at(i, j):
        return 1 + (i - 1) * nlon + j % nlon

    t = []
    for j in range(nlon):
        t += [[0, at(1, j), at(1, j + 1)],
              [len(v) - 1, at(nlat - 1, j + 1), at(nlat - 1, j)]]
    for i in range(1, nlat - 1):
        for j in range(nlon):
            t += [[at(i, j), at(i + 1, j), at(i + 1, j + 1)],
                  [at(i, j), at(i + 1, j + 1), at(i, j + 1)]]
    return tm.TriMesh(np.array(v), np.array(t))


def cad_tube(r, wall, length, n):
    """A tube with a wall ``wall`` thick: ``n`` strips outside, ``n``
    inside, and a ring of them on either end."""
    ang = 2 * np.pi * np.arange(n) / n
    v = np.concatenate([
        np.column_stack([rad * np.cos(ang), rad * np.sin(ang), np.full(n, z)])
        for rad in (r, r - wall) for z in (-0.5 * length, 0.5 * length)])
    t = []
    for i in range(n):
        j = (i + 1) % n
        ob, ot, ib, it = i, n + i, 2 * n + i, 3 * n + i       # this column
        pb, pt, qb, qt = j, n + j, 2 * n + j, 3 * n + j       # and the next
        t += [[ob, pb, pt], [ob, pt, ot],                     # outside
              [ib, qt, qb], [ib, it, qt],                     # inside
              [ot, pt, qt], [ot, qt, it],                     # top
              [ob, qb, pb], [ob, ib, qb]]                     # bottom
    return tm.TriMesh(v, np.array(t))


def cad_holed(a, r, n):
    """A square plate of side ``a`` with a hole of ``n`` sides (a
    multiple of 4) and radius ``r`` in its middle, in triangles from the
    hole to the corners."""
    ang = 2 * np.pi * np.arange(n) / n
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n)])
    corners = 0.5 * a * np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0],
                                  [1, -1, 0]], dtype=float)
    v = np.concatenate([ring, corners])
    t = []
    for j in range(n):
        t.append([n + (4 * j) // n, j, (j + 1) % n])  # the corner of its quarter
    for k in range(4):
        t.append([n + k, n + (k + 1) % 4, ((k + 1) * n // 4) % n])
    t = np.array(t)
    up = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])[:, 2] > 0
    t[~up] = t[~up][:, [0, 2, 1]]
    return tm.TriMesh(v, t)


def cad_ell(a):
    """An L: a square of side ``a`` less a quarter of it."""
    v = np.array([[0, 0, 0], [a, 0, 0], [a, .5 * a, 0], [.5 * a, .5 * a, 0],
                  [.5 * a, a, 0], [0, a, 0]], dtype=float)
    return tm.TriMesh(v, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4],
                                   [0, 4, 5]]))


def cad_tee(a, hgt):
    """A plate in z = 0 in two halves and a fin on the line between."""
    v = np.array([[-.5 * a, -.5 * a, 0], [.5 * a, -.5 * a, 0], [.5 * a, 0, 0],
                  [-.5 * a, 0, 0], [.5 * a, .5 * a, 0], [-.5 * a, .5 * a, 0],
                  [-.5 * a, 0, hgt], [.5 * a, 0, hgt]], dtype=float)
    return tm.TriMesh(v, np.array([[0, 1, 2], [0, 2, 3], [3, 2, 4], [3, 4, 5],
                                   [3, 2, 7], [3, 7, 6]]))


def off_convex(given, points):
    """How far points are from the surface of a convex body given by its
    triangles: the largest of their heights over its faces, which is 0 on
    the surface, below 0 inside and above 0 outside."""
    return (points @ given.normal.T
            - np.einsum('nk,nk->n', given.normal, given.centroid)).max(axis=1)


def edge_stats(mesh, h):
    el = mesh.edge_lengths() / h
    q = mesh.quality()
    return el, q, ('%d triangles, edges %.2f to %.2f h (mean %.2f), shape '
                   '%.2f at worst, %.2f median'
                   % (mesh.nt, el.min(), el.max(), el.mean(), q.min(),
                      np.median(q)))


def covered(mesh, on_line):
    """Total length of the mesh edges that have both ends on a line
    (``on_line``: a mask over the vertices), and how many triangles the
    edges have at least and at most."""
    pairs, inv, counts, fwd = mesh._edges()
    both = on_line[pairs[:, 0]] & on_line[pairs[:, 1]]
    length = np.linalg.norm(mesh.v[pairs[both, 0]] - mesh.v[pairs[both, 1]],
                            axis=1).sum()
    return length, counts[both].min(), counts[both].max()


# ---- 1: flat faces, exactly ---------------------------------------------------
LX, LY, LZ, H = 1.0, 0.8, 0.6, 0.1
half = 0.5 * np.array([LX, LY, LZ])
given = cad_box(LX, LY, LZ)
m = remesh.remesh(given, H)
el, q, said = edge_stats(m, H)
check('a box of 12 triangles: closed and outward',
      m.is_closed() and m.is_oriented() and not m.inward().any(), said)
err = max(abs(m.area.sum() / given.area.sum() - 1),
          abs(m.volume() / (LX * LY * LZ) - 1))
check('... its area and its volume', err < 1e-12, '%.1e' % err)
face = np.abs(np.abs(m.v) - half) < 1e-13                 # (nv, 3)
corner = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                   for sz in (-1, 1)]) * half
kept = [np.abs(m.v - c).max(axis=1).min() for c in corner]
check('... every vertex on a face, the 8 corners among them',
      face.any(axis=1).all() and np.abs(m.v).max(axis=0).tolist()
      == half.tolist() and max(kept) == 0.0)
on_edge = face.sum(axis=1) >= 2
pairs = m._edges()[0]
same = (on_edge[pairs[:, 0]] & on_edge[pairs[:, 1]]
        & ((face[pairs[:, 0]] & face[pairs[:, 1]]).sum(axis=1) >= 2))
length = np.linalg.norm(m.v[pairs[same, 0]] - m.v[pairs[same, 1]], axis=1).sum()
check('... its 12 edges covered by mesh edges',
      abs(length / (4 * (LX + LY + LZ)) - 1) < 1e-12,
      '%d mesh edges' % same.sum())
check('... no edge over 4/3 h, the mean near h, good triangles',
      el.max() <= 4.0 / 3.0 + 1e-12 and 0.85 < el.mean() < 1.05
      and q.min() > 0.5 and np.median(q) > 0.85)

# ---- 2: an outline ------------------------------------------------------------
A = 1.0
given = cad_ell(A)
m = remesh.remesh(given, 0.07)
el, q, said = edge_stats(m, 0.07)
pairs, inv, counts, fwd = m._edges()
free = counts == 1
outline = np.linalg.norm(m.v[pairs[free, 0]] - m.v[pairs[free, 1]], axis=1).sum()
kept = [np.abs(m.v - c).max(axis=1).min() for c in given.v]
check('an L of 4 triangles: its area and its outline',
      abs(m.area.sum() / (0.75 * A * A) - 1) < 1e-12
      and abs(outline / (4 * A) - 1) < 1e-12 and counts.max() == 2, said)
check('... its 6 corners kept, every normal up, good triangles',
      max(kept) == 0.0 and np.all(m.normal[:, 2] > 0.999999)
      and np.abs(m.v[:, 2]).max() == 0.0 and q.min() > 0.5
      and el.max() <= 4.0 / 3.0 + 1e-12)

# a hole a quarter of h across: it cannot be given its round shape, and
# it may not be closed
given = cad_holed(A, 0.012, 12)
m = remesh.remesh(given, 0.1)
pairs, inv, counts, fwd = m._edges()
free = counts == 1
euler = m.nv - len(pairs) + m.nt
at_hole = free & (np.abs(m.v[pairs[:, 0]]).max(axis=1) < 0.4 * A)
length = np.linalg.norm(m.v[pairs[free, 0]] - m.v[pairs[free, 1]], axis=1).sum()
check('a plate with a hole a quarter of h across: the hole stays',
      abs(given.area.sum() - (A * A - 3 * 0.012 ** 2)) < 1e-12
      and euler == 0 and at_hole.sum() >= 3 and length > 4 * A + 0.05
      and np.all(m.normal[:, 2] > 0.999999) and m.components()[0].max() == 0,
      '%d free edges round it, V - E + F = %d' % (at_hole.sum(), euler))

# the end of it: turning an edge can make a longer one, which is cut. A
# flat triangle (143 degrees at c) on a tall one (55 at d), no edge over
# 4/3: turned, the edge from c to d is 1.35
kite = tm.TriMesh(np.array([[-0.6, 0, 0], [0.6, 0, 0], [0, 0.2, 0],
                            [0, -1.15, 0]]), np.array([[0, 1, 2], [1, 0, 3]]))
work = remesh._analyse(kite, np.cos(np.radians(40.0)))
before = kite.edge_lengths().max()
remesh._turn_edges(work)
turned = tm.TriMesh(work.v, work.t).edge_lengths().max()
work = remesh._analyse(kite, np.cos(np.radians(40.0)))
remesh._finish(work, 1.0, remesh._Given(work, 1.0))
done = tm.TriMesh(work.v, work.t)
check('turning an edge can lengthen it; the long one is then cut',
      before < 4.0 / 3.0 < turned and done.nt == 4
      and done.edge_lengths().max() < 4.0 / 3.0
      and abs(done.area.sum() - kite.area.sum()) < 1e-15,
      'longest edge %.3f, turned %.3f, at the end %.3f'
      % (before, turned, done.edge_lengths().max()))

# and a vertex that leaves a triangle without area where it has been put
# goes back, and is known to be off the surface
grid = tm.plate(2.0, 2.0, 2, 2)
work = remesh._analyse(grid, np.cos(np.radians(40.0)))
centre = int(np.flatnonzero(np.abs(grid.v).max(axis=1) < 1e-12)[0])
other = int(grid.t[(grid.t == centre).any(axis=1)].max())
was = work.v.copy()
work.v[centre] = was[other]                          # onto a neighbour
flat = (remesh._shape(work.v, work.t) < 1e-6).sum()
remesh._take_back(work, was, np.array([centre]), np.array([0.25]))
check('a vertex that leaves a triangle flat is taken back, and marked',
      flat >= 1 and np.array_equal(work.v, was) and work.slack[centre] == 0.25
      and work.slack.sum() == 0.25 and remesh._shape(work.v, work.t).min() > 0.5,
      '%d triangle(s) flat before' % flat)

# ---- 3: a junction ------------------------------------------------------------
given = cad_tee(A, 0.5 * A)
m = remesh.remesh(given, 0.08).orient()
el, q, said = edge_stats(m, 0.08)
foot = (np.abs(m.v[:, 1]) < 1e-13) & (np.abs(m.v[:, 2]) < 1e-13)
length, least, most = covered(m, foot)
rwg = tm.RWG(m)
cnt = np.bincount(m._edges()[2], minlength=4)
check('a fin on a plate, 6 triangles: the foot in edges of three',
      abs(length / A - 1) < 1e-12 and least == 3 and most == 3
      and cnt[4:].sum() == 0 and int(rwg.junction.sum()) == 2 * cnt[3],
      '%d edges of three, %s' % (cnt[3], said))
check('... its area, one open piece, good triangles',
      abs(m.area.sum() / (1.5 * A * A) - 1) < 1e-12
      and m.components()[1].tolist() == [False] and q.min() > 0.5)

# ---- 4: curved surfaces -------------------------------------------------------
R, LEN, NS = 0.3, 1.0, 48
given = cad_column(R, LEN, NS)
m = remesh.remesh(given, 0.06)
el, q, said = edge_stats(m, 0.06)
off = np.abs(off_convex(given, m.v)).max()
check('a cylinder of 48 strips: closed, every vertex on it',
      m.is_closed() and m.is_oriented() and not m.inward().any()
      and off < 1e-12, 'off by %.1e; %s' % (off, said))
ratio = (m.area.sum() / given.area.sum(), m.volume() / given.volume())
check('... area and volume within 1 % under the given',
      0.99 < ratio[0] <= 1.0 and 0.99 < ratio[1] <= 1.0,
      '%.4f and %.4f' % ratio)
side = np.abs(off_convex(tm.subset(given, np.arange(2 * NS)), m.v)) < 1e-12
for z in (-0.5 * LEN, 0.5 * LEN):
    rim = side & (np.abs(m.v[:, 2] - z) < 1e-13)
    length, least, most = covered(m, rim)
    full = 2 * NS * R * np.sin(np.pi / NS)
    check('... the rim at z = %+.1f covered by mesh edges' % z,
          0.99 < length / full <= 1.0 and least == 2 and most == 2,
          '%d vertices on it, %.4f of its length' % (rim.sum(), length / full))
check('... and the needles gone', q.min() > 0.5 and np.median(q) > 0.85
      and el.max() <= 4.0 / 3.0 + 1e-12,
      'given: shape %.3f at worst' % given.quality().min())
given = cad_sphere(0.5, 96, 24)
m = remesh.remesh(given, 0.08)
el, q, said = edge_stats(m, 0.08)
off = np.abs(off_convex(given, m.v)).max()
ratio = (m.area.sum() / given.area.sum(), m.volume() / given.volume())
check('a sphere of 96 by 24 facets: closed, every vertex on it',
      m.is_closed() and m.is_oriented() and not m.inward().any()
      and off < 1e-12 and 0.99 < ratio[0] <= 1.0 and 0.99 < ratio[1] <= 1.0,
      'off by %.1e; %s' % (off, said))
check('... and the needles at its poles gone',
      q.min() > 0.5 and np.median(q) > 0.85 and given.quality().min() < 0.2,
      'given: shape %.3f at worst' % given.quality().min())

# ---- 5: thin, and already meshed ----------------------------------------------
THICK = 0.02
given = cad_box(1.0, 1.0, THICK)
m = remesh.remesh(given, 0.1)
el, q, said = edge_stats(m, 0.1)
top, bottom = m.v[:, 2] == 0.5 * THICK, m.v[:, 2] == -0.5 * THICK
check('a plate a fifth of h thick: closed, its volume, two faces',
      m.is_closed() and abs(m.volume() / THICK - 1) < 1e-12
      and abs(m.area.sum() / given.area.sum() - 1) < 1e-12
      and np.all(top | bottom) and abs(int(top.sum()) - int(bottom.sum()))
      < 0.1 * top.sum(), said)
# a tube whose wall is thinner than the sag of a chord across h: the
# middle of an edge of the outer face is nearer to the inner one
RT, WALL, HT = 0.3, 0.003, 0.1
given = cad_tube(RT, WALL, 0.6, 96)
m = remesh.remesh(given, HT)
rad = np.hypot(m.v[:, 0], m.v[:, 1])
flat = RT * np.cos(np.pi / 96)                       # the strips, at mid-width
outer, inner = rad > flat - 0.2 * WALL, rad < RT - 0.8 * WALL
sag = HT ** 2 / (8 * RT)
check('a tube with a wall thinner than a chord sags: two faces',
      sag > WALL and given.is_closed() and m.is_closed() and m.is_oriented()
      and not m.inward().any() and np.all(outer | inner)
      and abs(int(outer.sum()) - int(inner.sum())) < 0.1 * outer.sum()
      and 0.9 < m.volume() / given.volume() < 1.0,
      '%d vertices outside, %d inside, volume %.3f of the given'
      % (outer.sum(), inner.sum(), m.volume() / given.volume()))
# the same tube with nothing called sharp, so that it is all one patch:
# the middle of a chord of its outer face is to be put on the outer
# face, which faces its way, and not on the inner, which is nearer
whole = remesh._analyse(given, -1.0)
finder = remesh._Given(whole, HT)
ang = np.radians(np.arange(5.0, 360.0, 17.0))
half = 0.5 * HT / RT                                 # a chord of length h
mid = np.column_stack([RT * np.cos(half) * np.cos(ang),
                       RT * np.cos(half) * np.sin(ang), 0.1 * np.cos(3 * ang)])
out = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(len(ang))])
reach = np.full(len(ang), 0.5 * HT)
home = np.zeros(len(ang), dtype=np.int64)
facing, hit = finder.onto_patch(mid, home, reach, out)
nearest = finder.onto_patch(mid, home, reach)[0]
r_facing = np.hypot(facing[:, 0], facing[:, 1])
r_nearest = np.hypot(nearest[:, 0], nearest[:, 1])
check('one patch with two faces: the face that faces the same way',
      whole.patch.max() == 0 and hit.all() and np.all(r_facing > flat - 1e-12)
      and np.all(r_nearest < RT - WALL + 1e-12)
      and np.abs(facing[:, 2] - mid[:, 2]).max() < 1e-12,
      'radius %.4f to %.4f facing, %.4f to %.4f nearest'
      % (r_facing.min(), r_facing.max(), r_nearest.min(), r_nearest.max()))
# strips 20 h long and a fifth of h wide round a cylinder: drawn together
# at the rims they would end as chords through it
given = cad_column(0.3, 2.0, 96)
m = remesh.remesh(given, 0.1)
el, q, said = edge_stats(m, 0.1)
off = np.abs(off_convex(given, m.v)).max()
check('strips 20 h long round a cylinder: still a cylinder',
      m.is_closed() and off < 1e-12 and 0.97 < m.volume() / given.volume()
      <= 1.0 and q.min() > 0.5 and el.max() <= 4.0 / 3.0 + 1e-12,
      'volume %.4f of the given; %s' % (m.volume() / given.volume(), said))
ball = tm.icosphere(0.5, 6)
edge = ball.edge_lengths().mean()
m = remesh.remesh(ball, edge)
check('a mesh with edges of h already: left much as it is',
      abs(m.nt / ball.nt - 1) < 0.05 and m.quality().min() > 0.8
      and m.is_closed(), '%d triangles for %d' % (m.nt, ball.nt))

# ---- 6: the angle -------------------------------------------------------------
given = cad_column(0.3, 1.0, 8)                      # turns by 45 degrees
kept = remesh.remesh(given, 0.07)
lost = remesh.remesh(given, 0.07, angle=60.0)
gap = (1 - kept.area.sum() / given.area.sum(),
       1 - lost.area.sum() / given.area.sum())
check('an eight-sided column: its long edges kept at 40 degrees',
      abs(gap[0]) < 1e-12 and np.abs(off_convex(given, kept.v)).max() < 1e-12,
      'area off by %.1e' % gap[0])
check('... and cut across at 60', 1e-4 < gap[1] < 0.05
      and np.abs(off_convex(given, lost.v)).max() < 1e-12,
      'area less by %.1e' % gap[1])

# ---- 7: the given triangles do not show -------------------------------------
two = tm.TriMesh(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float),
                 np.array([[0, 1, 2], [0, 2, 3]]))
N = 200
far = np.concatenate([np.column_stack([np.ones(N + 1), np.linspace(0, 1, N + 1)]),
                      np.column_stack([np.linspace(1, 0, N + 1)[1:],
                                       np.ones(N)])])
fan = tm.TriMesh(np.concatenate([[[0, 0, 0]],
                                 np.column_stack([far, np.zeros(len(far))])]),
                 np.array([[0, i, i + 1] for i in range(1, len(far))]))
a, b = remesh.remesh(two, 0.05), remesh.remesh(fan, 0.05)
check('a square as 2 triangles and as 400 needles: like meshes',
      abs(b.nt / a.nt - 1) < 0.1 and a.quality().min() > 0.5
      and b.quality().min() > 0.5 and np.median(b.quality()) > 0.85
      and abs(b.area.sum() - 1) < 1e-12 and abs(a.area.sum() - 1) < 1e-12,
      '%d and %d triangles, shape %.2f and %.2f at worst (given: %.0e)'
      % (a.nt, b.nt, a.quality().min(), b.quality().min(),
         fan.quality().min()))

# ---- 8: the solution ----------------------------------------------------------
LAM = 1.0
K0 = 2 * np.pi / LAM
RAD = 0.5 * LAM
theta = np.radians(np.arange(0, 181, 2))
rhat, theta_hat, phi_hat = ff.directions(theta, 0.0)


def sphere_rcs(mesh):
    rwg = tm.RWG(mesh)
    choice = formulation.Formulation(rwg, K0, cfie=[0])
    z = dense.assemble(rwg, K0, formulation=choice)
    v_e, v_m = exc.plane_wave(rwg, K0, direction=[0, 0, 1],
                              polarization=[1, 0, 0])
    current = np.linalg.solve(z, dense.combine(v_e, v_m, choice.weight))
    f = ff.far_field(rwg, current, K0, rhat)
    return 10 * np.log10(ff.rcs(np.einsum('dk,dk->d', f, theta_hat)))


exact = 10 * np.log10(mie.rcs(K0, RAD, theta, 0.0)[0])
m = remesh.remesh(cad_sphere(RAD, 64, 32), 0.1 * LAM)
ours = sphere_rcs(m)
theirs = sphere_rcs(tm.icosphere(RAD, 6, match='vertex'))
apart = (np.abs(ours - theirs).max(), np.abs(ours - exact).max())
check("a sphere remeshed: an icosphere's RCS, and Mie's",
      apart[0] < 0.15 and apart[1] < 0.5,
      '%.2f and %.2f dB, %d triangles' % (apart + (m.nt,)))
WAVES = (([0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
         ([0.0, np.sin(0.7), -np.cos(0.7)], [0.0, np.cos(0.7), np.sin(0.7)]),
         ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
         ([np.sin(1.1), 0.0, -np.cos(1.1)], [0.0, 1.0, 0.0]))


def backscatter(mesh):
    rwg = tm.RWG(mesh)
    z = dense.assemble(rwg, K0)
    out = []
    for d, p in WAVES:
        v = exc.plane_wave(rwg, K0, d, p)[0]
        out.append(10.0 * np.log10(4.0 * np.pi * abs(
            ff.monostatic(v, np.linalg.solve(z, v), K0)) ** 2))
    return np.array(out)


for name, given, ref, gate in (
        ('a box', cad_box(0.9, 0.7, 0.5), tm.box(0.9, 0.7, 0.5, 9, 7, 5), 0.2),
        ('a fin on a plate', cad_tee(LAM, 0.5 * LAM), tee(LAM, 10), 0.4),
        ('a cylinder', cad_column(0.3, 0.8, 48), tm.cylinder(0.3, 0.8, 19, 8),
         0.3)):
    m = remesh.remesh(given, 0.1 * LAM).orient()
    apart = np.abs(backscatter(m) - backscatter(ref)).max()
    check("%s remeshed: the structured mesh's backscatter" % name,
          apart < gate, '%.2f dB (gate %.1f), %d triangles for %d'
          % (apart, gate, m.nt, ref.nt))

# ---- 9: from a file -----------------------------------------------------------
given = cad_column(R, LEN, NS)
work = tempfile.mkdtemp(prefix='glint_remesh_')
try:
    path = os.path.join(work, 'column.stl')
    with open(path, 'wb') as fh:
        fh.write(b'a column, in millimetres'.ljust(80)
                 + struct.pack('<I', given.nt))
        for f in given.v[given.t] * 1e3:
            fh.write(struct.pack('<12fH', 0, 0, 0, *f.ravel().tolist(), 0))
    read = tm.read_stl(path, scale=1e-3)
    m = remesh.remesh(read, 0.06)
finally:
    shutil.rmtree(work, ignore_errors=True)
off = np.abs(off_convex(given, m.v)).max()
check('a cylinder from an STL file in millimetres, remeshed',
      read.nt == given.nt and m.is_closed() and m.is_oriented()
      and not m.inward().any() and off < 1e-7 and m.quality().min() > 0.5
      and 0.99 < m.volume() / given.volume() <= 1.0 + 1e-6,
      'off by %.1e, %d triangles' % (off, m.nt))
try:
    remesh.remesh(given, 0.0)
    refused = False
except ValueError:
    refused = True
check('refused: an edge length of 0', refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
