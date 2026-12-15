# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""A mesh of a set edge length on a surface that is given by triangles.

A surface that comes from a CAD program (an STL file,
:func:`surfmesh.read_stl`) is geometry, not a mesh: its triangles are as
large as the flatness of the part lets them be and as thin as it takes.
:func:`remesh` makes a mesh of it for the solver: triangles near
equilateral with edges near a length ``h``, their vertices on the given
surface.

The method is the isotropic remeshing of Botsch and Kobbelt (M. Botsch
and L. Kobbelt, "A remeshing approach to multiresolution modeling",
Symposium on Geometry Processing, 2004), which needs no map of the
surface onto a plane and so no cutting of it into pieces that have one.
A few times over,

1. every edge longer than ``4/3 h`` is cut in two;
2. every edge shorter than ``4/5 h`` is drawn together into one of its
   ends, where that leaves the surface as it was;
3. an edge between two triangles is turned to join their two other
   corners where the angles facing it add up to more than a half turn
   (the Delaunay rule), which is what removes flat triangles;
4. every vertex is moved toward the middle of its neighbours, along the
   surface, and put back ONTO the given surface: the nearest point of
   it, found exactly.

What the surface has that must stay
-----------------------------------
* A SHARP EDGE: an edge of the given surface whose two triangles turn by
  more than ``angle``, a free edge (one triangle), or a junction (three
  or more). Sharp edges form CURVES. The mesh keeps every curve as a
  chain of its own edges: an edge of the mesh on a curve is never
  turned, a vertex on a curve moves along it only, and is drawn together
  only with its neighbour on the curve.
* A CORNER: a vertex where a curve ends, where curves meet, or where one
  turns by more than ``angle``. It is never moved.
* A PATCH: the triangles within the sharp edges round them. A vertex
  inside a patch is put back onto that patch and no other, so the two
  faces of a thin plate do not catch each other's vertices however
  close they lie.

So a box keeps its eight corners and twelve edges to the last bit, a
plate its outline, and a fin on a plate its foot, with three triangles
on each of the foot's edges.

Limits
------
* One length for the whole surface. A part of it narrower than ``h``
  between two curves (the rim of a thin plate) is spanned by triangles
  as narrow as it is, and a curve with a radius well under ``h`` (a
  small hole) keeps a few of its vertices only.
* The mesh is no better than the surface's own curves: a gap in the
  given surface (a seam that was never closed) is a free edge, and is
  kept as one.
"""
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from surfmesh import TriMesh

LOW, HIGH = 0.8, 4.0 / 3.0            # of h: shorter is drawn together,
#                                       longer is cut
_TURN = 0.3                           # cosine: no triangle may turn by more
#                                       under a single step
_ROUNDS = 60


# ---------------------------------------------------------------------------
# small tools
# ---------------------------------------------------------------------------
def _edges(t, nv):
    """The edges of triangles ``t``: ``(key, pairs, inv, counts)`` with
    ``key`` sorted, ``pairs`` (ne, 2) their vertices (lower first),
    ``inv`` (nt, 3) the edge opposite each corner and ``counts`` the
    triangles on each."""
    a, b = t[:, [1, 2, 0]], t[:, [2, 0, 1]]
    key = np.minimum(a, b) * np.int64(nv) + np.maximum(a, b)
    key, inv, counts = np.unique(key.ravel(), return_inverse=True,
                                 return_counts=True)
    return (key, np.stack([key // nv, key % nv], axis=1),
            inv.reshape(-1, 3), counts)


def _has(sorted_keys, keys):
    """Which of ``keys`` are among ``sorted_keys``, and where."""
    if len(sorted_keys) == 0:
        return np.zeros(len(keys), dtype=bool), np.zeros(len(keys), np.int64)
    pos = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return sorted_keys[pos] == keys, pos


def _runs(start, count):
    """For rows ``i`` that each own ``count[i]`` items from ``start[i]``
    on: the row of every item, and the item."""
    row = np.repeat(np.arange(len(count)), count)
    step = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    return row, np.repeat(start, count) + step


def _cross(v, t):
    return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])


def _shape(v, t):
    """The quality of triangles ``t`` (:meth:`TriMesh.quality`), 0 for
    one without area."""
    a, b, c = (np.linalg.norm(v[t[:, i - 1]] - v[t[:, i - 2]], axis=1)
               for i in range(3))
    twice = np.linalg.norm(_cross(v, t), axis=1)
    den = a * b * c * (a + b + c)
    return np.where(den > 0.0, 4.0 * twice ** 2 / np.where(den > 0.0, den, 1.0),
                    0.0)


def _unit_dot(n1, n2):
    """Cosine of the angle between rows; 1 where either is zero."""
    den = np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1)
    return np.where(den > 0.0, np.einsum('nk,nk->n', n1, n2)
                    / np.where(den > 0.0, den, 1.0), 1.0)


def _lowest(index, value, n):
    """The least ``value`` given to each of ``n`` slots (``index``), and
    a number above them all where none is."""
    out = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(out, index, value)
    return out


# ---------------------------------------------------------------------------
# the surface being worked on
# ---------------------------------------------------------------------------
class _Surface(object):
    """Triangles with what must stay marked on them.

    ``patch`` (nt,) is the patch of each triangle. A vertex has a
    ``kind``: 0 inside a patch (``home``), 1 on a curve (``curve``), 2 a
    corner. ``fe`` (nf, 2) are the edges on curves, lower vertex first,
    and ``fcurve`` the curve of each.
    """

    def __init__(self, v, t, patch, kind, curve, home, fe, fcurve):
        self.v, self.t, self.patch = v, t, patch
        self.kind, self.curve, self.home = kind, curve, home
        self.fe, self.fcurve = fe, fcurve
        # a vertex is on the given surface, or, where it could not be
        # put there without spoiling a triangle, within ``slack`` of it
        self.slack = np.zeros(len(v))

    def on_curve(self, key, nv):
        """The curve of each edge ``key``, -1 for an edge on none."""
        fkey = self.fe[:, 0] * np.int64(nv) + self.fe[:, 1]
        order = np.argsort(fkey)
        hit, pos = _has(fkey[order], key)
        if len(fkey) == 0:
            return -np.ones(len(key), dtype=np.int64)
        return np.where(hit, self.fcurve[order][pos], -1)


def _analyse(mesh, cos_sharp):
    """The sharp edges, curves, corners and patches of a mesh."""
    v, t = mesh.v, mesh.t
    nv, nt = len(v), len(t)
    key, pairs, inv, counts = _edges(t, nv)
    order = np.argsort(inv.ravel(), kind='stable')
    start = np.cumsum(counts) - counts
    two = np.flatnonzero(counts == 2)
    t1, t2 = order[start[two]] // 3, order[start[two] + 1] // 3
    sharp = counts != 2
    sharp[two] = np.einsum('nk,nk->n', mesh.normal[t1],
                           mesh.normal[t2]) < cos_sharp
    smooth = ~sharp[two]
    graph = coo_matrix((np.ones(int(smooth.sum())),
                        (t1[smooth], t2[smooth])), shape=(nt, nt))
    patch = connected_components(graph, directed=False)[1].astype(np.int64)
    fe = pairs[sharp]
    nf = len(fe)
    # the sharp edges at each vertex
    vert = np.concatenate([fe[:, 0], fe[:, 1]])
    other = np.concatenate([fe[:, 1], fe[:, 0]])
    edge = np.concatenate([np.arange(nf), np.arange(nf)])
    by = np.argsort(vert, kind='stable')
    vert, other, edge = vert[by], other[by], edge[by]
    deg = np.bincount(vert, minlength=nv)
    first = np.cumsum(deg) - deg
    kind = np.where(deg > 0, 2, 0).astype(np.int64)
    pair = np.flatnonzero(deg == 2)
    p, q = other[first[pair]], other[first[pair] + 1]
    straight = _unit_dot(v[pair] - v[p], v[q] - v[pair]) >= cos_sharp
    kind[pair[straight]] = 1
    # curves: sharp edges joined through the vertices that are not corners
    through = pair[straight]
    graph = coo_matrix((np.ones(len(through)),
                        (edge[first[through]], edge[first[through] + 1])),
                       shape=(nf, nf))
    fcurve = connected_components(graph, directed=False)[1].astype(np.int64)
    curve = -np.ones(nv, dtype=np.int64)
    curve[through] = fcurve[edge[first[through]]]
    home = -np.ones(nv, dtype=np.int64)
    home[t.ravel()] = np.repeat(patch, 3)
    home[kind != 0] = -1
    return _Surface(v.copy(), t.copy(), patch, kind, curve, home, fe, fcurve)


# ---------------------------------------------------------------------------
# the nearest point of the given surface
# ---------------------------------------------------------------------------
def _on_triangle(p, tri):
    """The point of each triangle ``tri`` (m, 3, 3) nearest to ``p``
    (m, 3), and its distance squared."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    d00 = np.einsum('nk,nk->n', ab, ab)
    d01 = np.einsum('nk,nk->n', ab, ac)
    d11 = np.einsum('nk,nk->n', ac, ac)
    d20 = np.einsum('nk,nk->n', ap, ab)
    d21 = np.einsum('nk,nk->n', ap, ac)
    den = d00 * d11 - d01 * d01
    safe = np.where(den > 0.0, den, 1.0)
    u = (d11 * d20 - d01 * d21) / safe
    w = (d00 * d21 - d01 * d20) / safe
    inside = (den > 0.0) & (u >= 0.0) & (w >= 0.0) & (u + w <= 1.0)
    q = a + u[:, None] * ab + w[:, None] * ac
    best = np.where(inside, np.einsum('nk,nk->n', p - q, p - q), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        qs, d2 = _on_segment(p, s, e)
        take = ~inside & (d2 < best)
        q[take], best[take] = qs[take], d2[take]
    return q, best


def _on_segment(p, s, e):
    se = e - s
    len2 = np.einsum('nk,nk->n', se, se)
    along = np.clip(np.einsum('nk,nk->n', p - s, se)
                    / np.where(len2 > 0.0, len2, 1.0), 0.0, 1.0)
    q = s + along[:, None] * se
    return q, np.einsum('nk,nk->n', p - q, p - q)


def _cover_triangles(tri, step):
    """Points on triangles ``tri`` (n, 3, 3) such that no point of a
    triangle is farther than ``1.12 step`` from one of its own: rows
    along its longest edge, ``step`` apart or less, and points along
    each row likewise. (The row next below a point of the triangle is
    within ``step`` of it and holds its foot, the angles at the longest
    edge being acute, and a point of that row is within half a step of
    the foot.) A long thin triangle gets a row or two of many points,
    not a lattice. Returns the points and the triangle of each."""
    side = np.stack([np.linalg.norm(tri[:, (k + 2) % 3] - tri[:, (k + 1) % 3],
                                    axis=1) for k in range(3)], axis=1)
    k = np.argmax(side, axis=1)
    i = np.arange(len(tri))
    c, a, b = tri[i, k], tri[i, (k + 1) % 3], tri[i, (k + 2) % 3]
    base = side[i, k]
    height = np.linalg.norm(np.cross(b - a, c - a), axis=1) / base
    rows = np.maximum(np.ceil(height / step), 1).astype(np.int64)
    owner, j = _runs(np.zeros(len(tri), dtype=np.int64), rows + 1)
    up = j / rows[owner]                              # 0 on the base, 1 at c
    count = np.ceil(base[owner] * (1.0 - up) / step).astype(np.int64) + 1
    row, m = _runs(np.zeros(len(owner), dtype=np.int64), count)
    along = m / np.maximum(count[row] - 1, 1)
    o, u = owner[row], up[row]
    start = a[o] + u[:, None] * (c[o] - a[o])
    return (start + (along * (1.0 - u))[:, None] * (b[o] - a[o])), o


def _cover_segments(seg, step):
    """The same for segments ``seg`` (n, 2, 3): points ``step`` apart or
    less along each, its two ends among them."""
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    count = np.ceil(length / step).astype(np.int64) + 1
    owner, m = _runs(np.zeros(len(seg), dtype=np.int64), count)
    along = m / (count[owner] - 1)
    return seg[owner, 0] + along[:, None] * (seg[owner, 1] - seg[owner, 0]), \
        owner


class _Finder(object):
    """The nearest point of a set of items (triangles, or segments) that
    each have an identity (a patch, or a curve), asked for many points
    at once, each of its own identity.

    The items are searched through points that cover them: no point of
    an item is farther than ``cover`` from one of these. An item can
    then hold a point nearer than ``d`` only if one of its covering
    points is within ``d + cover``, whatever its size and shape, and a
    tree of the covering points finds those. The identity is a fourth
    coordinate that puts items of different identities far apart."""

    def __init__(self, points, owner, ident, far, cover, closest,
                 normal=None):
        self.owner, self.far, self.cover, self.closest = (owner, far, cover,
                                                          closest)
        self.normal = normal
        self.items = int(owner.max()) + 1
        self.tree = cKDTree(np.column_stack([points, far * ident[owner]]))

    def __call__(self, p, ident, within, normal=None):
        """For points ``p`` the nearest point of the items of identity
        ``ident``, and whether one was found. ``within`` is, for each, a
        distance inside which a point of such an item is known to lie.
        With ``normal`` (one a point), a triangle that faces the other
        way is not taken: where a patch folds back on itself, round the
        edge of a blade, a vertex of one face is not to land on the
        other."""
        out = p.copy()
        start = within * (1.0 + 1e-9) + 1e-300
        found = start.copy()
        q4 = np.column_stack([p, self.far * ident])
        tree, cover = self.tree, self.cover
        # those that have to look far, apart from the many that do not
        wide = found > 4.0 * cover
        for group in (np.flatnonzero(~wide), np.flatnonzero(wide)):
            k = 8
            while len(group):
                kk = min(k, tree.n)
                dist, idx = tree.query(
                    q4[group], k=kk,
                    distance_upper_bound=found[group].max() + cover)
                dist = dist.reshape(len(group), kk)
                idx = np.minimum(idx.reshape(len(group), kk), tree.n - 1)
                row, col = np.nonzero(dist <= found[group][:, None] + cover)
                if len(row):
                    pair = np.unique(row * np.int64(self.items)
                                     + self.owner[idx[row, col]])
                    row, item = pair // self.items, pair % self.items
                    q, d2 = self.closest(p[group[row]], item)
                    if normal is not None:
                        away = np.einsum('nk,nk->n', self.normal[item],
                                         normal[group[row]]) <= 0.0
                        d2 = np.where(away, np.inf, d2)
                    by = np.lexsort((d2, row))
                    row, q, d = row[by], q[by], np.sqrt(d2[by])
                    lead = np.ones(len(row), dtype=bool)
                    lead[1:] = row[1:] != row[:-1]
                    hit, q, d = group[row[lead]], q[lead], d[lead]
                    nearer = d < found[hit]
                    found[hit[nearer]], out[hit[nearer]] = d[nearer], q[nearer]
                more = (dist[:, -1] <= found[group] + cover) & (kk < tree.n)
                group = group[more]
                k *= 4
        return out, found < start


class _Given(object):
    """The given surface, kept to put vertices back onto: its triangles
    by patch and its sharp edges by curve."""

    def __init__(self, surface, size):
        tri, seg = surface.v[surface.t], surface.v[surface.fe]
        far = 8.0 * (np.linalg.norm(np.ptp(surface.v, axis=0)) + size)
        step = 0.5 * size
        points, owner = _cover_triangles(tri, step)
        self._patch = _Finder(
            points, owner, surface.patch, far, np.sqrt(1.25) * step,
            lambda pts, i: _on_triangle(pts, tri[i]),
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        if len(seg):
            points, owner = _cover_segments(seg, step)
            self._curve = _Finder(
                points, owner, surface.fcurve, far, 0.5 * step,
                lambda pts, i: _on_segment(pts, seg[i, 0], seg[i, 1]))

    def onto_patch(self, p, patch, within, normal=None):
        """The nearest points of the patches, and which were found."""
        out, hit = np.empty_like(p), np.zeros(len(p), dtype=bool)
        for lo in range(0, len(p), 200000):
            part = slice(lo, lo + 200000)
            out[part], hit[part] = self._patch(
                p[part], patch[part], within[part],
                None if normal is None else normal[part])
        return out, hit

    def onto_curve(self, p, curve, within):
        if len(p) == 0:
            return p.copy(), np.zeros(0, dtype=bool)
        return self._curve(p, curve, within)


# ---------------------------------------------------------------------------
# 1: long edges cut
# ---------------------------------------------------------------------------
def _cut_long(s, limit, given):
    """Cut every edge longer than ``limit`` at its middle, and again
    until none is. A triangle with one, two or three of its edges cut
    becomes two, three or four. New vertices are put onto the given
    surface (``given``; None leaves them where they are, which is on the
    triangles as they were)."""
    for _ in range(_ROUNDS):
        v, t = s.v, s.t
        nv = len(v)
        key, pairs, inv, counts = _edges(t, nv)
        length = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1)
        cut = np.flatnonzero(length > limit)
        if len(cut) == 0:
            return
        new = -np.ones(len(key), dtype=np.int64)
        new[cut] = nv + np.arange(len(cut))
        curve = s.on_curve(key, nv)
        s.v = np.concatenate([v, 0.5 * (v[pairs[cut, 0]] + v[pairs[cut, 1]])])
        sharp = curve[cut] >= 0
        s.kind = np.concatenate([s.kind, np.where(sharp, 1, 0)])
        s.curve = np.concatenate([s.curve, curve[cut]])
        home = -np.ones(len(s.v), dtype=np.int64)
        home[:nv] = s.home
        mid = new[inv]                                    # (nt, 3)
        marked = mid >= 0
        home[mid[marked]] = np.repeat(s.patch, 3)[marked.ravel()]
        home[nv:][sharp] = -1
        s.home = home
        keep = np.ones(len(s.fe), dtype=bool)
        fkey = s.fe[:, 0] * np.int64(nv) + s.fe[:, 1]
        hit, pos = _has(key[cut], fkey)
        keep[hit] = False
        halves = cut[sharp]
        s.fe = np.concatenate([
            s.fe[keep],
            np.stack([pairs[halves, 0], new[halves]], axis=1),
            np.stack([pairs[halves, 1], new[halves]], axis=1)])
        s.fcurve = np.concatenate([s.fcurve[keep], curve[halves],
                                   curve[halves]])
        cr = _cross(v, t)
        s.t, s.patch = _divide(s.v, t, s.patch, mid)
        s.slack = np.concatenate([s.slack, np.zeros(len(cut))])
        if given is not None:
            # both ends of the edge are on the patch, or the curve, that
            # its middle belongs to (or within their slack of it): half
            # its length and that is far enough to look. The middle of
            # an edge inside a patch faces the way its triangles do.
            middle = s.v.copy()
            fresh = np.arange(nv, len(s.v))
            reach = 0.5 * length[cut] + np.maximum(s.slack[pairs[cut, 0]],
                                                   s.slack[pairs[cut, 1]])
            facing = np.stack([np.bincount(inv.ravel(),
                                           weights=np.repeat(cr[:, k], 3),
                                           minlength=len(key))
                               for k in range(3)], axis=1)[cut]
            placed = np.zeros(len(cut), dtype=bool)
            s.v[fresh[sharp]], placed[sharp] = given.onto_curve(
                middle[fresh[sharp]], s.curve[fresh[sharp]], reach[sharp])
            s.v[fresh[~sharp]], placed[~sharp] = given.onto_patch(
                middle[fresh[~sharp]], s.home[fresh[~sharp]], reach[~sharp],
                facing[~sharp])
            s.slack[fresh[~placed]] = reach[~placed]
            _take_back(s, middle, fresh, reach)


def _take_back(s, before, moved, reach):
    """Vertices ``moved`` have been put onto the given surface from
    where they were (``before``). One that leaves a triangle without
    area there goes back to where it was, and is then within ``reach``
    (one a vertex of ``moved``) of the surface and no longer on it.
    (A triangle that merely turns is let be: the middle of a long chord
    is far from the surface, and its triangles turn a long way as it is
    put there. Taking those back as well left vertices off the surface
    in five of 38 files; this way none is.)"""
    slack = np.zeros(len(s.v))
    slack[moved] = reach
    for _ in range(4):
        bad = _shape(s.v, s.t) < 1e-6
        back = np.zeros(len(s.v), dtype=bool)
        back[s.t[bad]] = True
        back &= (s.v != before).any(axis=1)
        if not back.any():
            break
        s.v[back] = before[back]
        s.slack[back] = slack[back]


def _divide(v, t, patch, mid):
    """Triangles with new vertices ``mid`` (nt, 3; -1 for none) on the
    edges opposite their corners, divided: one into two, two into three
    (the four-sided part along its shorter diagonal), three into four."""
    n = (mid >= 0).sum(axis=1)
    out, src = [t[n == 0]], [np.flatnonzero(n == 0)]
    i = np.flatnonzero(n == 1)
    k = np.argmax(mid[i] >= 0, axis=1)
    a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
    m = mid[i, k]
    out += [np.stack([a, b, m], axis=1), np.stack([a, m, c], axis=1)]
    src += [i, i]
    i = np.flatnonzero(n == 2)
    k = np.argmax(mid[i] < 0, axis=1)                 # opposite the whole edge
    a, b, c = t[i, k], t[i, (k + 1) % 3], t[i, (k + 2) % 3]
    p, q = mid[i, (k + 1) % 3], mid[i, (k + 2) % 3]   # on c-a and on a-b
    qc = (np.linalg.norm(v[q] - v[c], axis=1)
          <= np.linalg.norm(v[b] - v[p], axis=1))
    out += [np.stack([a, q, p], axis=1),
            np.stack([q, b, np.where(qc, c, p)], axis=1),
            np.stack([np.where(qc, q, b), c, p], axis=1)]
    src += [i, i, i]
    i = np.flatnonzero(n == 3)
    a, b, c = t[i, 0], t[i, 1], t[i, 2]
    ma, mb, mc = mid[i, 0], mid[i, 1], mid[i, 2]
    out += [np.stack([a, mc, mb], axis=1), np.stack([mc, b, ma], axis=1),
            np.stack([mb, ma, c], axis=1), np.stack([ma, mb, mc], axis=1)]
    src += [i, i, i, i]
    return np.concatenate(out), patch[np.concatenate(src)]


# ---------------------------------------------------------------------------
# 2: short edges drawn together
# ---------------------------------------------------------------------------
def _draw_short(s, h, grow=0.0, given=None):
    """Draw each edge shorter than ``LOW h`` together into one of its
    ends, where that is allowed: the vertex that goes is inside a patch,
    or on a curve with the edge on the same curve; the two ends have no
    neighbour in common but the corners facing the edge; no new edge is
    longer than ``HIGH h``; and no triangle is turned over. Many at a
    time, none of them near another, and again until few are left. An
    edge found not allowed is not tried again here: the next time
    through, after the vertices have moved, it is.

    With ``grow``, a new edge may also be up to ``grow`` times the edge
    it takes the place of, however long: that is for a surface as it is
    given, whose long thin triangles are to lose their short edges
    BEFORE their long ones are cut. The other way round, each makes
    many times the pieces it has room for. Triangles that long can
    leave a curved surface far behind as their corners are moved (strips
    along a cylinder, drawn together at its rims, end as chords through
    it), so with ``given`` a triangle that is changed and reaches more
    than ``h`` from its middle has to stay within ``h / 10`` of the
    given surface, at its middle and at the middles of its two new
    edges."""
    nv = len(s.v)
    refused = np.empty(0, dtype=np.int64)
    most = 0
    for turn in range(3 * _ROUNDS):
        v, t = s.v, s.t
        key, pairs, inv, counts = _edges(t, nv)
        length = np.linalg.norm(v[pairs[:, 0]] - v[pairs[:, 1]], axis=1)
        short = np.flatnonzero(length < LOW * h)
        if len(short) == 0:
            return
        curve = s.on_curve(key, nv)
        # either end may go (x) into the other (y)
        e = np.concatenate([short, short])
        x = np.concatenate([pairs[short, 0], pairs[short, 1]])
        y = np.concatenate([pairs[short, 1], pairs[short, 0]])
        may = (s.kind[x] == 0) | ((s.kind[x] == 1) & (curve[e] >= 0))
        may &= ~_has(refused, x * np.int64(nv) + y)[0]
        e, x, y = e[may], x[may], y[may]
        if len(e) == 0:
            return
        # the neighbours of every vertex
        nb_of = np.concatenate([pairs[:, 0], pairs[:, 1]])
        nb = np.concatenate([pairs[:, 1], pairs[:, 0]])[
            np.argsort(nb_of, kind='stable')]
        deg = np.bincount(nb_of, minlength=nv)
        first = np.cumsum(deg) - deg
        row, item = _runs(first[x], deg[x])
        n = nb[item]                                  # neighbours of x
        target = y[row]
        joined = _has(key, np.minimum(n, target) * np.int64(nv)
                      + np.maximum(n, target))[0] & (n != target)
        ok = np.bincount(row, weights=joined, minlength=len(x)) == counts[e]
        fresh = ~joined & (n != target)               # edges that would be new
        too_long = fresh & (
            np.linalg.norm(v[n] - v[target], axis=1)
            > np.maximum(HIGH * h, grow * np.linalg.norm(v[n] - v[x[row]],
                                                         axis=1)))
        ok &= np.bincount(row, weights=too_long, minlength=len(x)) == 0
        if not ok.any():
            return
        # of those, ones that do not touch: each that holds the least
        # number at every vertex it would touch, then the same among
        # those left that touch none of these, and so on. The numbers
        # are drawn by lot (the same lot every time): with the shortest
        # edge first, a row of edges each longer than the last would go
        # one a round.
        rank = np.random.default_rng(turn).permutation(len(x))
        left, chosen = ok.copy(), np.zeros(len(x), dtype=bool)
        for _ in range(6):
            live = left[row]
            best = _lowest(np.concatenate([n[live], x[left]]),
                           np.concatenate([rank[row[live]], rank[left]]), nv)
            lost = np.bincount(row[live],
                               weights=best[n[live]] != rank[row[live]],
                               minlength=len(x)) > 0
            win = left & ~lost & (best[x] == rank)
            if not win.any():
                break
            chosen |= win
            taken = np.zeros(nv, dtype=bool)
            taken[x[chosen]] = True
            taken[n[chosen[row]]] = True
            left &= ~taken[x] & (np.bincount(row, weights=taken[n],
                                             minlength=len(x)) == 0)
        pick = np.flatnonzero(chosen)
        x, y = x[pick], y[pick]
        # the triangles round x that stay, with x moved to y
        corner = t.ravel()
        by_t = np.argsort(corner, kind='stable')
        tdeg = np.bincount(corner, minlength=nv)
        tfirst = np.cumsum(tdeg) - tdeg
        trow, titem = _runs(tfirst[x], tdeg[x])
        tri = t[by_t[titem] // 3]
        goes = (tri == y[trow][:, None]).any(axis=1)
        moved = np.where(tri == x[trow][:, None], y[trow][:, None], tri)
        before, after = _cross(v, tri), _cross(v, moved)
        was = _shape(v, tri)
        turned = ~goes & ((np.linalg.norm(after, axis=1) <= 0.0)
                          | ((was > 1e-3) & (_unit_dot(before, after) < _TURN))
                          | (_shape(v, moved) < np.minimum(was, 0.02)))
        good = np.bincount(trow, weights=turned, minlength=len(x)) == 0
        if given is not None:
            reach = np.linalg.norm(v[moved] - v[moved].mean(axis=1)[:, None],
                                   axis=2).max(axis=1)
            keep = np.flatnonzero(~goes & good[trow] & (reach > h))
            corners = v[moved[keep]]                          # (m, 3, 3)
            at_y = moved[keep] == y[trow[keep]][:, None]
            apex = corners[at_y]                              # y, of each
            rest = corners[~at_y].reshape(-1, 2, 3)
            probe = np.concatenate([corners.mean(axis=1),
                                    0.5 * (apex + rest[:, 0]),
                                    0.5 * (apex + rest[:, 1])])
            reach = reach[keep] + s.slack[moved[keep]].max(axis=1)
            where = s.patch[by_t[titem] // 3][keep]
            on, hit = given.onto_patch(probe, np.tile(where, 3),
                                       np.tile(reach, 3),
                                       np.tile(after[keep], (3, 1)))
            far = ~hit | (np.linalg.norm(on - probe, axis=1) > 0.1 * h)
            far = far.reshape(3, -1).any(axis=0)
            good &= np.bincount(trow[keep], weights=far,
                                minlength=len(x)) == 0
        refused = np.sort(np.concatenate([refused,
                                          (x * np.int64(nv) + y)[~good]]))
        if not good.any():
            continue
        to = np.arange(nv)
        to[x[good]] = y[good]
        t = to[t]
        whole = ((t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
                 & (t[:, 2] != t[:, 0]))
        s.t, s.patch = t[whole], s.patch[whole]
        fe = np.sort(to[s.fe], axis=1)
        whole = fe[:, 0] != fe[:, 1]
        fe, fcurve = fe[whole], s.fcurve[whole]
        once = np.unique(fe[:, 0] * np.int64(nv) + fe[:, 1],
                         return_index=True)[1]
        s.fe, s.fcurve = fe[once], fcurve[once]


# ---------------------------------------------------------------------------
# 3: edges turned
# ---------------------------------------------------------------------------
def _turn_edges(s, h=None, given=None):
    """Turn each edge between two triangles of a patch to join their
    other two corners, where the angles at those corners add up to more
    than a half turn, the two are not joined already and neither new
    triangle is turned over. Many at a time, no two on one triangle,
    and again until none is left.

    With ``given``, a new edge longer than ``HIGH h`` has to have its
    middle within ``h / 10`` of the given surface: among the long
    triangles of a surface as it is given, an edge turned may end as a
    chord through a curved part."""
    barred = np.empty(0, dtype=np.int64)
    for _ in range(_ROUNDS):
        v, t = s.v, s.t
        nv = len(v)
        key, pairs, inv, counts = _edges(t, nv)
        curve = s.on_curve(key, nv)
        order = np.argsort(inv.ravel(), kind='stable')
        start = np.cumsum(counts) - counts
        e = np.flatnonzero((counts == 2) & (curve < 0))
        i1, i2 = order[start[e]], order[start[e] + 1]
        t1, k1, t2, k2 = i1 // 3, i1 % 3, i2 // 3, i2 % 3
        c, a, b = t[t1, k1], t[t1, (k1 + 1) % 3], t[t1, (k1 + 2) % 3]
        d = t[t2, k2]
        ok = (t[t2, (k2 + 1) % 3] == b) & (t[t2, (k2 + 2) % 3] == a)

        def facing(p):
            u, w = v[a] - v[p], v[b] - v[p]
            return np.arctan2(np.linalg.norm(np.cross(u, w), axis=1),
                              np.einsum('nk,nk->n', u, w))

        total = facing(c) + facing(d)
        ok &= total > np.pi + 1e-6
        ok &= ~_has(key, np.minimum(c, d) * np.int64(nv) + np.maximum(c, d))[0]
        n1 = np.cross(v[d] - v[a], v[c] - v[a])           # (a, d, c)
        n2 = np.cross(v[b] - v[d], v[c] - v[d])           # (d, b, c)
        was = _cross(v, t[t1]) + _cross(v, t[t2])
        ok &= ((np.linalg.norm(n1, axis=1) > 0.0)
               & (np.linalg.norm(n2, axis=1) > 0.0)
               & (_unit_dot(n1, was) > _TURN) & (_unit_dot(n2, was) > _TURN))
        if given is not None:
            span = np.linalg.norm(v[c] - v[d], axis=1)
            far = np.flatnonzero(ok & (span > HIGH * h))
            probe = 0.5 * (v[c[far]] + v[d[far]])
            on, hit = given.onto_patch(
                probe, s.patch[t1[far]],
                0.5 * span[far] + np.maximum(s.slack[c[far]],
                                             s.slack[d[far]]), was[far])
            ok[far] = hit & (np.linalg.norm(on - probe, axis=1) <= 0.1 * h)
            ok[far] &= ~_has(barred, key[e[far]])[0]
            barred = np.sort(np.concatenate([barred, key[e[far[~ok[far]]]]]))
        pick = np.flatnonzero(ok)
        if len(pick) == 0:
            return
        rank = np.empty(len(pick), dtype=np.int64)
        rank[np.argsort(-total[pick], kind='stable')] = np.arange(len(pick))
        best = _lowest(np.concatenate([t1[pick], t2[pick]]),
                       np.concatenate([rank, rank]), len(t))
        pick = pick[(best[t1[pick]] == rank) & (best[t2[pick]] == rank)]
        new = np.minimum(c[pick], d[pick]) * np.int64(nv) \
            + np.maximum(c[pick], d[pick])
        pick = pick[np.unique(new, return_index=True)[1]]
        s.t[t1[pick]] = np.stack([a[pick], d[pick], c[pick]], axis=1)
        s.t[t2[pick]] = np.stack([d[pick], b[pick], c[pick]], axis=1)


# ---------------------------------------------------------------------------
# 4: vertices moved toward the middle of their neighbours
# ---------------------------------------------------------------------------
def _relax(s, given, step=0.5):
    """Move each vertex inside a patch toward the mean of its
    neighbours, in the plane of the surface there, and each vertex on a
    curve toward the middle of its two neighbours on the curve; put them
    back onto the patch or the curve; and take back any move that turns
    a triangle over or flattens it."""
    v, t = s.v, s.t
    nv = len(v)
    key, pairs, inv, counts = _edges(t, nv)
    curve = s.on_curve(key, nv)
    a, b = pairs[:, 0], pairs[:, 1]

    def mean_of(a, b):
        deg = np.bincount(a, minlength=nv) + np.bincount(b, minlength=nv)
        tot = np.stack([np.bincount(a, weights=v[b, k], minlength=nv)
                        + np.bincount(b, weights=v[a, k], minlength=nv)
                        for k in range(3)], axis=1)
        return deg, tot / np.maximum(deg, 1)[:, None]

    deg, mean = mean_of(a, b)
    inside = (s.kind == 0) & (deg > 0)
    cr = _cross(v, t)
    normal = np.stack([np.bincount(t.ravel(), weights=np.repeat(cr[:, k], 3),
                                   minlength=nv) for k in range(3)], axis=1)
    size = np.linalg.norm(normal, axis=1)
    inside &= size > 0.0
    normal /= np.where(size > 0.0, size, 1.0)[:, None]
    new = v.copy()
    move = mean[inside] - v[inside]
    move -= np.einsum('nk,nk->n', move, normal[inside])[:, None] \
        * normal[inside]
    move *= step
    placed = np.zeros(nv, dtype=bool)
    new[inside], placed[inside] = given.onto_patch(
        v[inside] + move, s.home[inside],
        np.linalg.norm(move, axis=1) + s.slack[inside], normal[inside])
    sharp = curve >= 0
    fdeg, fmean = mean_of(a[sharp], b[sharp])
    along = (s.kind == 1) & (fdeg == 2)
    move = step * (fmean[along] - v[along])
    new[along], placed[along] = given.onto_curve(
        v[along] + move, s.curve[along],
        np.linalg.norm(move, axis=1) + s.slack[along])
    new[~placed] = v[~placed]
    moved = placed.copy()
    before, was = cr, _shape(v, t)
    for _ in range(6):
        after, now = _cross(new, t), _shape(new, t)
        bad = ((np.linalg.norm(after, axis=1) <= 0.0)
               | ((was > 1e-3) & (_unit_dot(before, after) < _TURN))
               | ((now < 0.3) & (now < 0.7 * was)))
        back = np.zeros(nv, dtype=bool)
        back[t[bad]] = True
        back &= moved
        if not back.any():
            break
        new[back] = v[back]
        moved &= ~back
    s.v = new
    s.slack[moved] = 0.0


def _finish(s, h, given):
    """Leave no edge longer than ``HIGH h``, and no vertex off the given
    surface that can be put on it. Turning an edge can make a longer one
    of it (a flat triangle beside a tall one), and so can moving a
    vertex, so the long edges are cut last. Returns how many vertices
    are left off the surface and how far the farthest of them is."""
    _cut_long(s, HIGH * h, given)
    _turn_edges(s, h, given)
    for _ in range(3):
        if not _settle(s, given):
            break
        _cut_long(s, HIGH * h, given)
    _cut_long(s, HIGH * h, given)
    used = np.zeros(len(s.v), dtype=bool)
    used[s.t] = True
    off = np.flatnonzero(used & (s.slack > 0.0) & (s.kind < 2))
    if len(off) == 0:
        return 0, 0.0
    inside, along = off[s.kind[off] == 0], off[s.kind[off] == 1]
    gap = np.concatenate([
        np.linalg.norm(given.onto_patch(s.v[inside], s.home[inside],
                                        s.slack[inside])[0] - s.v[inside],
                       axis=1),
        np.linalg.norm(given.onto_curve(s.v[along], s.curve[along],
                                        s.slack[along])[0] - s.v[along],
                       axis=1)])
    return len(off), float(gap.max())


def _settle(s, given):
    """Once more for the vertices that are not on the given surface: put
    them there where no triangle is spoiled by it. Returns how many
    were."""
    v, t = s.v, s.t
    nv = len(v)
    used = np.zeros(nv, dtype=bool)
    used[t] = True
    off = np.flatnonzero(used & (s.slack > 0.0) & (s.kind < 2))
    if len(off) == 0:
        return 0
    cr = _cross(v, t)
    normal = np.stack([np.bincount(t.ravel(), weights=np.repeat(cr[:, k], 3),
                                   minlength=nv) for k in range(3)], axis=1)
    inside, along = off[s.kind[off] == 0], off[s.kind[off] == 1]
    before, reach = v.copy(), s.slack[off].copy()
    placed = np.zeros(nv, dtype=bool)
    s.v[inside], placed[inside] = given.onto_patch(
        v[inside], s.home[inside], s.slack[inside], normal[inside])
    s.v[along], placed[along] = given.onto_curve(v[along], s.curve[along],
                                                 s.slack[along])
    s.slack[off[placed[off]]] = 0.0
    _take_back(s, before, off, reach)
    return int((s.slack[off] == 0.0).sum())


# ---------------------------------------------------------------------------
def remesh(mesh, h, angle=40.0, sweeps=6):
    """A mesh with edges near ``h`` on the surface of ``mesh``.

    ``mesh`` is taken as geometry: its triangles may be of any size and
    shape (but not without area: :func:`surfmesh.read_stl` sees to that
    for a file). The result has its vertices on that surface, triangles
    near equilateral wherever the surface gives room for them, and
    edges mostly between ``4/5 h`` and ``4/3 h``; none is longer than
    ``4/3 h``. Edges of ``mesh`` sharper than ``angle`` degrees, its
    free edges and its junctions are kept as chains of mesh edges, and
    its corners as vertices (module docstring). The default of 40
    degrees is above the turn a CAD program leaves between the facets
    it lays on a round face (OpenCascade's default is 0.5 rad, 29
    degrees), and below a chamfer's 45.

    Where the surface folds or narrows more sharply than triangles of
    size ``h`` can follow, a vertex may be left a little off it rather
    than leave a triangle without area; a warning then says how many
    and how far.

    The surface is oriented first (:meth:`TriMesh.orient`), and the
    result has that orientation. ``sweeps`` is how many times the four
    steps are gone through; the mesh changes little after five.
    """
    h = float(h)
    if not h > 0.0:
        raise ValueError('h must be positive')
    surface = _analyse(TriMesh(mesh.v.copy(), mesh.t.copy()).orient(),
                       np.cos(np.radians(angle)))
    given = _Given(surface, h)
    _draw_short(surface, h, grow=1.25, given=given)
    _turn_edges(surface, h, given)
    for _ in range(int(sweeps)):
        _cut_long(surface, HIGH * h, given)
        _draw_short(surface, h)
        _turn_edges(surface, h, given)
        _relax(surface, given)
    left, gap = _finish(surface, h, given)
    if left:
        warnings.warn(
            '%d of the new mesh\'s vertices could not be put on the given '
            'surface without leaving a triangle with no area, and are up '
            'to %.3g (%.2g h) off it: the surface folds or narrows there '
            'more sharply than triangles of this size can follow'
            % (left, gap, gap / h))
    used = np.unique(surface.t)
    renum = -np.ones(len(surface.v), dtype=np.int64)
    renum[used] = np.arange(len(used))
    return TriMesh(surface.v[used], renum[surface.t])
