# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Triangle surface meshes and the RWG basis on them.

Conventions
-----------
* SI units; a mesh is ``v`` (``(nv, 3)`` float64 vertices) and ``t``
  (``(nt, 3)`` vertex indices). The unit normal of a triangle is
  right-handed about its vertex order. On a closed surface the normals
  point OUT (the generators guarantee it; :meth:`TriMesh.orient` enforces
  it on an imported mesh). The MFIE depends on this; the EFIE does not.
* Local edge ``i`` of a triangle is the edge OPPOSITE local vertex ``i``,
  running from vertex ``i+1`` to vertex ``i+2``.
* An RWG function lives on an edge shared by two triangles, T+ and T-.
  With ``l`` the edge length, ``A`` the area and ``p`` the vertex
  opposite the edge,

      f(r) = + l / (2 A+) (r - p+)    in T+
             - l / (2 A-) (r - p-)    in T-

  so current flows from T+ to T-, its component normal to the edge is 1
  on the edge, and its surface divergence is ``+l/A+`` and ``-l/A-``. The
  coefficient of an RWG function is therefore the current DENSITY (A/m)
  crossing its edge, and the total current through the edge is that
  times ``l``. T+ is the triangle that traverses the edge from the lower
  vertex index to the higher, which on a consistently oriented mesh picks
  exactly one of the two.

Boundary edges (one triangle) carry no function: the current has no
normal component at a free edge.

Junctions
---------
An edge shared by ``n >= 3`` triangles is a junction: a fin standing on
a skin, plates that cross, a wall inside a box. What flows into the edge
from its ``n`` triangles sums to zero (no charge gathers on a line), so
the edge has ``n - 1`` unknowns, and it carries ``n - 1`` ordinary RWG
functions, each on two of its triangles: with the triangles in a row,
one function for each neighbouring two (T+ the earlier). Any choice of
pairs that links all ``n`` spans the same currents; the row is ordered
by piece (below) and then by triangle number, so that two triangles of
one piece get a function of their own and a piece's equation can be
given to it. A triangle then has up to two functions on a junction edge
(``RWG.tri_fun``).

Closed and open
---------------
With junctions, "every edge has two triangles" no longer says what is
closed. A triangle is CLOSED here when exactly one of its two sides
faces an enclosed space, a cavity: the skin of a body with a fin on it
is closed, the fin is not (both its sides face the outside), and neither
is a wall inside a box (both its sides face a cavity). The sides are
followed round every edge from each triangle to the next one round the
edge, which sorts them into the surfaces that bound each region of
space; a surface that encloses its region has negative volume seen from
it. On a mesh without junctions this comes to the plain rule: a piece is
closed when each of its edges has exactly two triangles. The normal of
a closed triangle is to point AWAY from the cavity
(:meth:`TriMesh.orient`).

The PIECES of a mesh (:meth:`TriMesh.components`) are its closed
triangles joined through shared edges, and its open triangles joined
through shared edges: a body with two fins is three pieces.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class TriMesh(object):
    """A triangle mesh with the per-triangle geometry the solver needs."""

    def __init__(self, v, t):
        self.v = np.ascontiguousarray(v, dtype=np.float64)
        self.t = np.ascontiguousarray(t, dtype=np.int64)
        if self.v.ndim != 2 or self.v.shape[1] != 3:
            raise ValueError('vertices must be (nv, 3)')
        if self.t.ndim != 2 or self.t.shape[1] != 3:
            raise ValueError('triangles must be (nt, 3)')
        if self.t.min() < 0 or self.t.max() >= len(self.v):
            raise ValueError('triangle refers to a missing vertex')
        self._geometry()

    def _geometry(self):
        tv = self.v[self.t]                               # (nt, 3, 3)
        nvec = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        twice = np.linalg.norm(nvec, axis=1)
        if np.any(twice <= 0.0):
            raise ValueError('degenerate (zero-area) triangle')
        self.tv = tv
        self.area = 0.5 * twice
        self.normal = nvec / twice[:, None]
        self.centroid = tv.mean(axis=1)
        # radius of the smallest centroid-centred ball holding the triangle
        self.radius = np.linalg.norm(tv - self.centroid[:, None, :],
                                     axis=2).max(axis=1)
        self._topology = None                 # see _analysis

    @property
    def nt(self):
        return len(self.t)

    @property
    def nv(self):
        return len(self.v)

    # ---- edges ----------------------------------------------------------
    def _edges(self):
        """All 3*nt directed edges, their undirected ids and multiplicity.

        Returns ``(uniq, inv, counts, forward)``: ``uniq`` the sorted
        vertex pairs, ``inv`` (nt, 3) the id of each local edge,
        ``counts`` triangles per edge, ``forward`` (nt, 3) whether the
        triangle runs the edge from the lower index to the higher.
        """
        a = self.t[:, [1, 2, 0]]
        b = self.t[:, [2, 0, 1]]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * np.int64(self.nv) + hi
        uniq, inv, counts = np.unique(key.ravel(), return_inverse=True,
                                      return_counts=True)
        pairs = np.stack([uniq // self.nv, uniq % self.nv], axis=1)
        return pairs, inv.reshape(-1, 3), counts, (a < b)

    def edge_lengths(self):
        """Lengths of the unique edges."""
        pairs = self._edges()[0]
        return np.linalg.norm(self.v[pairs[:, 0]] - self.v[pairs[:, 1]],
                              axis=1)

    def quality(self):
        """``(nt,)``: the shape of each triangle, twice the radius of
        its inscribed circle over that of its circumscribed one: 1 for
        an equilateral triangle, toward 0 for a sliver."""
        tv = self.tv
        a, b, c = (np.linalg.norm(tv[:, i - 1] - tv[:, i - 2], axis=1)
                   for i in range(3))
        return (4.0 * self.area) ** 2 / (a * b * c * (a + b + c))

    def is_closed(self):
        """True if every edge belongs to exactly two triangles. (A body
        with a fin on it is not, by this; :meth:`components` says which
        of its triangles are closed.)"""
        return bool(np.all(self._edges()[2] == 2))

    def _analysis(self):
        """What is closed and what the pieces are (module docstring);
        kept until the triangles change.

        Returns ``(label, piece_closed, closed, inward)``: the piece of
        each triangle and whether each piece is closed; per triangle,
        whether it is closed, and whether it is closed with its normal
        pointing INTO the cavity.
        """
        if self._topology is not None:
            return self._topology
        pairs, inv, counts, fwd = self._edges()
        nt = self.nt
        eid = inv.ravel()                         # one entry a local edge
        tri = np.repeat(np.arange(nt), 3)
        run = fwd.ravel()
        # The triangles round each edge, in the order of their angle
        # about it. With one or two the order says nothing, so only the
        # junction edges are measured.
        ang = np.zeros(3 * nt)
        at = np.flatnonzero(counts[eid] > 2)
        if len(at):
            lo = self.v[pairs[eid[at], 0]]
            d = self.v[pairs[eid[at], 1]] - lo
            d /= np.linalg.norm(d, axis=1)[:, None]
            # two directions square to the edge, made from the edge
            # alone and so the same for each of its triangles
            e1 = np.zeros_like(d)
            e1[np.arange(len(at)), np.argmin(np.abs(d), axis=1)] = 1.0
            e1 -= np.einsum('nk,nk->n', e1, d)[:, None] * d
            e1 /= np.linalg.norm(e1, axis=1)[:, None]
            e2 = np.cross(d, e1)
            u = self.v[self.t.ravel()[at]] - lo   # to the opposite vertex
            ang[at] = np.arctan2(np.einsum('nk,nk->n', u, e2),
                                 np.einsum('nk,nk->n', u, e1))
        order = np.lexsort((ang, eid))
        e_s = eid[order]
        start = np.searchsorted(e_s, e_s)
        nxt = np.arange(3 * nt) + 1               # the next one round
        last = nxt == start + counts[e_s]
        nxt[last] = start[last]
        if len(at):
            gap = ang[order[nxt]] - ang[order]
            gap[last] += 2.0 * np.pi
            if np.any((counts[e_s] > 2) & (gap < 1e-7)):
                raise ValueError(
                    'two triangles on a junction edge lie on top of each '
                    'other: surfaces that meet along an edge must leave it '
                    'in different directions')
        # A triangle that runs its edge from the lower vertex to the
        # higher has its normal side toward increasing angle (n = d x u),
        # one that runs it backwards its other side. Side 2 t is the
        # normal side of triangle t and 2 t + 1 the other. Round an
        # edge, the side of a triangle toward increasing angle and the
        # side of the next toward decreasing angle face each other
        # across one wedge of space; at a free edge they are the two
        # sides of one triangle.
        up = 2 * tri + np.where(run, 0, 1)
        down = 2 * tri + np.where(run, 1, 0)
        graph = coo_matrix((np.ones(3 * nt), (up[order], down[order[nxt]])),
                           shape=(2 * nt, 2 * nt))
        nside, side = connected_components(graph, directed=False)
        # The volume each such surface encloses, seen from the region it
        # faces: negative for a cavity. A triangle with both sides on
        # one surface adds nothing and is left out, so an open sheet's
        # is zero exactly.
        tv = self.tv - self.v.mean(axis=0)
        six = np.einsum('nk,nk->n', tv[:, 0],
                        np.cross(tv[:, 1], tv[:, 2])) / 6.0
        plus, minus = side[0::2], side[1::2]
        two = plus != minus
        vol = (np.bincount(plus[two], weights=six[two], minlength=nside)
               - np.bincount(minus[two], weights=six[two], minlength=nside))
        cavity = vol < 0.0
        closed = cavity[plus] != cavity[minus]
        inward = closed & cavity[plus]
        # pieces: through shared edges, closed with closed and open with
        # open
        cls = closed[tri]
        order = np.lexsort((cls, eid))
        e_s, c_s, t_s = eid[order], cls[order], tri[order]
        link = np.flatnonzero((e_s[1:] == e_s[:-1]) & (c_s[1:] == c_s[:-1]))
        graph = coo_matrix((np.ones(len(link)), (t_s[link], t_s[link + 1])),
                           shape=(nt, nt))
        npiece, raw = connected_components(graph, directed=False)
        first = np.full(npiece, nt, dtype=np.int64)
        np.minimum.at(first, raw, np.arange(nt))
        rank = np.empty(npiece, dtype=np.int64)
        rank[np.argsort(first)] = np.arange(npiece)
        label = rank[raw]
        piece_closed = np.zeros(npiece, dtype=bool)
        piece_closed[label] = closed
        self._topology = (label, piece_closed, closed, inward)
        return self._topology

    def components(self):
        """The pieces of the surface, and which of them are closed.

        Returns ``(label, closed)``: ``label`` (nt,) the piece each
        triangle belongs to, pieces numbered by their first triangle;
        ``closed`` (pieces,) True for a piece of closed triangles, each
        with an enclosed space on exactly one side (module docstring).
        Triangles are joined through shared EDGES, closed ones to closed
        and open to open: two bodies that touch only at a vertex are
        separate pieces, and so are a body and a fin that stands on it.
        On a mesh without junctions a piece is closed when each of its
        edges has exactly two triangles.

        A closed piece bounds a volume and can carry the MFIE; an open one
        cannot (:class:`formulation.Formulation` enforces it). The test is
        topological: a seam whose two sides were never welded into shared
        vertices leaves boundary edges and makes the piece open, however
        closed it looks.
        """
        return self._analysis()[:2]

    def inward(self):
        """``(nt,)``: True for a closed triangle whose normal points into
        the cavity behind it, which the MFIE cannot use
        (:meth:`orient` turns it)."""
        return self._analysis()[3]

    def piece_volumes(self):
        """Signed volume of every piece (meaningful for the closed ones;
        positive for outward normals)."""
        label = self.components()[0]
        vol = np.einsum('nk,nk->n', self.tv[:, 0],
                        np.cross(self.tv[:, 1], self.tv[:, 2])) / 6.0
        return np.bincount(label, weights=vol)

    def is_oriented(self):
        """True if every interior edge is run in opposite senses."""
        pairs, inv, counts, fwd = self._edges()
        nfwd = np.bincount(inv.ravel(), weights=fwd.ravel(),
                           minlength=len(pairs))
        two = counts == 2
        return bool(np.all(nfwd[two] == 1))

    def volume(self):
        """Signed enclosed volume (positive for outward normals)."""
        return float(np.einsum('nk,nk->', self.tv[:, 0],
                               np.cross(self.tv[:, 1], self.tv[:, 2])) / 6.0)

    def orient(self):
        """Make the orientation consistent, and outward on every closed
        piece.

        Flood-fills across the edges two triangles share, flipping a
        neighbour that runs the shared edge in the same sense, and turns
        every closed triangle whose normal points into the cavity behind
        it. Across a junction edge nothing is asked of an open sheet: the
        parts it is cut into there are each made consistent in
        themselves. Returns ``self``.
        """
        pairs, inv, counts, fwd = self._edges()
        closed, inward = self._analysis()[2:]
        nt = self.nt
        # neighbours through each local edge that two triangles share
        order = np.argsort(inv.ravel(), kind='stable')
        eid = inv.ravel()[order]
        nbr = -np.ones((nt, 3), dtype=np.int64)
        same = np.zeros((nt, 3), dtype=bool)
        tri_of, loc_of = order // 3, order % 3
        pair = np.flatnonzero((eid[1:] == eid[:-1]) & (counts[eid[1:]] == 2))
        a, b = pair, pair + 1
        nbr[tri_of[a], loc_of[a]] = tri_of[b]
        nbr[tri_of[b], loc_of[b]] = tri_of[a]
        s = fwd[tri_of[a], loc_of[a]] == fwd[tri_of[b], loc_of[b]]
        same[tri_of[a], loc_of[a]] = s
        same[tri_of[b], loc_of[b]] = s
        flip = np.zeros(nt, dtype=bool)
        seen = np.zeros(nt, dtype=bool)
        for seed in range(nt):
            if seen[seed]:
                continue
            seen[seed] = True
            stack = [seed]
            while stack:
                p = stack.pop()
                for i in range(3):
                    q = nbr[p, i]
                    if q < 0 or seen[q]:
                        continue
                    # q must be flipped if, after p's own flip, the two
                    # still run the edge in the same sense
                    flip[q] = flip[p] ^ same[p, i]
                    seen[q] = True
                    stack.append(q)
        flip[closed] = inward[closed]
        self.t[flip] = self.t[flip][:, [0, 2, 1]]
        self._geometry()
        return self


class RWG(object):
    """The RWG basis on a mesh; see the module docstring for conventions.

    Attributes
    ----------
    n : number of basis functions.
    edge : (n, 2) vertex indices of each function's edge.
    length : (n,) edge lengths.
    tri_p, tri_m : (n,) the T+ and T- triangles.
    loc_p, loc_m : (n,) the edge's local index in each (the free vertex).
    junction : (n,) True for a function on a junction edge. Such an edge
        with ``c`` triangles has ``c - 1`` functions, numbered together.
    slots : the most functions a triangle has on one local edge: 1, or 2
        on a mesh with a junction.
    tri_fun : (nt, 3, slots) the functions on each local edge of each
        triangle, -1 where there is none (a boundary edge; the second
        slot away from a junction, and for the first and the last
        triangle of a junction edge's row).
    tri_sign : (nt, 3, slots) +1 where the triangle is that function's
        T+, -1 where it is T-, 0 where there is no function.
    n_boundary, n_junction : how many edges have one triangle, and three
        or more.
    piece : (n,) the piece of the mesh each function lies on
        (:meth:`TriMesh.components`); ``tri_piece`` (nt,) for triangles.
        A function that joins two pieces at a junction is counted on the
        open one where one is closed and one open, else on T+'s.
    on_closed : (n,) True for a function with both its triangles closed,
        where the MFIE is valid; ``tri_closed`` (nt,) for triangles.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        pairs, inv, counts, fwd = mesh._edges()
        nfwd = np.bincount(inv.ravel(), weights=fwd.ravel(),
                           minlength=len(pairs))
        two = counts == 2
        if np.any(nfwd[two] != 1):
            raise ValueError(
                'inconsistently oriented mesh: %d interior edge(s) are run '
                'in the same sense by both triangles; call mesh.orient()'
                % int(np.sum(nfwd[two] != 1)))
        label, closed = mesh.components()
        nt = mesh.nt
        eid = inv.ravel()                         # one entry a local edge
        tri = np.repeat(np.arange(nt), 3)
        loc = np.tile(np.arange(3), nt)
        # The triangles of each edge in a row: T+ then T- where there are
        # two; by piece and then by number at a junction. Each
        # neighbouring two in the row are a function, T+ the earlier.
        key = np.where(counts[eid] > 2, label[tri],
                       np.where(fwd.ravel(), 0, 1))
        order = np.lexsort((tri, key, eid))
        e_s = eid[order]
        place = np.arange(3 * nt) - np.searchsorted(e_s, e_s)
        first = np.concatenate([[0], np.cumsum(counts - 1)])
        self.n = n = int(first[-1])
        self.n_boundary = int(np.sum(counts == 1))
        self.n_junction = int(np.sum(counts > 2))
        of_edge = np.repeat(np.arange(len(pairs)), counts - 1)
        self.edge = pairs[of_edge]
        self.length = np.linalg.norm(mesh.v[self.edge[:, 0]]
                                     - mesh.v[self.edge[:, 1]], axis=1)
        self.junction = counts[of_edge] > 2
        up = place < counts[e_s] - 1              # T+ of a function
        dn = place >= 1                           # T- of the one before
        fp = np.where(up, first[e_s] + place, -1)
        fm = np.where(dn, first[e_s] + place - 1, -1)
        self.tri_p = np.empty(n, dtype=np.int64)
        self.tri_m = np.empty(n, dtype=np.int64)
        self.loc_p = np.empty(n, dtype=np.int64)
        self.loc_m = np.empty(n, dtype=np.int64)
        self.tri_p[fp[up]], self.loc_p[fp[up]] = tri[order][up], loc[order][up]
        self.tri_m[fm[dn]], self.loc_m[fm[dn]] = tri[order][dn], loc[order][dn]
        # by triangle: its T+ function in the first slot if it has one,
        # and the T- function in the first slot that is free
        self.slots = 2 if self.n_junction else 1
        fun = -np.ones((3 * nt, self.slots), dtype=np.int64)
        sign = np.zeros((3 * nt, self.slots), dtype=np.int64)
        fun[order[up], 0], sign[order[up], 0] = fp[up], 1
        sel = dn & ~up
        fun[order[sel], 0], sign[order[sel], 0] = fm[sel], -1
        sel = dn & up
        if sel.any():
            fun[order[sel], 1], sign[order[sel], 1] = fm[sel], -1
        self.tri_fun = fun.reshape(nt, 3, self.slots)
        self.tri_sign = sign.reshape(nt, 3, self.slots)
        # per local edge: its length (boundary edges too, unused there)
        a = mesh.t[:, [1, 2, 0]]
        b = mesh.t[:, [2, 0, 1]]
        self.tri_len = np.linalg.norm(mesh.v[a] - mesh.v[b], axis=2)
        # the two triangles of a function are on one piece, except
        # across a junction
        self.tri_piece = label
        self.tri_closed = closed[label]
        cp, cm = self.tri_closed[self.tri_p], self.tri_closed[self.tri_m]
        self.piece = np.where(cp & ~cm, label[self.tri_m], label[self.tri_p])
        self.on_closed = cp & cm

    def current_at(self, coef, bary):
        """Surface current density at barycentric points of every triangle.

        ``coef`` is ``(n,)`` or ``(n, m)``; returns ``(nt, nq, 3)`` or
        ``(nt, nq, 3, m)`` for ``bary`` of shape ``(nq, 3)``.
        """
        mesh = self.mesh
        coef = np.asarray(coef)
        single = coef.ndim == 1
        c = coef.reshape(self.n, -1)
        pts = np.einsum('ab,nbk->nak', bary, mesh.tv)         # (nt, nq, 3)
        out = np.zeros(pts.shape + (c.shape[1],), dtype=c.dtype)
        for i in range(3):
            d = pts - mesh.tv[:, i][:, None, :]               # (nt, nq, 3)
            for s in range(self.slots):
                e = self.tri_fun[:, i, s]
                amp = np.where(e >= 0, self.tri_sign[:, i, s]
                               * self.tri_len[:, i] / (2.0 * mesh.area),
                               0.0)                           # (nt,)
                ci = c[np.maximum(e, 0)] * amp[:, None]       # (nt, m)
                out += d[..., None] * ci[:, None, None, :]
        return out[..., 0] if single else out


# ---------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------
def icosphere(radius=1.0, nu=4, match='area'):
    """Geodesic sphere: an icosahedron with each face cut into ``nu**2``.

    ``20*nu**2`` triangles, ``30*nu**2`` RWG functions. The vertices of a
    faceted sphere lie on the sphere and its faces inside, so it is
    smaller than the sphere it stands for. ``match`` says what the mesh
    is scaled to reproduce: ``'area'`` (default) the sphere's surface
    area, ``'volume'`` its volume, ``'vertex'`` nothing (vertices at
    ``radius``).
    """
    from scipy.spatial import ConvexHull
    g = 0.5 * (1.0 + np.sqrt(5.0))
    base = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            base += [(0.0, s1, s2 * g), (s1, s2 * g, 0.0), (s2 * g, 0.0, s1)]
    base = np.array(base)
    base /= np.linalg.norm(base, axis=1)[:, None]
    faces = ConvexHull(base).simplices
    verts = [tuple(p) for p in base]
    index = {}

    def vid(key, point):
        if key not in index:
            index[key] = len(verts)
            verts.append(tuple(point / np.linalg.norm(point)))
        return index[key]

    tris = []
    for fno, (a, b, c) in enumerate(faces):
        pa, pb, pc = base[a], base[b], base[c]
        grid = {}
        for i in range(nu + 1):
            for j in range(nu + 1 - i):
                k = nu - i - j
                if i == nu:
                    grid[i, j] = a
                elif j == nu:
                    grid[i, j] = b
                elif k == nu:
                    grid[i, j] = c
                else:
                    point = (i * pa + j * pb + k * pc) / nu
                    if k == 0:                       # on edge a-b
                        lo, hi, f = (a, b, j) if a < b else (b, a, i)
                        key = ('e', lo, hi, f)
                    elif j == 0:                     # on edge a-c
                        lo, hi, f = (a, c, k) if a < c else (c, a, i)
                        key = ('e', lo, hi, f)
                    elif i == 0:                     # on edge b-c
                        lo, hi, f = (b, c, k) if b < c else (c, b, j)
                        key = ('e', lo, hi, f)
                    else:
                        key = ('f', fno, i, j)
                    grid[i, j] = vid(key, point)
        for i in range(nu):
            for j in range(nu - i):
                tris.append((grid[i, j], grid[i + 1, j], grid[i, j + 1]))
                if i + j < nu - 1:
                    tris.append((grid[i + 1, j], grid[i + 1, j + 1],
                                 grid[i, j + 1]))
    v = np.array(verts)
    t = np.array(tris, dtype=np.int64)
    # outward: a sphere's normals point away from the origin
    tv = v[t]
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    flip = np.einsum('nk,nk->n', n, tv.mean(axis=1)) < 0
    t[flip] = t[flip][:, [0, 2, 1]]
    mesh = TriMesh(v, t)
    if match == 'area':
        scale = np.sqrt(4.0 * np.pi / mesh.area.sum())
    elif match == 'volume':
        scale = (4.0 * np.pi / 3.0 / mesh.volume()) ** (1.0 / 3.0)
    elif match == 'vertex':
        scale = 1.0
    else:
        raise ValueError("match must be 'area', 'volume' or 'vertex'")
    return TriMesh(v * (scale * radius), t)


def plate(lx, ly, nx, ny, center=(0.0, 0.0, 0.0)):
    """A flat rectangle in the xy plane, normal +z, ``2*nx*ny`` triangles.

    The diagonals alternate from cell to cell so the mesh has no
    preferred diagonal direction.
    """
    x = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    y = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    v += np.asarray(center, dtype=np.float64)

    def idx(i, j):
        return i * (ny + 1) + j

    tris = []
    for i in range(nx):
        for j in range(ny):
            a, b = idx(i, j), idx(i + 1, j)
            c, d = idx(i + 1, j + 1), idx(i, j + 1)
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    return TriMesh(v, np.array(tris, dtype=np.int64))


def box(lx, ly, lz, nx, ny=None, nz=None):
    """A closed rectangular box centred on the origin, outward normals.

    ``nx``, ``ny``, ``nz`` cells along each side (``ny`` and ``nz`` default
    to ``nx``); ``4*(nx*ny + ny*nz + nz*nx)`` triangles.
    """
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    n = (nx, ny, nz)
    size = np.array([lx, ly, lz], dtype=np.float64)
    index, verts, tris = {}, [], []

    def vid(ijk):
        if ijk not in index:
            index[ijk] = len(verts)
            verts.append([(ijk[d] / n[d] - 0.5) * size[d] for d in range(3)])
        return index[ijk]

    for axis in range(3):
        u, w = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, n[axis]):
            for i in range(n[u]):
                for j in range(n[w]):
                    def corner(di, dj):
                        ijk = [0, 0, 0]
                        ijk[axis], ijk[u], ijk[w] = side, i + di, j + dj
                        return vid(tuple(ijk))
                    a, b = corner(0, 0), corner(1, 0)
                    c, d = corner(1, 1), corner(0, 1)
                    if (i + j) % 2 == 0:
                        tris += [(a, b, c), (a, c, d)]
                    else:
                        tris += [(a, b, d), (b, c, d)]
    mesh = TriMesh(np.array(verts), np.array(tris, dtype=np.int64))
    return mesh.orient()


def _stitch(outer, inner):
    """Triangles filling the band between two concentric rings of vertex
    indices, each ordered by angle from the same zero."""
    no, ni = len(outer), len(inner)
    if ni == 1:
        return [(outer[i], outer[(i + 1) % no], inner[0]) for i in range(no)]
    tris = []
    i = j = 0
    while i < no or j < ni:
        ao = (i + 1) / no if i < no else 2.0
        ai = (j + 1) / ni if j < ni else 2.0
        if ao <= ai:
            tris.append((outer[i % no], outer[(i + 1) % no], inner[j % ni]))
            i += 1
        else:
            tris.append((inner[j % ni], outer[i % no], inner[(j + 1) % ni]))
            j += 1
    return tris


def cylinder(radius, length, n_around, n_along, caps=True, match='area'):
    """A circular cylinder along z, centred on the origin.

    ``n_around`` facets round the circumference and ``n_along`` cells
    along the axis, ``2*n_around*n_along`` triangles on the side. With
    ``caps`` the ends are closed by discs meshed in rings at about the
    rim's edge length, and the normals point outward; without, it is an
    open tube. A faceted cylinder is smaller than the cylinder it stands
    for: ``match`` scales the polygon to reproduce the side's ``'area'``
    (default), the enclosed ``'volume'``, or nothing (``'vertex'``:
    vertices at ``radius``).
    """
    n, na = int(n_around), int(n_along)
    if n < 3 or na < 1:
        raise ValueError('need n_around >= 3 and n_along >= 1')
    if match == 'area':
        rp = radius * (np.pi / n) / np.sin(np.pi / n)
    elif match == 'volume':
        rp = radius * np.sqrt(2.0 * np.pi / (n * np.sin(2.0 * np.pi / n)))
    elif match == 'vertex':
        rp = float(radius)
    else:
        raise ValueError('unknown match %r' % (match,))
    ang = 2.0 * np.pi * np.arange(n) / n
    z = np.linspace(-0.5 * length, 0.5 * length, na + 1)
    verts = [(rp * np.cos(a), rp * np.sin(a), zj) for zj in z for a in ang]
    tris = []
    for j in range(na):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            c, d = (j + 1) * n + (i + 1) % n, (j + 1) * n + i
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    if caps:
        steps = max(1, int(round(n / (2.0 * np.pi))))   # radius / rim edge
        for j in (0, na):
            ring = [j * n + i for i in range(n)]
            for s in range(steps - 1, 0, -1):
                count = max(3, int(round(n * s / steps)))
                inner = []
                for i in range(count):
                    a = 2.0 * np.pi * i / count
                    inner.append(len(verts))
                    verts.append((rp * s / steps * np.cos(a),
                                  rp * s / steps * np.sin(a), z[j]))
                tris += _stitch(ring, inner)
                ring = inner
            tris += _stitch(ring, [len(verts)])
            verts.append((0.0, 0.0, z[j]))
    mesh = TriMesh(np.array(verts, dtype=np.float64),
                   np.array(tris, dtype=np.int64))
    return mesh.orient()


def cylinder_arc(radius, height, n_arc, n_along, arc=np.pi, match='area'):
    """An open sheet bent to a circular arc: the part of a cylinder about
    z, centred on the origin, whose azimuth is within ``arc/2`` of the +x
    axis. ``arc = pi`` (default) is a half cylinder, a tube cut from end
    to end, with no caps.

    ``n_arc`` facets across the arc and ``n_along`` cells along the axis,
    ``2*n_arc*n_along`` triangles and ``3*n_arc*n_along - n_arc - n_along``
    RWG functions. The normals point away from the axis, so +x is the
    convex side and the hollow opens toward -x. ``match='area'`` (default)
    scales the polygon to the arc's area ``radius*arc*height``;
    ``'vertex'`` leaves the vertices at ``radius``.
    """
    n, na = int(n_arc), int(n_along)
    if n < 1 or na < 1:
        raise ValueError('need n_arc >= 1 and n_along >= 1')
    if not 0.0 < arc < 2.0 * np.pi:
        raise ValueError('arc must lie in (0, 2 pi); a full turn is '
                         'cylinder(..., caps=False)')
    half = 0.5 * arc / n                      # half the angle of a facet
    if match == 'area':
        rp = radius * half / np.sin(half)
    elif match == 'vertex':
        rp = float(radius)
    else:
        raise ValueError('unknown match %r' % (match,))
    ang = np.linspace(-0.5 * arc, 0.5 * arc, n + 1)
    z = np.linspace(-0.5 * height, 0.5 * height, na + 1)
    verts = [(rp * np.cos(a), rp * np.sin(a), zj) for zj in z for a in ang]
    tris = []
    for j in range(na):
        for i in range(n):
            a, b = j * (n + 1) + i, j * (n + 1) + i + 1
            c, d = (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    return TriMesh(np.array(verts, dtype=np.float64),
                   np.array(tris, dtype=np.int64))


def subset(mesh, keep):
    """The triangles of ``mesh`` picked by ``keep`` (a boolean mask or
    indices) as a mesh of their own. Vertices no kept triangle uses are
    dropped and the rest keep their order, so an RWG function of the
    subset is the same function, with the same sign, as on ``mesh``."""
    t = mesh.t[keep]
    used = np.unique(t)
    renum = -np.ones(mesh.nv, dtype=np.int64)
    renum[used] = np.arange(len(used))
    return TriMesh(mesh.v[used], renum[t])


def bent(mesh, radius):
    """A mesh lying in the plane z = 0, bent round a cylinder of
    ``radius`` about the z axis: ``(x, y, 0)`` goes to ``(radius cos(x /
    radius), radius sin(x / radius), y)``. Lengths along the sheet are
    kept (the vertices are on the cylinder, the facets are chords), the
    line x = 0 lands on the +x axis and the normal +z becomes the outward
    one."""
    if np.abs(mesh.v[:, 2]).max() > 1e-12 * max(np.abs(mesh.v).max(), 1e-300):
        raise ValueError('the mesh must lie in the plane z = 0')
    ang = mesh.v[:, 0] / radius
    if np.ptp(ang) >= 2.0 * np.pi:
        raise ValueError('the mesh is wider than the circumference')
    return TriMesh(np.stack([radius * np.cos(ang), radius * np.sin(ang),
                             mesh.v[:, 1]], axis=1), mesh.t.copy())


def placed(mesh, origin, x, y):
    """A mesh moved rigidly: the point ``(a, b, c)`` goes to ``origin +
    a x + b y + c (x cross y)`` for unit vectors ``x`` and ``y`` square
    to each other. A plate, which lies in z = 0 about the origin, thus
    lands in the plane through ``origin`` spanned by ``x`` and ``y``
    with its normal along ``x cross y``: with ``x = (1, 0, 0)`` and ``y
    = (0, 0, 1)`` it stands upright along x, as a fin does."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (abs(x @ x - 1.0) > 1e-12 or abs(y @ y - 1.0) > 1e-12
            or abs(x @ y) > 1e-12):
        raise ValueError('x and y must be unit vectors square to each other')
    frame = np.stack([x, y, np.cross(x, y)])
    return TriMesh(mesh.v @ frame + np.asarray(origin, dtype=np.float64),
                   mesh.t.copy())


def concatenate(meshes):
    """Several meshes as one (separate bodies; no vertices are merged)."""
    meshes = list(meshes)
    offset = np.cumsum([0] + [m.nv for m in meshes[:-1]])
    return TriMesh(np.concatenate([m.v for m in meshes]),
                   np.concatenate([m.t + o for m, o in zip(meshes, offset)]))


def _coincident(v, reach):
    """Points within ``reach`` of each other taken as one point (in
    chains: a to b and b to c makes all three one). Returns ``(keep,
    new)``: the points kept, the first of each group in their order, and
    the new number of every point."""
    from scipy.spatial import cKDTree
    near = cKDTree(v).query_pairs(reach, output_type='ndarray')
    graph = coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])),
                       shape=(len(v), len(v)))
    group = connected_components(graph, directed=False)[1]
    first = np.full(group.max() + 1, len(v), dtype=np.int64)
    np.minimum.at(first, group, np.arange(len(v)))
    keep = np.sort(first)                    # one vertex a group, in order
    renum = np.empty(len(v), dtype=np.int64)
    renum[keep] = np.arange(len(keep))
    return keep, renum[first[group]]


def weld(meshes, tol=1e-9):
    """Several meshes as ONE surface: vertices that coincide become one
    vertex, so that triangles of different meshes share edges where the
    meshes meet. A fin whose foot runs along mesh edges of a plate
    becomes a junction, and a lid laid on an open box closes it.

    The meshes must CONFORM where they meet: each has to have its own
    vertices at the same points along the line, since a vertex of one
    that lies in the middle of an edge of the other joins nothing.
    Vertices closer than ``tol`` times the size of the whole are merged;
    a triangle that two meshes both have (two boxes with a face in
    common) is kept once. The result is not oriented: call
    :meth:`TriMesh.orient`.
    """
    meshes = list(meshes)
    v = np.concatenate([m.v for m in meshes])
    offset = np.cumsum([0] + [m.nv for m in meshes[:-1]])
    t = np.concatenate([m.t + o for m, o in zip(meshes, offset)])
    keep, new = _coincident(v, tol * np.ptp(v, axis=0).max())
    t = new[t]
    once = np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]
    return TriMesh(v[keep], t[np.sort(once)])


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------
def read_msh(path):
    """Read the triangles of a Gmsh ``.msh`` file (ASCII, format 2.2 or 4.1).

    Only 3-node triangles are kept; nodes no triangle uses are dropped.
    The orientation is whatever the file has: call :meth:`TriMesh.orient`.
    Write a suitable file with, e.g., ``gmsh -2 -format msh2 model.geo``.
    """
    with open(path, 'r') as fh:
        lines = [ln.strip() for ln in fh]

    def section(name):
        try:
            a = lines.index('$' + name)
            b = lines.index('$End' + name, a)
        except ValueError:
            raise ValueError('%s: no $%s section' % (path, name))
        return lines[a + 1:b]

    fmt = section('MeshFormat')[0].split()
    version, binary = float(fmt[0]), int(fmt[1])
    if binary != 0:
        raise ValueError('%s: binary .msh files are not supported' % path)
    tags, coords, tris = [], [], []
    if version < 3.0:
        body = section('Nodes')
        for ln in body[1:1 + int(body[0])]:
            p = ln.split()
            tags.append(int(p[0]))
            coords.append([float(p[1]), float(p[2]), float(p[3])])
        body = section('Elements')
        for ln in body[1:1 + int(body[0])]:
            p = ln.split()
            if int(p[1]) == 2:                       # 3-node triangle
                ntag = int(p[2])
                tris.append([int(q) for q in p[3 + ntag:6 + ntag]])
    else:
        body = section('Nodes')
        nblock = int(body[0].split()[0])
        row = 1
        for _ in range(nblock):
            cnt = int(body[row].split()[3])
            row += 1
            tags += [int(body[row + i]) for i in range(cnt)]
            row += cnt
            coords += [[float(q) for q in body[row + i].split()[:3]]
                       for i in range(cnt)]
            row += cnt
        body = section('Elements')
        nblock = int(body[0].split()[0])
        row = 1
        for _ in range(nblock):
            head = body[row].split()
            etype, cnt = int(head[2]), int(head[3])
            row += 1
            if etype == 2:
                tris += [[int(q) for q in body[row + i].split()[1:4]]
                         for i in range(cnt)]
            row += cnt
    if not tris:
        raise ValueError('%s: no triangles' % path)
    tags = np.array(tags)
    coords = np.array(coords)
    tris = np.array(tris, dtype=np.int64)
    used = np.unique(tris)
    lookup = -np.ones(tags.max() + 1, dtype=np.int64)
    lookup[tags] = np.arange(len(tags))
    renum = -np.ones(len(tags), dtype=np.int64)
    renum[lookup[used]] = np.arange(len(used))
    return TriMesh(coords[lookup[used]], renum[lookup[tris]])


def _stl_binary(data):
    """The corners of a binary STL's facets, ``(n, 3, 3)`` float64, or
    None if ``data`` is not one: 80 bytes of heading, the number of
    facets, and 50 bytes a facet (a normal, three corners, two spare
    bytes), which fixes the file's length."""
    if len(data) < 84:
        return None
    n = int(np.frombuffer(data, dtype='<u4', count=1, offset=80)[0])
    if len(data) != 84 + 50 * n:
        return None
    rec = np.frombuffer(data, dtype=np.dtype([('f', '<f4', (4, 3)),
                                              ('spare', '<u2')]),
                        count=n, offset=84)
    return rec['f'][:, 1:].astype(np.float64)


def _stl_ascii(path, data):
    """The corners of an ASCII STL's facets, ``(n, 3, 3)`` float64."""
    import re
    text = data.decode('latin-1')
    found = re.findall(r'(?i)(?<![a-z])vertex\s+(\S+)\s+(\S+)\s+(\S+)', text)
    # the corners between each loop's start and its end, so that a loop
    # of two corners or of four is caught and not read as triangles
    loops = [len(re.findall(r'(?i)(?<![a-z])vertex(?![a-z])', body))
             for body in re.findall(r'(?is)outer\s+loop(.*?)endloop', text)]
    if not found and not loops:
        raise ValueError('%s: no facets' % path)
    if 3 * len(loops) != len(found) or set(loops) != {3}:
        raise ValueError('%s: a facet that is not a triangle, or one cut '
                         'short (%d corners in %d loops)'
                         % (path, len(found), len(loops)))
    try:
        return np.array(found, dtype=np.float64).reshape(-1, 3, 3)
    except ValueError:
        raise ValueError('%s: a coordinate that is not a number' % path)


def _split_at_low_corners(v, t, reach):
    """Triangles no higher than ``reach`` over their longest edge taken
    out of a surface without opening it.

    Such a triangle has a corner on (or within ``reach`` of) the edge
    its other two corners make. It has no area to speak of, but the
    triangle on the other side of that edge does not know of the corner
    in the middle of it, and with the flat one merely dropped the
    surface would be open along the edge. So every other triangle on
    the edge is cut in two at that corner, and the flat one, whose
    halves are then lines, goes. Returns the new triangles.
    """
    nv = len(v)
    for _ in range(200):
        tv = v[t]
        side = np.stack([np.linalg.norm(tv[:, (k + 2) % 3] - tv[:, (k + 1) % 3],
                                        axis=1) for k in range(3)], axis=1)
        k = np.argmax(side, axis=1)
        rows = np.arange(len(t))
        twice = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0],
                                        tv[:, 2] - tv[:, 0]), axis=1)
        low = np.flatnonzero(twice <= reach * side[rows, k])
        if len(low) == 0:
            break
        a, b = t[:, [1, 2, 0]], t[:, [2, 0, 1]]
        key = np.minimum(a, b) * np.int64(nv) + np.maximum(a, b)   # (nt, 3)
        # one corner an edge, and one cut a triangle, this time round
        edge, first = np.unique(key[low, k[low]], return_index=True)
        corner = t[low, k[low]][first]
        pos = np.minimum(np.searchsorted(edge, key), len(edge) - 1)
        hit = edge[pos] == key
        if hit.sum(axis=1).max() > 1:
            lowest = np.where(hit, pos, len(edge)).min(axis=1)
            keep = np.ones(len(edge), dtype=bool)
            keep[pos[hit & (pos != lowest[:, None])]] = False
            edge, corner = edge[keep], corner[keep]
            pos = np.minimum(np.searchsorted(edge, key), len(edge) - 1)
            hit = edge[pos] == key
        tri, loc = np.nonzero(hit)
        m = corner[pos[tri, loc]]
        p, q, r = t[tri, loc], t[tri, (loc + 1) % 3], t[tri, (loc + 2) % 3]
        rest = np.ones(len(t), dtype=bool)
        rest[tri] = False
        t = np.concatenate([t[rest], np.stack([p, q, m], axis=1),
                            np.stack([p, m, r], axis=1)])
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2])
              & (t[:, 2] != t[:, 0])]
    return t


def read_stl(path, scale=1.0, tol=1e-6):
    """Read an STL file, binary or ASCII, as one surface.

    An STL file lists its triangles one by one, each with its own three
    corners, and says nothing of which triangles share a corner; the
    corners that coincide are made one vertex here, as :func:`weld` does
    it. Corners closer than ``tol`` times the size of the whole are
    merged. The default, a millionth, is above what the single precision
    of a binary file resolves on a part that sits near its origin, and
    far below any edge a mesh can use; give ``tol=0`` to merge only
    corners that are the same to the last bit. A facet that has two
    corners in one point is
    dropped (it has no area, and its neighbours meet without it), and a
    facet the file has twice is kept once. A facet with a corner on the
    line between its other two (or within the tolerance of it) is taken
    out as well, and the triangles on the other side of that line are
    cut in two at the corner, so that the surface stays in one piece
    there: CAD programs write such facets where a corner of one face
    lies along the edge of the next.

    An STL file names no unit: ``scale`` is what one of its units is in
    metres, ``1e-3`` for a file in millimetres. The tolerance is
    relative, so it does not depend on it.

    Vertices are numbered in the order the file first names them and
    triangles are in the file's order. The orientation is the file's
    order of corners (its normal vectors are not read): call
    :meth:`TriMesh.orient`.

    Whether the surface is fit to solve on is another matter. A mesher's
    STL is a mesh. A CAD program's is a tessellation made to be looked
    at or printed: long thin triangles, as large as the flatness of the
    part lets them be, and now and then with a corner of one in the
    middle of an edge of the next, which joins nothing and leaves the
    surface open there. :meth:`TriMesh.edge_lengths`,
    :meth:`TriMesh.quality` and :meth:`TriMesh.components` say which of
    the two a file is.
    """
    with open(path, 'rb') as fh:
        data = fh.read()
    tv = _stl_binary(data)
    if tv is None:
        # not binary by its length: text, if it begins as an ASCII file
        # does (a binary file's heading may begin with "solid" too)
        head = data[:4096].lstrip(b'\xef\xbb\xbf \t\r\n').lower()
        if head.startswith(b'solid') and (b'facet' in head
                                          or b'endsolid' in head):
            tv = _stl_ascii(path, data)
        elif len(data) >= 84:
            n = int(np.frombuffer(data, dtype='<u4', count=1, offset=80)[0])
            raise ValueError(
                '%s: not an STL file, or a binary one cut short or padded '
                '(%d bytes; its count of %d facets needs %d)'
                % (path, len(data), n, 84 + 50 * n))
        else:
            raise ValueError('%s: not an STL file' % path)
    if len(tv) == 0:
        raise ValueError('%s: no facets' % path)
    if not np.all(np.isfinite(tv)):
        raise ValueError('%s: a coordinate that is not finite' % path)
    v = tv.reshape(-1, 3) * float(scale) + 0.0           # and -0 becomes 0
    # the corners that are the same to the last bit first, which leaves
    # the search for near ones a sixth of the points
    uniq, first, inv = np.unique(v, axis=0, return_index=True,
                                 return_inverse=True)
    order = np.argsort(first)                # in the order the file has them
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    v, t = uniq[order], rank[inv.ravel()].reshape(-1, 3)
    reach = max(tol, 0.0) * np.ptp(v, axis=0).max()
    if reach > 0.0:
        keep, new = _coincident(v, reach)
        v, t = v[keep], new[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    if len(t) == 0:
        raise ValueError('%s: no facet with an area' % path)
    once = np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]
    t = _split_at_low_corners(v, t[np.sort(once)], reach)
    if len(t) == 0:
        raise ValueError('%s: no facet with an area' % path)
    once = np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]
    t = t[np.sort(once)]
    used = np.unique(t)                      # a dropped facet's own corner
    renum = -np.ones(len(v), dtype=np.int64)
    renum[used] = np.arange(len(used))
    v, t = v[used], renum[t]
    flat = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]],
                                   v[t[:, 2]] - v[t[:, 0]]), axis=1) <= 0.0
    if flat.any():
        raise ValueError('%s: %d facet(s) without area that could not be '
                         'taken out' % (path, int(flat.sum())))
    return TriMesh(v, t)


# ---------------------------------------------------------------------------
# meshes made by the gmsh program
# ---------------------------------------------------------------------------
def run_gmsh(geo, threads=1):
    """Mesh a Gmsh script (the text of a ``.geo`` file) with the ``gmsh``
    program and return its triangles (:func:`read_msh`; not oriented).
    Raises ``RuntimeError`` if the program is missing or fails.

    One thread by default: with several, Gmsh 4.14 was seen to give a
    different mesh of the same script from one run to the next (5878,
    5886 and 5892 triangles for one plate), and a study or a validator
    wants the same mesh every time."""
    import os
    import shutil
    import subprocess
    import tempfile
    if shutil.which('gmsh') is None:
        raise RuntimeError('the gmsh program is not installed')
    work = tempfile.mkdtemp(prefix='glint_gmsh_')
    try:
        src, out = os.path.join(work, 'm.geo'), os.path.join(work, 'm.msh')
        with open(src, 'w') as fh:
            fh.write(geo)
        run = subprocess.run(['gmsh', '-2', '-format', 'msh2', '-nt',
                              str(int(threads)), '-o', out, src],
                             capture_output=True, text=True)
        if run.returncode != 0 or not os.path.exists(out):
            raise RuntimeError('gmsh failed: %s'
                               % (run.stderr or run.stdout)[-400:])
        return read_msh(out)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def slotted_plate(lx, ly, h, slots=(), h_slot=None, keep=1.0, growth=0.4):
    """A flat plate ``lx`` by ``ly`` in the plane z = 0, centred on the
    origin, with narrow rectangular slots, meshed by Gmsh.

    ``slots`` is a list of ``(x, y, length, width, angle)``: a rectangle
    centred on ``(x, y)`` whose long side makes ``angle`` (radians) with
    the x axis. A slot may run to the edge of the plate (it must not run
    past it), which cuts the plate in two. The mesh edge is ``h`` away
    from the slots and ``h_slot`` at them; it stays ``h_slot`` out to
    ``keep`` slot widths from a slot's edge and then grows by ``growth``
    for each unit of distance.

    The slots are meshed too. Returns ``(mesh, plug)``: the mesh of the
    WHOLE plate, and a boolean ``(nt,)`` marking the triangles that lie
    in a slot. ``subset(mesh, ~plug)`` is the slotted plate and ``mesh``
    is the same plate with its slots filled in, triangle for triangle the
    same outside them, so the difference between two solutions is the
    slots' doing and not the mesh's.
    """
    slots = [tuple(float(q) for q in sl) for sl in slots]
    if slots and h_slot is None:
        raise ValueError('h_slot is needed when there are slots')
    geo = ['SetFactory("OpenCASCADE");',
           'Rectangle(1) = {%.12g, %.12g, 0, %.12g, %.12g};'
           % (-0.5 * lx, -0.5 * ly, lx, ly)]
    for i, (x, y, length, width, angle) in enumerate(slots):
        geo.append('Rectangle(%d) = {%.12g, %.12g, 0, %.12g, %.12g};'
                   % (i + 2, x - 0.5 * length, y - 0.5 * width, length,
                      width))
        if angle != 0.0:
            geo.append('Rotate {{0, 0, 1}, {%.12g, %.12g, 0}, %.12g} '
                       '{ Surface{%d}; }' % (x, y, angle, i + 2))
    if slots:
        geo.append('BooleanFragments{ Surface{1}; Delete; }'
                   '{ Surface{2:%d}; Delete; }' % (len(slots) + 1))
        geo.append('edges() = {};')
        for x, y, length, width, angle in slots:
            c, sn = abs(np.cos(angle)), abs(np.sin(angle))
            bx = 0.5 * (length * c + width * sn) + 0.01 * width
            by = 0.5 * (length * sn + width * c) + 0.01 * width
            geo.append('edges() += Curve In BoundingBox {%.12g, %.12g, -1, '
                       '%.12g, %.12g, 1};' % (x - bx, y - by, x + bx, y + by))
        wmax = max(sl[3] for sl in slots)
        geo += ['Field[1] = Distance;',
                'Field[1].CurvesList = {edges()};',
                'Field[1].Sampling = %d;'
                % max(20, int(np.ceil(2.0 * max(sl[2] for sl in slots)
                                      / h_slot))),
                'Field[2] = Threshold;',
                'Field[2].InField = 1;',
                'Field[2].SizeMin = %.12g;' % h_slot,
                'Field[2].SizeMax = %.12g;' % h,
                'Field[2].DistMin = %.12g;' % (keep * wmax),
                'Field[2].DistMax = %.12g;'
                % (keep * wmax + (h - h_slot) / growth),
                'Background Field = 2;']
    geo += ['Mesh.MeshSizeExtendFromBoundary = 0;',
            'Mesh.MeshSizeFromPoints = 0;',
            'Mesh.MeshSizeFromCurvature = 0;',
            'Mesh.MeshSizeMax = %.12g;' % h,
            'Mesh.Algorithm = 6;']
    mesh = run_gmsh('\n'.join(geo) + '\n')
    if np.einsum('n->', mesh.normal[:, 2]) < 0.0:      # normals to +z
        mesh = TriMesh(mesh.v, mesh.t[:, [0, 2, 1]])
    plug = np.zeros(mesh.nt, dtype=bool)
    for x, y, length, width, angle in slots:
        d = mesh.centroid[:, :2] - (x, y)
        u = d[:, 0] * np.cos(angle) + d[:, 1] * np.sin(angle)
        w = -d[:, 0] * np.sin(angle) + d[:, 1] * np.cos(angle)
        plug |= (np.abs(u) < 0.5 * length) & (np.abs(w) < 0.5 * width)
    return mesh, plug
