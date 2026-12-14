# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Quadrature rules on a triangle, in barycentric coordinates.

Every rule is returned as ``(bary, w)``: ``bary`` is ``(n, 3)`` with rows
summing to one, ``w`` is ``(n,)`` and sums to one, so that

    Int_T f dS  ~  A * sum_i w[i] * f(bary[i] @ vertices)

Three families, each for a different job:

``symmetric(degree)``
    Fully symmetric rules with positive weights, for smooth integrands.
    Degrees 1, 2 and 5 are closed forms; 4, 6 and 8 are Dunavant's rules.
    Above 8 the request falls through to :func:`conical`.

``conical(n)``
    The collapsed tensor rule (Gauss-Jacobi toward the apex, Gauss-Legendre
    across), exact to degree ``2n - 1`` with ``n*n`` points, for any ``n``.
    The collapse is at vertex 0. It serves smooth integrands of high
    degree: ``symmetric`` above degree 8, and the brute-force references
    of the validators. It is NOT the rule for a shared vertex: a potential
    there goes like ``rho log rho`` along a ray, which is not
    polynomial-like, and the rule converges only algebraically (measured:
    1e-6 at n = 8, 1e-7 at n = 12).

``corner(nr, nv, qr, qv)``
    The OUTER rule for a triangle that touches the source triangle. A
    potential is not smooth where the two touch: in the distance ``d`` to
    a shared edge it behaves like ``d log d`` (its gradient like
    ``log d``), and in the distance ``rho`` to a shared vertex like
    ``rho log rho``. ``corner`` is the collapsed rule about vertex 0 with
    the substitutions ``rho = a**qr`` along rays and ``v = b**qv`` in the
    angle measured from the edge 0-1, so that both behaviours become
    smooth in the Gauss-Legendre variables ``a`` and ``b``. In these
    coordinates ``d`` is proportional to ``rho * v``: the edge and vertex
    singularities factor, which is why a tensor rule suffices.

``self_rule``, ``edge_rule`` and ``vertex_rule`` cut a triangle into the
pieces on which ``corner`` applies -- six for a triangle against itself
(every vertex and every edge is singular), two beside a shared edge, one
at a shared vertex.

The tabulated numbers are checked for polynomial exactness to rounding by
``validation/validate_quadrature.py``; a mistyped digit fails there.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi

_SQ15 = np.sqrt(15.0)

# Orbits: ('c', w) the centroid; ('3', a, w) the three permutations of
# (1-2a, a, a); ('6', a, b, w) the six permutations of (a, b, 1-a-b).
_TABLE = {
    1: [('c', 1.0)],
    2: [('3', 1.0 / 6.0, 1.0 / 3.0)],
    4: [('3', 0.445948490915965, 0.223381589678011),
        ('3', 0.091576213509771, 0.109951743655322)],
    5: [('c', 9.0 / 40.0),
        ('3', (6.0 - _SQ15) / 21.0, (155.0 - _SQ15) / 1200.0),
        ('3', (6.0 + _SQ15) / 21.0, (155.0 + _SQ15) / 1200.0)],
    6: [('3', 0.063089014491502, 0.050844906370207),
        ('3', 0.249286745170910, 0.116786275726379),
        ('6', 0.053145049844817, 0.310352451033784, 0.082851075618374)],
    8: [('c', 0.144315607677787),
        ('3', 0.459292588292723, 0.095091634267285),
        ('3', 0.170569307751760, 0.103217370534718),
        ('3', 0.050547228317031, 0.032458497623198),
        ('6', 0.008394777409958, 0.263112829634638, 0.027230314174435)],
}
# The degree actually delivered for a requested one.
_SERVE = {1: 1, 2: 2, 3: 4, 4: 4, 5: 5, 6: 6, 7: 8, 8: 8}


def _expand(orbits):
    pts, wts = [], []
    for o in orbits:
        if o[0] == 'c':
            pts.append((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))
            wts.append(o[1])
        elif o[0] == '3':
            a, w = o[1], o[2]
            b = 1.0 - 2.0 * a
            pts += [(b, a, a), (a, b, a), (a, a, b)]
            wts += [w] * 3
        else:
            a, b, w = o[1], o[2], o[3]
            c = 1.0 - a - b
            pts += [(a, b, c), (a, c, b), (b, a, c),
                    (b, c, a), (c, a, b), (c, b, a)]
            wts += [w] * 6
    bary = np.array(pts)
    w = np.array(wts)
    # The tabulated weights sum to one only to their printed digits.
    return bary, w / w.sum()


def symmetric(degree):
    """A positive symmetric rule exact to at least `degree`."""
    degree = int(degree)
    if degree < 1:
        raise ValueError('degree must be >= 1')
    if degree in _SERVE:
        return _expand(_TABLE[_SERVE[degree]])
    return conical((degree + 2) // 2)


def _gl01(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def conical(n, nv=None):
    """Collapsed tensor rule, collapse at vertex 0; exact to degree 2n-1.

    ``n`` Gauss-Jacobi points along rays from vertex 0, ``nv`` (default
    ``n``) Gauss-Legendre points across.
    """
    nv = n if nv is None else nv
    # u = barycentric coordinate of vertex 0; the area element carries
    # the weight (1 - u).
    x, wj = roots_jacobi(n, 1.0, 0.0)
    u = 0.5 * (x + 1.0)
    wu = 0.5 * wj                      # sums to 1 = 2 * Int_0^1 (1-u) du
    v, wv = _gl01(nv)
    U, V = np.meshgrid(u, v, indexing='ij')
    W = np.outer(wu, wv)
    bary = np.stack([U, (1.0 - U) * (1.0 - V), (1.0 - U) * V], axis=-1)
    return bary.reshape(-1, 3), W.ravel()


def corner(nr, nv, qr=3, qv=3):
    """Collapsed rule about vertex 0, graded toward it and toward edge 0-1.

    ``rho = a**qr`` is one minus the barycentric coordinate of vertex 0
    and ``v = b**qv`` runs from the edge 0-1 (``v = 0``) to the edge 0-2.
    ``nr`` and ``nv`` Gauss-Legendre points in ``a`` and ``b``. ``qv = 1``
    leaves the angle ungraded (a shared vertex with no shared edge).

    Grading is paid for in polynomial exactness: the rule integrates a
    degree-``d`` polynomial exactly only for ``nr >= qr*(d + 2)/2`` and
    ``nv >= (qv*(d + 1))/2``. The measured table is in
    ``validation/validate_quadrature.py``.
    """
    a, wa = _gl01(nr)
    b, wb = _gl01(nv)
    rho = a ** qr
    drho = qr * a ** (qr - 1) * wa
    v = b ** qv
    dv = qv * b ** (qv - 1) * wb
    RHO, V = np.meshgrid(rho, v, indexing='ij')
    W = np.outer(2.0 * rho * drho, dv)
    bary = np.stack([1.0 - RHO, RHO * (1.0 - V), RHO * V], axis=-1)
    return bary.reshape(-1, 3), W.ravel()


def _pieces(pieces, nr, nv, qr, qv):
    """Assemble `corner` rules on sub-triangles given in parent barycentrics.

    Each piece is ``(sub, graded_angle)`` with ``sub`` a (3, 3) array whose
    rows are the piece's vertices: the singular vertex, the far end of its
    singular edge, and a regular point.
    """
    out_b, out_w = [], []
    for sub, graded_angle in pieces:
        b, w = corner(nr, nv, qr, qv if graded_angle else 1)
        sub = np.asarray(sub, dtype=np.float64)
        frac = abs(np.linalg.det(sub))          # area fraction of the piece
        out_b.append(b @ sub)
        out_w.append(w * frac)
    return np.concatenate(out_b), np.concatenate(out_w)


_E = np.eye(3)
_C = np.full(3, 1.0 / 3.0)


def self_rule(nr, nv, qr=3, qv=3):
    """Outer rule for a triangle against itself: 6 corner pieces.

    Each vertex ``j`` gets two pieces, one per edge leaving it:
    (v_j, midpoint of that edge, centroid).
    """
    pieces = []
    for j in range(3):
        for k in ((j + 1) % 3, (j + 2) % 3):
            pieces.append((np.stack([_E[j], 0.5 * (_E[j] + _E[k]), _C]),
                           True))
    return _pieces(pieces, nr, nv, qr, qv)


def edge_rule(opposite, nr, nv, qr=3, qv=3):
    """Outer rule beside a shared edge: 2 corner pieces.

    The shared edge is the one opposite local vertex `opposite`; the
    median from that vertex splits the triangle so that each piece has one
    end of the shared edge as its singular vertex.
    """
    i, j, k = opposite, (opposite + 1) % 3, (opposite + 2) % 3
    mid = 0.5 * (_E[j] + _E[k])
    pieces = [(np.stack([_E[j], mid, _E[i]]), True),
              (np.stack([_E[k], mid, _E[i]]), True)]
    return _pieces(pieces, nr, nv, qr, qv)


def vertex_rule(shared, nr, nv, qr=3):
    """Outer rule at a shared vertex `shared` (no shared edge): 1 piece."""
    i, j, k = shared, (shared + 1) % 3, (shared + 2) % 3
    return _pieces([(np.stack([_E[i], _E[j], _E[k]]), False)],
                   nr, nv, qr, 1)
