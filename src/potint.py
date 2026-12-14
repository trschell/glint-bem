# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Closed-form potential integrals over a flat triangle.

For an observation point ``r`` and a source triangle ``T`` with unit
normal ``n`` (right-handed about the vertex order), write ``R = |r - r'|``,
``w0 = (r - r').n`` (constant over ``T``: the signed height of ``r``) and
``rho = r - w0 n`` (the foot of ``r`` in the plane of ``T``). This module
returns, exactly,

    S[k]   = Int_T R**k dS'                  k = -1, 1, 3
    V[k]   = Int_T (r' - rho) R**k dS'       k = -1, 1, 3   (in-plane)
    gs     = Int_T grad'_s (1/R) dS'  =  Int_T (rho - r') / R**3 dS'
    omega  = w0 Int_T R**-3 dS'       =  Int_T (r - r').n / R**3 dS'

``omega`` is minus the solid angle ``T`` subtends at ``r``, signed by the
side ``r`` is on; it is zero for ``r`` in the plane of ``T``, inside or
out. With these the full gradient is

    Int_T grad' (1/R) dS' = Int_T (r - r') / R**3 dS' = gs + omega n

They are what singularity extraction needs: the odd powers of ``R`` in
``exp(-jkR)/R`` and in its gradient are exactly the terms a quadrature
rule cannot integrate near ``R = 0``, and they are taken out analytically
(:mod:`dense`), leaving a remainder that is smooth.

Construction (Wilton et al. 1984; the recursions as in Jarvenpaa, Taskinen
and Yla-Oijala 2006). Per edge ``i``, running from ``p-`` to ``p+``
counter-clockwise about ``n``, with unit tangent ``s`` and outward in-plane
normal ``m = s x n``:

    s+- = (p+- - r).s     t0 = (p+ - r).m     R+- = |p+- - r|
    R0**2 = t0**2 + w0**2

``t0`` is POSITIVE when ``rho`` is on the triangle's side of the edge.
Line integrals ``L[k] = Int_edge R**k dl``:

    L[-1] = log((R+ + s+) / (R- + s-))
    L[k]  = (s+ R+**k - s- R-**k + k R0**2 L[k-2]) / (k + 1)

Surface integrals, from the divergence theorem applied to
``(r' - rho) R**k`` and to ``R**(k+2)``:

    |w0| Int_T R**-3 dS' = sum_i beta_i
    beta_i = atan(t0 s+ / (R0**2 + |w0| R+)) - atan(t0 s- / (R0**2 + |w0| R-))
    S[k]   = (k w0**2 S[k-2] + sum_i t0_i L_i[k]) / (k + 2)
    V[k]   = sum_i m_i L_i[k+2] / (k + 2)
    gs     = sum_i m_i L_i[-1]

Everything is vectorised: ``r`` is ``(..., 3)`` and ``tri`` is
``(..., 3, 3)``, broadcast against each other.

Singular set. The integrals are finite everywhere except that ``gs`` (and
the derivative of the others) is logarithmic ON an edge segment. A point
on the LINE of an edge but off the segment is regular and is evaluated
without loss (three algebraically equal forms of the logarithm, each used
where it is free of cancellation). A point on the segment itself returns
finite ``S`` and ``V`` and a huge, not infinite, ``gs``. Validated by
``validation/validate_potint.py`` against quadrature that shares no code
with these formulas.
"""
import numpy as np

import backend


class PotInt(object):
    """Result of :func:`integrals`; see the module docstring."""
    __slots__ = ('n', 'w0', 'rho', 'S', 'V', 'gs', 'omega')


def _norm(a):
    xp = backend.array_module(a)
    return xp.sqrt(xp.einsum('...k,...k->...', a, a))


def integrals(r, tri, kmax=3):
    """Closed-form integrals of the module docstring.

    Parameters
    ----------
    r : (..., 3) observation points.
    tri : (..., 3, 3) source triangles (vertex, xyz).
    kmax : 1 or 3. With 1 the ``k = 3`` members are not computed.
    """
    xp = backend.array_module(r, tri)
    r = xp.asarray(r, dtype=xp.float64)
    tri = xp.asarray(tri, dtype=xp.float64)
    v0 = tri[..., 0, :]
    nvec = xp.cross(tri[..., 1, :] - v0, tri[..., 2, :] - v0)
    n = nvec / _norm(nvec)[..., None]
    w0 = xp.einsum('...k,...k->...', r - v0, n)
    rho = r - w0[..., None] * n
    aw = xp.abs(w0)

    # Edge i is opposite vertex i: from vertex i+1 (p-) to vertex i+2 (p+).
    pm = tri[..., [1, 2, 0], :]
    pp = tri[..., [2, 0, 1], :]
    e = pp - pm
    s = e / _norm(e)[..., None]
    m = xp.cross(s, n[..., None, :])
    dm = pm - r[..., None, :]
    dp = pp - r[..., None, :]
    sm = xp.einsum('...k,...k->...', dm, s)
    sp = xp.einsum('...k,...k->...', dp, s)
    t0 = xp.einsum('...k,...k->...', dp, m)
    Rm = _norm(dm)
    Rp = _norm(dp)
    R0sq = t0 * t0 + (w0 * w0)[..., None]

    # log((R+ + s+)/(R- + s-)) in the form free of cancellation for the
    # signs of s- and s+ (s- < s+ always). The floors act only for a
    # point within 1e-15 edge lengths of the segment, i.e. ON it to the
    # rounding of its own coordinates: there L[-1] is truly infinite, and
    # the floor makes it merely huge so that what it multiplies (t0, R0**2,
    # or a vanishing quadrature weight) decides the product, not a NaN.
    le = _norm(e)
    tiny = 1e-15 * le
    # (each form is evaluated everywhere and selected afterwards; the two
    # not selected may be log(0) or log(negative rounding), hence errstate)
    with backend.errstate(xp, divide='ignore', invalid='ignore'):
        fa = xp.log((Rp + sp) / xp.maximum(Rm + sm, tiny))        # 0 <= s-
        fb = xp.log((Rm - sm) / xp.maximum(Rp - sp, tiny))        # s+ <= 0
        fc = xp.log(xp.maximum(Rp + sp, tiny) * xp.maximum(Rm - sm, tiny)
                    / xp.maximum(R0sq, tiny * tiny))              # s- < 0 < s+
    Lm1 = xp.where(sm >= 0.0, fa, xp.where(sp <= 0.0, fb, fc))
    L1 = 0.5 * (sp * Rp - sm * Rm + R0sq * Lm1)
    L3 = 0.25 * (sp * Rp**3 - sm * Rm**3 + 3.0 * R0sq * L1)

    # arctan2 with a non-negative second argument is atan, and is 0 at
    # (0, 0): a point on an edge line in the plane contributes nothing.
    beta = (xp.arctan2(t0 * sp, R0sq + aw[..., None] * Rp)
            - xp.arctan2(t0 * sm, R0sq + aw[..., None] * Rm))
    sbeta = beta.sum(axis=-1)

    out = PotInt()
    out.n, out.w0, out.rho = n, w0, rho
    out.omega = xp.sign(w0) * sbeta
    out.gs = xp.einsum('...ik,...i->...k', m, Lm1)
    Sm1 = (t0 * Lm1).sum(axis=-1) - aw * sbeta
    S1 = (w0 * w0 * Sm1 + (t0 * L1).sum(axis=-1)) / 3.0
    out.S = {-1: Sm1, 1: S1}
    out.V = {-1: xp.einsum('...ik,...i->...k', m, L1),
             1: xp.einsum('...ik,...i->...k', m, L3) / 3.0}
    if kmax >= 3:
        L5 = (sp * Rp**5 - sm * Rm**5 + 5.0 * R0sq * L3) / 6.0
        out.S[3] = (3.0 * w0 * w0 * S1 + (t0 * L3).sum(axis=-1)) / 5.0
        out.V[3] = xp.einsum('...ik,...i->...k', m, L5) / 5.0
    return out


def self_inverse_distance(tri):
    """Int_T Int_T 1/R dS dS' for a triangle against itself, closed form.

    Eibert and Hansen (1995):  -(4 A**2 / 3) sum_i log(1 - l_i/s) / l_i,
    ``l_i`` the side lengths and ``s`` the semi-perimeter. Used as an
    independent reference for the outer self rule, not by the solver.
    """
    tri = np.asarray(tri, dtype=np.float64)
    la = _norm(tri[..., 1, :] - tri[..., 2, :])
    lb = _norm(tri[..., 2, :] - tri[..., 0, :])
    lc = _norm(tri[..., 0, :] - tri[..., 1, :])
    sp = 0.5 * (la + lb + lc)
    area = 0.5 * _norm(np.cross(tri[..., 1, :] - tri[..., 0, :],
                                tri[..., 2, :] - tri[..., 0, :]))
    tot = (np.log1p(-la / sp) / la + np.log1p(-lb / sp) / lb
           + np.log1p(-lc / sp) / lc)
    return -(4.0 / 3.0) * area * area * tot
