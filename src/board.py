# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Dense method-of-moments matrices for flat metal in a layered medium.

The metal of a printed board: sheets that lie flat at a few heights in a
stack of dielectric layers (:mod:`layered`). The stack is in the kernel,
so the mesh is of the metal only, and a ground plane that is one of the
stack's ends is not meshed at all.

Formulation
-----------
The EFIE of :mod:`dense` with the two kernels of the stack in place of
the free-space one:

    Z_mn = j k0 eta0 [ <f_m, G_A f_n> - (1/k0^2) <div f_m, K_Phi div f_n> ]

``k0`` and ``eta0`` are those of free space whatever the layers are.
The right-hand side is a port's (:class:`excitation.DeltaGap`), which
does not see the kernel. Every triangle is horizontal; vertical ones
(vias) need kernels that are not there yet.

Integration
-----------
As in :mod:`dense`, and with its rules. A kernel of the stack is a few
terms ``c exp(-j k R) / (4 pi R)``, the source and its nearest images,
and a smooth rest held in a table (:meth:`layered.Kernel.table`).

*Near* pairs of triangles: each term is integrated as :mod:`dense`
integrates the free-space kernel, the odd powers of ``R`` over the
source triangle in closed form (:mod:`potint`) and what is left of it by
a rule. An image at path length ``g`` is the same integral with the
observation point lifted by ``g`` off the source triangle's plane. The
outer rule is the pair's own (a triangle against itself, across a
shared edge, at a shared vertex, apart), for the images too: close
under a sheet, an image is nearly as sharp as the source. The smooth
rest is integrated by the inner rule.

*Far* pairs: a product of two symmetric rules, on a spline of the whole
kernels against horizontal distance (:meth:`layered.Table.whole`).

Cost: ``O(nt^2)`` spline evaluations in NumPy on one thread, and one
table of Sommerfeld integrals for each pair of metal heights. A
prototype's cost: this is the reference the later, faster ones answer
to.
"""
import numpy as np

import dense
import potint
import quadrature as quad
from dense import ETA0

_FOURPI = 4.0 * np.pi


def _smooth(R, k):
    """``exp(-jkR)/R - 1/R + k^2 R/2 - k^4 R^3/24`` for a wavenumber that
    may be complex; finite at ``R = 0``. (:func:`dense.efie_smooth` is
    this for a real one.)"""
    x = k * np.asarray(R, dtype=np.float64)
    small = np.abs(x) < dense._X_SERIES
    xs = np.where(small, 1.0, x)
    out = k * (np.expm1(-1j * xs) / xs + 0.5 * xs - xs ** 3 / 24.0)
    if small.any():
        out[small] = k * dense._horner(dense._C_EFIE, x[small])
    return out


def _levels(g, stack_tol):
    """The heights the triangles lie at, and each triangle's."""
    if np.abs(np.abs(g.n[:, 2]) - 1.0).max() > 1e-9:
        raise ValueError('a triangle is not horizontal. Only flat metal can '
                         'be solved in a layered medium so far: vertical '
                         'currents (vias) need kernels that are not there '
                         'yet')
    z = g.c[:, 2]
    order = np.argsort(z)
    step = np.diff(z[order]) > max(stack_tol, 1e-9 * np.ptp(g.tv[..., :2]))
    level = np.empty(g.nt, dtype=np.int64)
    level[order] = np.concatenate([[0], np.cumsum(step)])
    heights = np.array([z[level == a].mean() for a in range(level.max() + 1)])
    return heights, level


def _near_blocks(g, pp, qq, bary, w, table, rules, k0, eta):
    """3x3 blocks of near pairs that share an outer rule and a pair of
    heights; as :func:`dense._near_group`, with the scalar means too.
    Returns ``(E, m0)``: ``E[pair, i, j]`` and the mean of ``K_Phi`` over
    each pair."""
    tp, tq, cq = g.tv[pp], g.tv[qq], g.c[qq]
    r = np.einsum('ab,mbk->mak', bary, tp)                  # (M, Na, 3)
    x = r - g.c[pp][:, None, :]
    bi, wi = quad.symmetric(rules.inner)
    yb = np.einsum('ab,mbk->mak', bi, tq) - cq[:, None, :]  # (M, Nb, 3)
    dh = (r - cq[:, None, :])[:, :, None, :2] - yb[:, None, :, :2]
    rho2 = np.einsum('mabk,mabk->mab', dh, dh)              # (M, Na, Nb)
    del dh
    inv_aq = 1.0 / g.area[qq][:, None]
    # the smooth rest, from the table
    sa, sp = table.smooth(np.sqrt(rho2))
    sa, sp = sa * wi, sp * wi
    g0a, g0p = sa.sum(axis=-1), sp.sum(axis=-1)             # (M, Na)
    gya = np.einsum('mab,mbk->mak', sa, yb)                 # (M, Na, 3)
    # the terms kept apart: the source and its nearest images
    (ca, ka, ga), (cp, kp, gp) = table.near
    for path in np.unique(np.concatenate([ga, gp])):
        lifted = r.copy()
        lifted[..., 2] = cq[:, None, 2] + path
        pi = potint.integrals(lifted, tq[:, None, :, :], kmax=3)
        rc = pi.rho - cq[:, None, :]
        dist = np.sqrt(rho2 + path * path)
        for which, cs, ks, gs in ((0, ca, ka, ga), (1, cp, kp, gp)):
            for c, k in zip(cs[gs == path], ks[gs == path]):
                k2, k4 = k * k, k ** 4
                sw = _smooth(dist, k) * wi
                s = pi.S[-1] - 0.5 * k2 * pi.S[1] + k4 / 24.0 * pi.S[3]
                if which:
                    g0p = g0p + c * (s * inv_aq + sw.sum(axis=-1)) / _FOURPI
                    continue
                g0a = g0a + c * (s * inv_aq + sw.sum(axis=-1)) / _FOURPI
                yy = (pi.V[-1] - 0.5 * k2 * pi.V[1] + k4 / 24.0 * pi.V[3]
                      + rc * s[..., None])
                gya = gya + c * (yy * inv_aq[..., None] + np.einsum(
                    'mab,mbk->mak', sw, yb)) / _FOURPI
    up, uq = g.u[pp], g.u[qq]
    m0 = g0a @ w
    mx = np.einsum('a,ma,mak->mk', w, g0a, x)
    my = np.einsum('a,mak->mk', w, gya)
    mxy = np.einsum('a,mak,mak->m', w, x, gya)
    a = (mxy[:, None, None]
         - np.einsum('mk,mjk->mj', mx, uq)[:, None, :]
         - np.einsum('mik,mk->mi', up, my)[:, :, None]
         + np.einsum('mik,mjk->mij', up, uq) * m0[:, None, None])
    m0p = g0p @ w
    ll = g.len[pp][:, :, None] * g.len[qq][:, None, :]
    return ll * (0.25j * k0 * eta * a
                 - (1j * eta / k0) * m0p[:, None, None]), m0p


def _far_blocks(g, pp, qq, spline, lo, hi, bo, ww, k0, eta):
    """Blocks ``[p, i, q, j]`` of triangles ``pp`` against ``qq`` by the
    product rule on a spline of the kernels; and the means of ``K_Phi``.
    The spline holds from ``lo`` to ``hi``; closer pairs are near ones,
    whose blocks are put in afterwards."""
    x = np.einsum('ab,pbk->pak', bo, g.tv[pp]) - g.c[pp][:, None, :]
    y = np.einsum('ab,qbk->qak', bo, g.tv[qq]) - g.c[qq][:, None, :]
    d = ((g.c[pp][:, None, :2] + x[..., :2])[:, :, None, None, :]
         - (g.c[qq][:, None, :2] + y[..., :2])[None, None, :, :, :])
    rho = np.clip(np.sqrt(np.einsum('paqbk,paqbk->paqb', d, d)), lo, hi)
    del d
    got = spline(rho) * ww[None, :, None, :, None]          # (P,Na,Q,Nb,2)
    gw, m0p = got[..., 0], got[..., 1].sum(axis=(1, 3))
    del got
    g0 = gw.sum(axis=3)
    m0 = g0.sum(axis=1)
    mx = np.einsum('paq,pak->pqk', g0, x)
    t = np.einsum('paqb,qbk->paqk', gw, y)
    my = t.sum(axis=1)
    mxy = np.einsum('paqk,pak->pq', t, x)
    up, uq = g.u[pp], g.u[qq]
    a = (mxy[:, None, :, None]
         - np.einsum('pqk,qjk->pqj', mx, uq)[:, None, :, :]
         - np.einsum('pik,pqk->piq', up, my)[:, :, :, None]
         + np.einsum('pik,qjk->piqj', up, uq) * m0[:, None, :, None])
    ll = g.len[pp][:, :, None, None] * g.len[qq][None, None, :, :]
    return ll * (0.25j * k0 * eta * a
                 - (1j * eta / k0) * m0p[:, None, :, None]), m0p


def assemble(rwg, kernel, eta=ETA0, rules=None, reach=None, tol=1e-6,
             scalar=False):
    """The EFIE matrix of flat metal in a stack.

    Parameters
    ----------
    rwg : :class:`surfmesh.RWG` of the metal. Every triangle is
        horizontal, at a height ``z`` of the stack's own (zero is the
        bottom of its first layer).
    kernel : :class:`layered.Kernel`, which holds the stack and the
        frequency.
    eta : impedance of free space.
    rules : :class:`dense.Rules`; the reference set by default.
    reach : images with a path up to this long are integrated in closed
        form over near pairs, the others by the rule. Default: four
        times the largest triangle's radius.
    tol : what the tables of the kernels interpolate to.
    scalar : also return ``m0``, ``(nt, nt)``: the mean of ``K_Phi``
        over each pair of triangles, which :func:`potential` takes.
    """
    mesh = rwg.mesh
    g = dense._Geom(rwg)
    rules = dense.Rules() if rules is None else rules
    if rules.near_factor <= 1.0:
        raise ValueError('near_factor is above 1 here, so that far pairs '
                         'are apart')
    k0 = kernel.k0
    heights, level = _levels(g, kernel.stack.tol)
    for z in heights:
        if kernel.stack.grounded(z):
            raise ValueError('metal at z = %g lies on a ground plane' % z)
    reach = 4.0 * g.radius.max() if reach is None else reach
    flat = g.tv[..., :2].reshape(-1, 2)
    span = 1.001 * float(np.linalg.norm(flat.max(axis=0) - flat.min(axis=0)))
    apart = 0.99 * (rules.near_factor - 1.0) * 2.0 * g.radius.min()
    tables, far = {}, {}
    for a in range(len(heights)):
        for b in range(a, len(heights)):
            tables[a, b] = tables[b, a] = kernel.table(
                heights[b], heights[a], span, reach=reach, tol=tol)
            lo = apart if a == b else 0.0
            far[a, b] = far[b, a] = (tables[a, b].whole(lo, tol), lo)

    # near pairs, by how they touch and by their heights
    p, q, kind, loc = dense.near_pairs(mesh, rules.near_factor)
    near_e = np.zeros((len(p), 3, 3), dtype=np.complex128)
    near_s = np.zeros(len(p), dtype=np.complex128)
    n = rules.touch
    groups = [(kind == 3, quad.self_rule(n, n, rules.touch_q, rules.touch_q)),
              (kind == 0, quad.symmetric(rules.near))]
    for i in range(3):
        groups.append(((kind == 2) & (loc == i),
                       quad.edge_rule(i, n, n, rules.touch_q, rules.touch_q)))
        groups.append(((kind == 1) & (loc == i),
                       quad.vertex_rule(i, n, n, rules.touch_q)))
    nb = len(quad.symmetric(rules.inner)[1])
    for mask, (bary, w) in groups:
        for (a, b), table in tables.items():
            idx = np.flatnonzero(mask & (level[p] == a) & (level[q] == b))
            step = max(1, 400_000 // (len(w) * nb))
            for s in range(0, len(idx), step):
                sl = idx[s:s + step]
                near_e[sl], near_s[sl] = _near_blocks(
                    g, p[sl], q[sl], bary, w, table, rules, k0, eta)

    # far pairs, row by row of test triangles
    bo, wo = quad.symmetric(rules.far)
    ww = np.outer(wo, wo)
    z = np.zeros((rwg.n, rwg.n), dtype=np.complex128)
    m0 = np.zeros((g.nt, g.nt), dtype=np.complex128) if scalar else None
    bounds = np.searchsorted(p, np.arange(g.nt + 1))
    members = [np.flatnonzero(level == a) for a in range(len(heights))]
    step = max(1, 1_000_000 // (len(wo) ** 2 * g.nt))
    for p0 in range(0, g.nt, step):
        p1 = min(p0 + step, g.nt)
        blk = np.empty((p1 - p0, 3, g.nt, 3), dtype=np.complex128)
        rows = np.arange(p0, p1)
        for a in range(len(heights)):
            mine = rows[level[rows] == a]
            if not len(mine):
                continue
            for b in range(len(heights)):
                spline, lo = far[a, b]
                e, s = _far_blocks(g, mine, members[b], spline, lo, span,
                                   bo, ww, k0, eta)
                blk[np.ix_(mine - p0, range(3), members[b], range(3))] = e
                if scalar:
                    m0[np.ix_(mine, members[b])] = s
        sl = slice(bounds[p0], bounds[p1])
        blk[p[sl] - p0, :, q[sl], :] = near_e[sl]
        if scalar:
            m0[p[sl], q[sl]] = near_s[sl]
        cols = (blk[:, :, rwg.tri_p, rwg.loc_p]
                - blk[:, :, rwg.tri_m, rwg.loc_m])              # (P, 3, n)
        for pl in range(p1 - p0):
            for i in range(3):
                for slot in range(rwg.slots):
                    m = rwg.tri_fun[p0 + pl, i, slot]
                    if m >= 0:
                        z[m] += rwg.tri_sign[p0 + pl, i, slot] * cols[pl, i]
    return (z, m0) if scalar else z


def potential(rwg, kernel, m0, coef, eta=ETA0):
    """The scalar potential of a solution on every triangle, in volts:
    its mean over the triangle, from the ``m0`` of :func:`assemble`.
    Against a ground plane of the stack this is the voltage of the metal
    there."""
    out = np.zeros(rwg.mesh.nt, dtype=np.complex128)        # A div J
    np.add.at(out, rwg.tri_p, rwg.length * coef)
    np.add.at(out, rwg.tri_m, -rwg.length * coef)
    return (1j * eta / kernel.k0) * (m0 @ out)
