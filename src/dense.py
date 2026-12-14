# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Dense method-of-moments matrices on RWG functions: EFIE, MFIE, CFIE.

This is the oracle: every later fast or approximate operator is judged
against the matrices built here, so the integration is made accurate
first and cheap second.

Formulation
-----------
Time convention ``exp(+j w t)``; ``G = exp(-jkR) / (4 pi R)``; a perfect
conductor in a medium of wavenumber ``k`` and impedance ``eta``. With
Galerkin testing on the RWG functions ``f_m``,

    EFIE   Z^E I = V^E
           Z^E_mn = j k eta [ <f_m, G f_n> - (1/k^2) <div f_m, G div f_n> ]
           V^E_m  = <f_m, E_inc>

    MFIE   Z^M I = V^M                 (closed surfaces, outward normal n)
           Z^M_mn = (1/2) <f_m, f_n> - <f_m, n x PV Int f_n x grad' G dS'>
           V^M_m  = <f_m, n x H_inc>

    CFIE   alpha * EFIE + (1 - alpha) * eta * MFIE

The MFIE states that the field just inside a closed conductor is zero, so
it holds only on a surface that bounds a volume. On an open sheet there
is no inside, the unknown is the SUM of the currents on the two faces,
and an MFIE row is simply a wrong equation. Which piece of a mesh is
tested with what is therefore a :class:`formulation.Formulation`: the
EFIE everywhere by default, the CFIE on the closed pieces it is asked
for, each row seeing the currents of every piece. Closed makes the CFIE
VALID, not the better choice: on a long thin closed body it damps the
wave travelling along the body, by 0.16 dB a wavelength at lambda/10, and
the EFIE is the one to use (``studies/formulation_choice.py``).

``grad' G = g(R) (r - r')`` with ``g = (1 + jkR) exp(-jkR) / (4 pi R^3)``.
The unknown ``I_n`` is the current density crossing edge ``n`` (A/m).

Integration
-----------
Triangle pairs fall in three classes.

*Far* pairs get a product of two symmetric rules of degree ``Rules.far``.

*Near* pairs -- touching, or with centroids closer than
``Rules.near_factor`` times the sum of their radii -- get singularity
extraction. The odd powers of ``R`` in the kernels,

    exp(-jkR)/R  = 1/R - k^2 R/2 + k^4 R^3/24      + smooth
    4 pi g(R)    = 1/R^3 + k^2/(2R) - k^4 R/8      + smooth

are integrated over the source triangle in closed form (:mod:`potint`),
and the smooth remainders by a rule of degree ``Rules.inner``. What is
left is the OUTER integral of a function that is regular but not smooth
where the two triangles meet, so its rule depends on how they touch
(:mod:`quadrature`): six corner pieces for a triangle against itself, two
beside a shared edge, one at a shared vertex, each of size
``Rules.touch``; and a symmetric rule of degree ``Rules.near`` when they
do not touch at all.

The MFIE principal value is the same closed forms: for a triangle against
itself the integrand vanishes identically (the field of an in-plane
current is normal to the plane, and ``n x`` that is zero), and the solid
angle term ``omega`` of :mod:`potint` is zero in the plane, so no
separate limit has to be taken.

Cost: the far pass is ``O(nt^2)`` kernel evaluations, vectorised over
blocks of test triangles and run on a thread pool; the matrix is
``16 n^2`` bytes.
"""
import math
import os
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg as sla
from scipy.spatial import cKDTree

import backend
import kernels
import potint
import quadrature as quad
from formulation import ALPHA, Formulation

ETA0 = 376.730313668           # ohm, impedance of free space
C0 = 299792458.0               # m/s
_FOURPI = 4.0 * math.pi


class Rules(object):
    """Quadrature settings; the defaults are the measured reference set.

    far : degree of the symmetric rule on both triangles of a far pair.
    near : degree of the outer symmetric rule for a near pair that does
        not touch.
    inner : degree of the inner rule for the smooth kernel remainders.
    touch : points per direction of the corner rules for touching pairs.
    touch_q : grading exponent of those rules.
    near_factor : a pair is near when its centroid distance is below this
        times the sum of the two triangle radii. Must be >= 1 so that
        every touching pair is near.
    """

    def __init__(self, far=5, near=8, inner=8, touch=10, touch_q=3,
                 near_factor=2.0):
        if near_factor < 1.0:
            raise ValueError('near_factor must be >= 1')
        self.far, self.near, self.inner = int(far), int(near), int(inner)
        self.touch, self.touch_q = int(touch), int(touch_q)
        self.near_factor = float(near_factor)

    def __repr__(self):
        return ('Rules(far=%d, near=%d, inner=%d, touch=%d, touch_q=%d, '
                'near_factor=%g)' % (self.far, self.near, self.inner,
                                     self.touch, self.touch_q,
                                     self.near_factor))


# ---------------------------------------------------------------------------
# smooth kernel remainders
# ---------------------------------------------------------------------------
# Below kR = _X_SERIES the remainders are summed as power series; above
# it the direct forms are used. The direct forms lose eps/kR (EFIE) and
# eps/(kR)^3 (MFIE) to cancellation, 4e-15 and 2e-12 at the switch, and the
# series truncated as below are exact to rounding there.
_X_SERIES = 0.05


def _coeffs(terms):
    """Dense coefficient array from {power: coefficient}."""
    c = np.zeros(max(terms) + 1, dtype=np.complex128)
    for power, val in terms.items():
        c[power] = val
    return c


# exp(-jx)/x - 1/x + x/2 - x^3/24 = sum over n >= 1, n not 2 or 4, of
# (-j)^n x^(n-1) / n!
_C_EFIE = _coeffs({n - 1: (-1j) ** n / math.factorial(n)
                   for n in range(1, 11) if n not in (2, 4)})
# [(1+jx) exp(-jx) - 1 - x^2/2 + x^4/8] / x^3 = sum over n >= 3, n not 4,
# of (-j)^n (1-n) x^(n-3) / n!
_C_MFIE = _coeffs({n - 3: (-1j) ** n * (1 - n) / math.factorial(n)
                   for n in range(3, 13) if n != 4})


def _horner(c, x):
    xp = backend.array_module(x)
    out = xp.full(x.shape, c[-1], dtype=xp.complex128)
    for a in c[-2::-1]:
        out = out * x + a
    return out


def efie_smooth(R, k):
    """``exp(-jkR)/R - 1/R + k^2 R/2 - k^4 R^3/24``, finite at ``R = 0``."""
    xp = backend.array_module(R)
    x = k * xp.asarray(R, dtype=xp.float64)
    small = x < _X_SERIES
    xs = xp.where(small, 1.0, x)
    out = k * (xp.expm1(-1j * xs) / xs + 0.5 * xs - xs ** 3 / 24.0)
    if small.any():
        out[small] = k * _horner(_C_EFIE, x[small])
    return out


def mfie_smooth(R, k):
    """``4 pi g(R) - 1/R^3 - k^2/(2R) + k^4 R/8``, finite at ``R = 0``."""
    xp = backend.array_module(R)
    x = k * xp.asarray(R, dtype=xp.float64)
    small = x < _X_SERIES
    xs = xp.where(small, 1.0, x)
    out = k ** 3 * ((1.0 + 1j * xs) * xp.exp(-1j * xs) - 1.0
                    - 0.5 * xs * xs + xs ** 4 / 8.0) / xs ** 3
    if small.any():
        out[small] = k ** 3 * _horner(_C_MFIE, x[small])
    return out


# ---------------------------------------------------------------------------
# geometry shared by the passes
# ---------------------------------------------------------------------------
class _Geom(object):
    def __init__(self, rwg):
        m = rwg.mesh
        self.nt = m.nt
        self.tv = m.tv                                  # (nt, 3, 3)
        self.c = m.centroid
        self.area = m.area
        self.n = m.normal
        self.u = m.tv - m.centroid[:, None, :]          # vertices about c
        self.len = rwg.tri_len                          # (nt, 3)
        self.t = m.t
        self.radius = m.radius


def near_pairs(mesh, factor):
    """Ordered near pairs ``(p, q)`` and how they touch.

    Returns ``p, q, kind, loc``: ``kind`` is the number of shared vertices
    (3 = the same triangle, 2 = a shared edge, 1 = a shared vertex, 0 =
    close but apart); ``loc`` is, in triangle ``p``, the local vertex
    OPPOSITE the shared edge (kind 2) or the shared local vertex (kind 1),
    and -1 otherwise. Sorted by ``p``.

    Touching is read from shared vertex INDICES. Two triangles that meet
    geometrically at unmerged duplicate vertices count as close but apart,
    and get the ordinary near rule, which is less accurate on them.
    """
    nt = mesh.nt
    tree = cKDTree(mesh.centroid)
    cand = tree.query_pairs(2.0 * factor * mesh.radius.max(),
                            output_type='ndarray')
    a, b = cand[:, 0], cand[:, 1]
    d = np.linalg.norm(mesh.centroid[a] - mesh.centroid[b], axis=1)
    keep = d < factor * (mesh.radius[a] + mesh.radius[b])
    a, b = a[keep], b[keep]
    eq = mesh.t[a][:, :, None] == mesh.t[b][:, None, :]     # (M, 3, 3)
    kind = eq.sum(axis=(1, 2))
    sh_a, sh_b = eq.any(axis=2), eq.any(axis=1)             # (M, 3)

    def local(shared, kind):
        loc = -np.ones(len(kind), dtype=np.int64)
        e = kind == 2
        loc[e] = np.argmin(shared[e], axis=1)
        v = kind == 1
        loc[v] = np.argmax(shared[v], axis=1)
        return loc

    me = np.arange(nt)
    p = np.concatenate([a, b, me])
    q = np.concatenate([b, a, me])
    kk = np.concatenate([kind, kind, np.full(nt, 3)])
    loc = np.concatenate([local(sh_a, kind), local(sh_b, kind),
                          -np.ones(nt, dtype=np.int64)])
    order = np.lexsort((q, p))
    return p[order], q[order], kk[order], loc[order]


# ---------------------------------------------------------------------------
# near pass: singularity extraction
# ---------------------------------------------------------------------------
def _near_group(g, pp, qq, bary, w, k, eta, rules, want_e, want_m, is_self):
    """3x3 EFIE and MFIE blocks of a set of near pairs sharing one outer rule.

    Returns ``(E, M)``, each ``(npairs, 3, 3)`` indexed ``[pair, i, j]``
    with ``i`` the local edge of the test triangle ``p`` and ``j`` that of
    the source triangle ``q``; signs of the RWG halves are NOT applied.
    """
    xp = backend.array_module(g.tv)
    bary, w = xp.asarray(bary), xp.asarray(w)
    tp, tq = g.tv[pp], g.tv[qq]
    cq = g.c[qq]
    r = xp.einsum('ab,mbk->mak', bary, tp)                  # (M, Na, 3)
    x = r - g.c[pp][:, None, :]
    pi = potint.integrals(r, tq[:, None, :, :], kmax=3)
    inv_aq = 1.0 / g.area[qq][:, None]                      # (M, 1)
    bi, wi = (xp.asarray(a) for a in quad.symmetric(rules.inner))
    yb = xp.einsum('ab,mbk->mak', bi, tq) - cq[:, None, :]  # (M, Nb, 3)
    xq = r - cq[:, None, :]                                 # r - c_q
    dvec = xq[:, :, None, :] - yb[:, None, :, :]
    R = xp.sqrt(xp.einsum('mabk,mabk->mab', dvec, dvec))    # (M, Na, Nb)
    del dvec
    rc = pi.rho - cq[:, None, :]
    k2, k4 = k * k, k ** 4
    ll = g.len[pp][:, :, None] * g.len[qq][:, None, :]      # (M, 3, 3)
    up, uq = g.u[pp], g.u[qq]
    out_e = out_m = None

    if want_e:
        sw = efie_smooth(R, k) * wi
        g0 = ((pi.S[-1] - 0.5 * k2 * pi.S[1] + k4 / 24.0 * pi.S[3]) * inv_aq
              + sw.sum(axis=-1)) / _FOURPI                  # (M, Na)
        yy = (pi.V[-1] - 0.5 * k2 * pi.V[1] + k4 / 24.0 * pi.V[3]
              + rc * (pi.S[-1] - 0.5 * k2 * pi.S[1]
                      + k4 / 24.0 * pi.S[3])[..., None])
        gy = (yy * inv_aq[..., None]
              + xp.einsum('mab,mbk->mak', sw, yb)) / _FOURPI  # (M, Na, 3)
        m0 = g0 @ w
        mx = xp.einsum('a,ma,mak->mk', w, g0, x)
        my = xp.einsum('a,mak->mk', w, gy)
        mxy = xp.einsum('a,mak,mak->m', w, x, gy)
        a = (mxy[:, None, None]
             - xp.einsum('mk,mjk->mj', mx, uq)[:, None, :]
             - xp.einsum('mik,mk->mi', up, my)[:, :, None]
             + xp.einsum('mik,mjk->mij', up, uq) * m0[:, None, None])
        out_e = ll * (0.25j * k * eta * a
                      - (1j * eta / k) * m0[:, None, None])

    if want_m:
        c = xp.zeros((len(pp), 3, 3), dtype=xp.complex128)
        if not is_self:
            smw = mfie_smooth(R, k) * wi
            s0 = smw.sum(axis=-1)                           # (M, Na)
            sy = xp.einsum('mab,mbk->mak', smw, yb)         # (M, Na, 3)
            nq = g.n[qq][:, None, :]
            n_p = g.n[pp][:, None, :]
            tvec = [xp.cross(r - tp[:, i][:, None, :], n_p)
                    for i in range(3)]
            for j in range(3):
                vj = tq[:, j][:, None, :]
                rv = r - vj                                 # r - v_qj
                rhov = pi.rho - vj
                wreg = ((0.5 * k2 * (pi.V[-1] + rhov * pi.S[-1][..., None])
                         - k4 / 8.0 * (pi.V[1] + rhov * pi.S[1][..., None]))
                        * inv_aq[..., None]
                        + sy - uq[:, j][:, None, :] * s0[..., None])
                h = (xp.cross(wreg, rv)
                     + (pi.omega[..., None] * xp.cross(rhov, nq)
                        - xp.cross(pi.gs, rv)) * inv_aq[..., None])
                for i in range(3):
                    c[:, i, j] = xp.einsum('a,mak,mak->m', w, tvec[i], h)
            c /= _FOURPI
        out_m = -0.25 * ll * c
    return out_e, out_m


def _near_pass(g, mesh, k, eta, rules, want_e, want_m, pool=None,
               budget=1_500_000, only=None, stream=None, kern=None):
    """Blocks of every near pair. Returns ``(p, q, E, M)`` sorted by p.
    ``only``: a mask over triangles; pairs whose test triangle ``p`` is
    not in it are left out. In place of NumPy on the host's thread pool
    they are computed on a device through ``stream``, a
    :class:`Streamer`, or by the compiled kernels with ``kern``, the
    pair ``(library, kernels.Geometry)``."""
    p, q, kind, loc = near_pairs(mesh, rules.near_factor)
    if only is not None:
        keep = only[p]
        p, q, kind, loc = p[keep], q[keep], kind[keep], loc[keep]
    n = rules.touch
    npair = len(p)
    e_all = np.zeros((npair, 3, 3), np.complex128) if want_e else None
    m_all = np.zeros((npair, 3, 3), np.complex128) if want_m else None
    groups = [(np.flatnonzero(kind == 3),
               quad.self_rule(n, n, rules.touch_q, rules.touch_q), True),
              (np.flatnonzero(kind == 0), quad.symmetric(rules.near), False)]
    for i in range(3):
        groups.append((np.flatnonzero((kind == 2) & (loc == i)),
                       quad.edge_rule(i, n, n, rules.touch_q, rules.touch_q),
                       False))
        groups.append((np.flatnonzero((kind == 1) & (loc == i)),
                       quad.vertex_rule(i, n, n, rules.touch_q), False))
    if stream is not None or kern is not None:
        inner = quad.symmetric(rules.inner)
        for idx, (bary, w), is_self in groups:
            if not len(idx):
                continue
            if stream is not None:
                e, m = stream.near_group(p[idx], q[idx], bary, w, k, eta,
                                         rules, want_e, want_m, is_self)
            else:
                e, m = kernels.near(kern[0], kern[1], p[idx], q[idx], bary, w,
                                    inner[0], inner[1], k, eta, want_e,
                                    want_m, is_self)
            if want_e:
                e_all[idx] = e
            if want_m:
                m_all[idx] = m
        return p, q, e_all, m_all
    nb = len(quad.symmetric(rules.inner)[1])
    tasks = []
    for idx, (bary, w), is_self in groups:
        step = max(1, budget // (len(w) * nb))
        for s in range(0, len(idx), step):
            tasks.append((idx[s:s + step], bary, w, is_self))

    def work(task):
        sl, bary, w, is_self = task
        e, m = _near_group(g, p[sl], q[sl], bary, w, k, eta, rules,
                           want_e, want_m, is_self)
        # each task owns its own rows of the outputs: no lock needed
        if want_e:
            e_all[sl] = e
        if want_m:
            m_all[sl] = m

    if pool is None:
        for task in tasks:
            work(task)
    else:
        list(pool.map(work, tasks))
    return p, q, e_all, m_all


# ---------------------------------------------------------------------------
# far pass
# ---------------------------------------------------------------------------
def _far_chunk(g, p0, p1, k, eta, bo, wo, y, y2, ww, want_e, want_m):
    """Blocks ``[p, i, q, j]`` of test triangles p0..p1 against all q."""
    tvp = g.tv[p0:p1]
    x = np.einsum('ab,pbk->pak', bo, tvp) - g.c[p0:p1, None, :]   # (P,Na,3)
    big_x = (g.c[p0:p1, None, :] - g.c[None, :, :])[:, None, :, :] \
        + x[:, :, None, :]                                        # (P,Na,nt,3)
    r2 = (np.einsum('paqk,paqk->paq', big_x, big_x)[..., None]
          - 2.0 * np.einsum('paqk,qbk->paqb', big_x, y)
          + y2[None, None, :, :])
    with np.errstate(divide='ignore', invalid='ignore'):
        R = np.sqrt(np.maximum(r2, 0.0))
        gw = np.exp(-1j * k * R) / (_FOURPI * R) * ww[None, :, None, :]
    up, uq = g.u[p0:p1], g.u
    ll = g.len[p0:p1][:, :, None, None] * g.len[None, None, :, :]
    e_blk = m_blk = None
    if want_e:
        g0 = gw.sum(axis=3)                                       # (P,Na,nt)
        m0 = g0.sum(axis=1)                                       # (P,nt)
        mx = np.einsum('paq,pak->pqk', g0, x)
        t = np.einsum('paqb,qbk->paqk', gw, y)
        my = t.sum(axis=1)
        mxy = np.einsum('paqk,pak->pq', t, x)
        a = (mxy[:, None, :, None]
             - np.einsum('pqk,qjk->pqj', mx, uq)[:, None, :, :]
             - np.einsum('pik,pqk->piq', up, my)[:, :, :, None]
             + np.einsum('pik,qjk->piqj', up, uq) * m0[:, None, :, None])
        e_blk = ll * (0.25j * k * eta * a
                      - (1j * eta / k) * m0[:, None, :, None])
    if want_m:
        with np.errstate(divide='ignore', invalid='ignore'):
            gm = gw * (1.0 + 1j * k * R) / r2
        g0m = gm.sum(axis=3)                                      # (P,Na,nt)
        yg = np.einsum('paqb,qbk->paqk', gm, y)                   # (P,Na,nt,3)
        n_p = g.n[p0:p1][:, None, None, :]
        tvec = np.cross(x[:, None, :, :] - up[:, :, None, :], n_p)  # (P,3,Na,3)
        c = np.empty((p1 - p0, 3, g.nt, 3), dtype=np.complex128)
        for j in range(3):
            uj = uq[None, None, :, j, :]
            h = np.cross(yg - g0m[..., None] * uj, big_x - uj)
            c[:, :, :, j] = np.einsum('paqk,piak->piq', h, tvec)
        m_blk = -0.25 * ll * c
    return e_blk, m_blk


def _far_pairs(g, pp, qq, k, eta, bo, ww, want_m=False):
    """EFIE blocks ``[pair, i, j]`` of listed triangle pairs ``(pp, qq)``
    by the product rule: what :func:`_far_chunk` computes for whole rows,
    for the sparse near field of a fast operator and for single rows.
    ``ww`` is the outer product of the rule's weights. With ``want_m``
    the result is ``(E, M)``, the MFIE blocks too (the integral half; the
    Gram half is :func:`gram_entries`)."""
    xp = backend.array_module(g.tv)
    bo, ww = xp.asarray(bo), xp.asarray(ww)
    x = xp.einsum('ab,pbk->pak', bo, g.tv[pp]) - g.c[pp][:, None, :]
    y = xp.einsum('ab,qbk->qak', bo, g.tv[qq]) - g.c[qq][:, None, :]
    big = (g.c[pp] - g.c[qq])[:, None, :] + x                    # (M, Na, 3)
    d = big[:, :, None, :] - y[:, None, :, :]                    # (M,Na,Nb,3)
    r2 = xp.einsum('mabk,mabk->mab', d, d)
    r = xp.sqrt(r2)
    del d
    gw = xp.exp(-1j * k * r) / (4.0 * xp.pi * r) * ww[None, :, :]
    g0 = gw.sum(axis=2)
    m0 = g0.sum(axis=1)
    mx = xp.einsum('ma,mak->mk', g0, x)
    t = xp.einsum('mab,mbk->mak', gw, y)
    my = t.sum(axis=1)
    mxy = xp.einsum('mak,mak->m', t, x)
    up, uq = g.u[pp], g.u[qq]
    a = (mxy[:, None, None]
         - xp.einsum('mk,mjk->mj', mx, uq)[:, None, :]
         - xp.einsum('mik,mk->mi', up, my)[:, :, None]
         + xp.einsum('mik,mjk->mij', up, uq) * m0[:, None, None])
    ll = g.len[pp][:, :, None] * g.len[qq][:, None, :]
    e_blk = ll * (0.25j * k * eta * a - (1j * eta / k) * m0[:, None, None])
    if not want_m:
        return e_blk
    gm = gw * (1.0 + 1j * k * r) / r2                            # (M,Na,Nb)
    g0m = gm.sum(axis=2)
    yg = xp.einsum('mab,mbk->mak', gm, y)                        # (M, Na, 3)
    tvec = xp.cross(x[:, None, :, :] - up[:, :, None, :],
                    g.n[pp][:, None, None, :])                   # (M,3,Na,3)
    c = xp.empty((len(pp), 3, 3), dtype=xp.complex128)
    for j in range(3):
        uj = uq[:, None, j, :]
        h = xp.cross(yg - g0m[..., None] * uj, big - uj)         # (M, Na, 3)
        c[:, :, j] = xp.einsum('mak,miak->mi', h, tvec)
    return e_blk, -0.25 * ll * c


class Streamer(object):
    """The pair integrals on a device, streamed through it.

    :func:`_near_group` and :func:`_far_pairs` run on whatever holds
    their arrays. This hands them a device's, a batch of pairs at a
    time: the geometry of the triangles the batch touches is sent over,
    the blocks are computed there and brought back, and the next batch
    goes in. Nothing of the problem stays on the device, so its memory
    bounds the size of a batch and not the size of the mesh. (Where the
    whole mesh's geometry is under an eighth of the budget it is sent
    once and kept until :meth:`close`, which saves sorting out each
    batch's triangles.)

    ``budget`` is the bytes a batch may take. Batches are sized from
    what a pair was measured to need at its peak (``_NEAR_BYTES``,
    ``_FAR_BYTES``); a batch that still runs the device out of memory is
    halved and tried again, down to a single pair. The results do not
    depend on how the pairs were batched beyond the last digits.

    ``batches``, ``retries`` and ``pairs`` count what was done.
    """
    # Bytes a pair needs at its peak for each (outer point, inner point),
    # without and with the MFIE blocks. Measured 2026-12-11 as the
    # largest batch that fits 512 MB (CuPy 14.1, the default and the
    # oracle's rules, every class of pair): 96 to 109 and 130 to 139 for
    # the near pairs, 91 and 159 for the ordinary ones. A near pair needs
    # a little more for each outer point.
    _NEAR_BYTES = {False: 125, True: 160}
    _NEAR_POINT = 400
    _FAR_BYTES = {False: 105, True: 185}

    _FIELDS = ('tv', 'c', 'area', 'n', 'u', 'len')

    def __init__(self, g, xp, budget):
        self.g, self.xp, self.budget = g, xp, int(budget)
        self.batches = self.retries = self.pairs = 0
        size = sum(getattr(g, f).nbytes for f in self._FIELDS)
        self._whole = None
        self._keep = size <= self.budget // 8
        self._room = self.budget - (size if self._keep else 0)

    def close(self):
        """Give up what is held on the device."""
        self._whole = None

    def _geometry(self, pp, qq):
        """The triangles of a batch on the device, and the batch's pairs
        numbered among them."""
        g, xp = self.g, self.xp
        if self._keep:
            if self._whole is None:
                self._whole = types.SimpleNamespace(
                    **{f: xp.asarray(getattr(g, f)) for f in self._FIELDS})
            return self._whole, xp.asarray(pp), xp.asarray(qq)
        tris = np.unique(np.concatenate([pp, qq]))
        part = types.SimpleNamespace(
            **{f: xp.asarray(getattr(g, f)[tris]) for f in self._FIELDS})
        return (part, xp.asarray(np.searchsorted(tris, pp)),
                xp.asarray(np.searchsorted(tris, qq)))

    def _stream(self, pp, qq, per_pair, work, wanted):
        """``work(geometry, pp, qq)`` over all the pairs in batches of at
        most ``budget / per_pair``; the device arrays it returns come
        back as host arrays ``(pairs, 3, 3)``, None where not wanted."""
        out = [np.empty((len(pp), 3, 3), dtype=np.complex128) if w else None
               for w in wanted]
        step = max(1, self._room // per_pair)
        s = 0
        while s < len(pp):
            sl = slice(s, s + step)
            try:
                part, a, b = self._geometry(pp[sl], qq[sl])
                res = [None if r is None else backend.to_host(r)
                       for r in work(part, a, b)]
            except Exception as exc:
                if not backend.is_oom(exc) or step == 1:
                    raise
                part = a = b = None
                backend.release(self.xp)
                step = max(1, step // 2)
                self.retries += 1
                continue
            for o, r in zip(out, res):
                if o is not None:
                    o[sl] = r
            s += step
            self.batches += 1
        self.pairs += len(pp)
        return out

    def near_group(self, pp, qq, bary, w, k, eta, rules, want_e, want_m,
                   is_self):
        """:func:`_near_group` of the pairs, as host arrays."""
        nb = len(quad.symmetric(rules.inner)[1])
        per_pair = len(w) * (self._NEAR_BYTES[bool(want_m)] * nb
                             + self._NEAR_POINT)
        return self._stream(
            pp, qq, per_pair,
            lambda part, a, b: _near_group(part, a, b, bary, w, k, eta, rules,
                                           want_e, want_m, is_self),
            (want_e, want_m))

    def far_pairs(self, pp, qq, k, eta, bo, ww, want_m=False):
        """:func:`_far_pairs` of the pairs, as host arrays."""
        per_pair = ww.size * self._FAR_BYTES[bool(want_m)]

        def work(part, a, b):
            res = _far_pairs(part, a, b, k, eta, bo, ww, want_m=want_m)
            return res if want_m else (res, None)

        e, m = self._stream(pp, qq, per_pair, work, (True, want_m))
        return (e, m) if want_m else e


def gram_entries(rwg):
    """``G_mn = <f_m, f_n>`` as ``(rows, cols, values)`` with repeats.

    The Gram matrix is sparse -- two functions overlap only on a shared
    triangle -- and repeated ``(row, col)`` entries are to be summed.
    """
    mesh = rwg.mesh
    bq, wq = quad.symmetric(2)                    # exact: degree 2
    pts = np.einsum('ab,nbk->nak', bq, mesh.tv)
    rows, cols, vals = [], [], []
    for i in range(3):
        di = pts - mesh.tv[:, i][:, None, :]
        for j in range(3):
            dj = pts - mesh.tv[:, j][:, None, :]
            both = np.einsum('a,nak,nak->n', wq, di, dj)
            for a in range(rwg.slots):
                # (nt,); 0 where there is no function
                amp_i = rwg.tri_sign[:, i, a] * rwg.tri_len[:, i] / 2.0
                for b in range(rwg.slots):
                    amp_j = rwg.tri_sign[:, j, b] * rwg.tri_len[:, j] / 2.0
                    val = amp_i * amp_j / mesh.area * both
                    ok = ((rwg.tri_fun[:, i, a] >= 0)
                          & (rwg.tri_fun[:, j, b] >= 0))
                    rows.append(rwg.tri_fun[ok, i, a])
                    cols.append(rwg.tri_fun[ok, j, b])
                    vals.append(val[ok])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def gram(rwg):
    """``G_mn = <f_m, f_n>``, dense."""
    out = np.zeros((rwg.n, rwg.n))
    rows, cols, vals = gram_entries(rwg)
    np.add.at(out, (rows, cols), vals)
    return out


def same_basis(choice, rwg, k):
    """Refuse a :class:`formulation.Formulation` made for another basis
    or another wavenumber."""
    if choice.rwg is not rwg:
        raise ValueError('the Formulation was made for another basis')
    if abs(choice.k - k) > 1e-9 * k:
        raise ValueError('the Formulation was made for wavenumber %g, '
                         'not %g' % (choice.k, k))


def row_weights(rwg, weight):
    """What a test triangle's rows are weighted with, from the weights of
    the functions (:attr:`formulation.Formulation.weight`): ``(nt,)``,
    the EFIE's share where every function on the triangle has the same
    one, and -1 where they differ. They differ on a triangle of a CFIE
    piece at a junction, where the function that joins the piece to
    another is an EFIE row; such a triangle's blocks cannot be combined
    before they are shared out to the rows."""
    fun = rwg.tri_fun.reshape(rwg.mesh.nt, -1)
    w = np.asarray(weight, dtype=np.float64)[np.maximum(fun, 0)]
    lo = np.where(fun >= 0, w, np.inf).min(axis=1)
    hi = np.where(fun >= 0, w, -np.inf).max(axis=1)
    return np.where(lo == hi, lo, np.where(lo > hi, 1.0, -1.0))


def assemble(rwg, k, eta=ETA0, formulation='efie', alpha=ALPHA, rules=None,
             workers=None):
    """The dense MoM matrix.

    Parameters
    ----------
    rwg : :class:`surfmesh.RWG`.
    k : wavenumber (rad/m), real and positive.
    eta : wave impedance of the medium.
    formulation : ``'efie'`` (default), ``'cfie'``, ``'mfie'``,
        ``'both'``, or a :class:`formulation.Formulation`.
        A ``Formulation`` says which pieces of the mesh get the CFIE: row
        ``m`` is ``w_m Z_E + (1 - w_m) eta Z_M`` with ``w`` its
        ``weight`` (1 on an EFIE piece), and the right-hand side is
        :func:`combine` with the same ``w``. With no CFIE piece the
        result is the EFIE matrix. ``'cfie'`` is the CFIE on every piece,
        ``Formulation(rwg, k, cfie='all', alpha=alpha)``, and like
        ``'mfie'`` and ``'both'`` it refuses a mesh with an open piece.
        ``'both'`` returns ``(Z_E, Z_M)`` so that several ``alpha`` can
        be formed from one assembly; it and ``'mfie'`` are for studying
        the equations and bypass the warnings a ``Formulation`` gives.
    alpha : CFIE weight on the EFIE, for ``formulation='cfie'`` (a
        ``Formulation`` carries its own). Default: ``formulation.ALPHA``,
        0.8.
    rules : :class:`Rules`; the measured reference set by default.
    workers : threads for the far pass (default: up to 8).
    """
    mesh = rwg.mesh
    k = float(k)
    choice = None
    if isinstance(formulation, Formulation):
        choice = formulation
        same_basis(choice, rwg, k)
    elif formulation == 'cfie':
        choice = Formulation(rwg, k, cfie='all', alpha=alpha, _stack=3)
    elif formulation in ('mfie', 'both'):
        if not np.all(rwg.on_closed):
            raise ValueError(
                "formulation %r needs a closed surface, and %d of the %d "
                "functions are on an open piece of the mesh (%d boundary "
                "edges). The MFIE is not valid there; use the EFIE, or a "
                "Formulation with cfie='closed' for the CFIE on the closed "
                "pieces only."
                % (formulation, int(np.sum(~rwg.on_closed)), rwg.n,
                   rwg.n_boundary))
        if np.any(mesh.inward()):
            raise ValueError('a closed piece has inward normals, which the '
                             'MFIE cannot use; call mesh.orient()')
    elif formulation != 'efie':
        raise ValueError('unknown formulation %r' % (formulation,))
    if choice is not None:
        formulation = 'rows' if np.any(choice.weight != 1.0) else 'efie'
    want_e = formulation != 'mfie'
    want_m = formulation != 'efie'
    rules = Rules() if rules is None else rules
    g = _Geom(rwg)
    nt, n = g.nt, rwg.n

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        near_p, near_q, near_e, near_m = _near_pass(
            g, mesh, k, eta, rules, want_e, want_m, pool)
        bo, wo = quad.symmetric(rules.far)
        y = np.einsum('ab,qbk->qak', bo, g.tv) - g.c[:, None, :]  # (nt,Nb,3)
        y2 = np.einsum('qbk,qbk->qb', y, y)
        ww = np.outer(wo, wo)

        # CFIE rows are accumulated straight into ONE matrix: at the
        # oracle's largest sizes a second and third n x n array would not
        # fit. The weight is each testing function's own: at a junction
        # one triangle can have a CFIE row and an EFIE row. The MFIE
        # block of a triangle with EFIE rows only is still built and not
        # used: wasteful, and of no consequence in the oracle.
        cfie = formulation == 'rows'
        w_e = choice.weight if cfie else None
        w_m = (1.0 - choice.weight) * eta if cfie else None
        zc = np.zeros((n, n), dtype=np.complex128) if cfie else None
        ze = (np.zeros((n, n), dtype=np.complex128)
              if want_e and not cfie else None)
        zm = (np.zeros((n, n), dtype=np.complex128)
              if want_m and not cfie else None)
        lock = threading.Lock()
        step = max(1, 2_000_000 // (len(wo) ** 2 * nt))
        starts = list(range(0, nt, step))
        bounds = np.searchsorted(near_p, np.arange(nt + 1))

        def work(p0):
            p1 = min(p0 + step, nt)
            e_blk, m_blk = _far_chunk(g, p0, p1, k, eta, bo, wo, y, y2, ww,
                                      want_e, want_m)
            sl = slice(bounds[p0], bounds[p1])
            rows_p, cols_q = near_p[sl] - p0, near_q[sl]
            if want_e:
                e_blk[rows_p, :, cols_q, :] = near_e[sl]
            if want_m:
                m_blk[rows_p, :, cols_q, :] = near_m[sl]
            # columns: + half minus - half of every basis function
            re = rm = None
            if want_e:
                re = (e_blk[:, :, rwg.tri_p, rwg.loc_p]
                      - e_blk[:, :, rwg.tri_m, rwg.loc_m])        # (P,3,n)
            if want_m:
                rm = (m_blk[:, :, rwg.tri_p, rwg.loc_p]
                      - m_blk[:, :, rwg.tri_m, rwg.loc_m])
            del e_blk, m_blk
            # two test triangles share each row, possibly in two threads
            with lock:
                for pl in range(p1 - p0):
                    for i in range(3):
                        for a in range(rwg.slots):
                            m = rwg.tri_fun[p0 + pl, i, a]
                            if m < 0:
                                continue
                            sg = rwg.tri_sign[p0 + pl, i, a]
                            if not cfie:
                                if ze is not None:
                                    ze[m] += sg * re[pl, i]
                                if zm is not None:
                                    zm[m] += sg * rm[pl, i]
                            elif w_m[m] == 0.0:
                                zc[m] += sg * re[pl, i]
                            else:
                                zc[m] += ((sg * w_e[m]) * re[pl, i]
                                          + (sg * w_m[m]) * rm[pl, i])

        if pool is None:
            for p0 in starts:
                work(p0)
        else:
            list(pool.map(work, starts))
    finally:
        if pool is not None:
            pool.shutdown()

    # the identity half of the MFIE, added entry by entry: a dense Gram
    # matrix would be a second n x n array
    if want_m:
        rows, cols, vals = gram_entries(rwg)
        if cfie:
            np.add.at(zc, (rows, cols),
                      (0.5 * (1.0 - choice.weight) * eta)[rows] * vals)
            return zc
        np.add.at(zm, (rows, cols), 0.5 * vals)
    if formulation == 'efie':
        return ze
    if formulation == 'mfie':
        return zm
    return ze, zm


def rows(rwg, k, which, eta=ETA0, rules=None, workers=None,
         formulation=None):
    """Rows ``which`` of the matrix, ``(len(which), n)``: the entries
    :func:`assemble` would put there, at a cost linear in the size of the
    mesh for each row. For checking a fast operator on a mesh whose full
    matrix does not fit. The EFIE's rows, or with ``formulation`` (a
    :class:`formulation.Formulation`) the rows of its matrix.
    """
    rules = Rules() if rules is None else rules
    mesh = rwg.mesh
    k = float(k)
    g = _Geom(rwg)
    nt = g.nt
    w_fun = np.ones(rwg.n)
    if formulation is not None:
        same_basis(formulation, rwg, k)
        w_fun = formulation.weight
    cfie = bool(np.any(w_fun != 1.0))
    needs_m = row_weights(rwg, w_fun) != 1.0     # a CFIE row tests here
    which = np.asarray(which, dtype=np.int64)
    slot = -np.ones(rwg.n, dtype=np.int64)
    slot[which] = np.arange(len(which))
    tris = np.unique(np.concatenate([rwg.tri_p[which], rwg.tri_m[which]]))
    only = np.zeros(nt, dtype=bool)
    only[tris] = True
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    bo, wo = quad.symmetric(rules.far)
    ww = np.outer(wo, wo)
    everyone = np.arange(nt)
    out = np.zeros((len(which), rwg.n), dtype=np.complex128)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        near_p, near_q, near_e, near_m = _near_pass(
            g, mesh, k, eta, rules, True, cfie, pool, only=only)
        bounds = np.searchsorted(near_p, np.arange(nt + 1))

        def work(p):
            mixed = needs_m[p]
            with np.errstate(divide='ignore', invalid='ignore'):
                blk = _far_pairs(g, np.full(nt, p), everyone, k, eta, bo, ww,
                                 want_m=mixed)
            sl = slice(bounds[p], bounds[p + 1])
            m_blk = None
            if mixed:
                blk, m_blk = blk
                m_blk[near_q[sl]] = near_m[sl]
            blk[near_q[sl]] = near_e[sl]
            res = []
            for i in range(3):
                for a in range(rwg.slots):
                    m = rwg.tri_fun[p, i, a]
                    if m < 0 or slot[m] < 0:
                        continue
                    val = (blk[rwg.tri_p, i, rwg.loc_p]
                           - blk[rwg.tri_m, i, rwg.loc_m])
                    if w_fun[m] != 1.0:
                        val = (w_fun[m] * val + (1.0 - w_fun[m]) * eta
                               * (m_blk[rwg.tri_p, i, rwg.loc_p]
                                  - m_blk[rwg.tri_m, i, rwg.loc_m]))
                    res.append((slot[m], rwg.tri_sign[p, i, a] * val))
            return res

        for res in pool.map(work, tris):
            for r, val in res:
                out[r] += val
    if cfie:                               # the identity half of the MFIE
        gr, gc, gv = gram_entries(rwg)
        sel = slot[gr] >= 0
        gr, gc, gv = gr[sel], gc[sel], gv[sel]
        np.add.at(out, (slot[gr], gc),
                  0.5 * (1.0 - formulation.weight[gr]) * eta * gv)
    return out


def combine(v_e, v_m, alpha=ALPHA, eta=ETA0):
    """The CFIE combination of an EFIE and an MFIE quantity.

    ``alpha`` is a number (default ``formulation.ALPHA``, 0.8), or one
    weight per row (:attr:`formulation.Formulation.weight`).
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim == 1 and np.ndim(v_e) == 2:
        alpha = alpha[:, None]
    return alpha * v_e + (1.0 - alpha) * eta * v_m


def factor(z):
    """LU-factor a matrix from :func:`assemble`, IN PLACE (``z`` is lost).

    LAPACK wants column order and :func:`assemble` fills row order, so
    ``scipy.linalg.lu_factor(z, overwrite_a=True)`` silently copies the
    whole matrix first: 14 GB at 30 720 unknowns. The transpose of a
    row-ordered array IS column-ordered, so the transpose is factored
    instead, without a copy, and :func:`solve` asks for the transposed
    solve.
    """
    return sla.lu_factor(z.T, overwrite_a=True, check_finite=False)


def solve(lu, v):
    """Solve ``Z x = v`` with the result of :func:`factor`."""
    return sla.lu_solve(lu, v, trans=1, check_finite=False)
