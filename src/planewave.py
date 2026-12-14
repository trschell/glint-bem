# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Plane-wave (diagonal) translation of the Helmholtz kernel: the core of
the MLFMM, at a single level.

Time convention ``exp(+j w t)``, ``G(R) = exp(-jkR) / (4 pi R)``. Take a
source point ``r'`` near a centre ``c_s`` and a field point ``r`` near
``c_o``, with ``X = c_o - c_s`` and ``d = (r - c_o) - (r' - c_s)``. For
``|d| < |X|``

    G(r - r') = Int exp(-jk khat.(r - c_o)) T_L(khat) exp(+jk khat.(r' - c_s)) d2khat

    T_L(khat) = -jk / (16 pi^2) * sum_{l=0}^{L} (-j)^l (2l + 1) h_l^(2)(k|X|) P_l(khat . Xhat)

exactly as ``L`` goes to infinity, the integral being over the unit
sphere. The three factors are what the method stores and moves: the
source group's radiation pattern, the translator between the two centres,
and the field group's receiving pattern.

For RWG functions the patterns are vectors,

    S_n(khat) = Int f_n(r') exp(+jk khat.(r' - c)) dS'

the receiving pattern of a function is the conjugate of its radiation
pattern about the same centre, and the EFIE's two potentials collapse to
the transverse part of the pattern:

    Z^E_mn = j k eta Int T_L(khat) conj(S_m) . (I - khat khat) . S_n d2khat

The MFIE needs nothing new in between. The magnetic field of a
radiation pattern is ``-jk khat x S_n``, and testing ``n x H`` with
``f_m`` is testing ``H`` with ``f_m x n``, so with ``U_m`` the pattern of
the turned function ``f_m x n``

    Z^M_mn = j k Int T_L(khat) conj(U_m) . (khat x S_n) d2khat     (far pairs)

and a CFIE row ``w Z^E + (1 - w) eta Z^M`` is the EFIE formula with one
combined receiving pattern (:func:`cfie_receive`). Aggregation,
translation and disaggregation are those of the EFIE; only the leaf
receiving patterns differ, and only for functions on closed pieces.

Between levels a pattern is resampled, not recomputed. A group's
pattern about its parent's centre is its own pattern times
``exp(+jk khat.(c - c_parent))`` (:func:`shift`), and that product needs
the parent's finer rule, so the pattern is interpolated first
(:func:`interpolation`); on the way down the transposes of the same two
steps are used. The theta and phi components of a band-limited vector
pattern are smooth and periodic in the two angles once the sphere is
continued through its poles, where both unit vectors, and so both
components, change sign.

Two things limit the accuracy. The sum is truncated: ``L`` near
``k d_max`` plus an excess that buys digits (:func:`truncation`). And
``h_l(k|X|)`` grows without bound once ``l`` passes ``k|X|``, so for
boxes small against the wavelength a large ``L`` amplifies rounding
instead of adding digits (the low-frequency breakdown).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legval
from scipy import sparse
from scipy import special as sp

import quadrature as quad
from dense import ETA0

_POW = np.array([1.0, -1j, -1.0, 1j])          # (-j)^l


def truncation(kd, digits=3.0):
    """Truncation order for groups of diameter ``d``: the excess-bandwidth
    rule ``kd + 1.8 digits^(2/3) (kd)^(1/3)``, rounded up."""
    return int(np.ceil(kd + 1.8 * digits ** (2.0 / 3.0) * kd ** (1.0 / 3.0)))


class Sphere(object):
    """Quadrature on the unit sphere for truncation order ``L``:
    ``L + 1`` Gauss-Legendre nodes in ``cos(theta)`` and ``2L + 2``
    equispaced in ``phi``, exact for spherical harmonics to degree
    ``2L + 1``.

    Attributes: ``khat (K, 3)``, ``w (K,)`` summing to ``4 pi``,
    ``theta_hat``, ``phi_hat (K, 3)``, ``shape = (L + 1, 2L + 2)``; the
    samples run over theta first, and ``mu``, ``wmu``, ``phi`` are the
    one-dimensional nodes (``mu = cos(theta)``, ascending) and weights.
    """

    def __init__(self, order):
        self.order = int(order)
        nth, nph = self.order + 1, 2 * self.order + 2
        mu, wmu = leggauss(nth)
        phi = 2.0 * np.pi * np.arange(nph) / nph
        ct, ph = np.meshgrid(mu, phi, indexing='ij')
        ct, ph = ct.ravel(), ph.ravel()
        st = np.sqrt(1.0 - ct * ct)
        cp, spn = np.cos(ph), np.sin(ph)
        self.shape = (nth, nph)
        self.mu, self.wmu, self.phi = mu, wmu, phi
        self.khat = np.stack([st * cp, st * spn, ct], axis=1)
        self.theta_hat = np.stack([ct * cp, ct * spn, -st], axis=1)
        self.phi_hat = np.stack([-spn, cp, np.zeros_like(ct)], axis=1)
        self.w = np.repeat(wmu, nph) * (2.0 * np.pi / nph)

    def __len__(self):
        return len(self.w)


def translator(k, x, khat, order):
    """``T_L(khat)`` for the centre-to-centre vector ``x = c_o - c_s``."""
    x = np.asarray(x, dtype=np.float64)
    r = np.linalg.norm(x)
    ell = np.arange(order + 1)
    h = sp.spherical_jn(ell, k * r) - 1j * sp.spherical_yn(ell, k * r)
    c = _POW[ell % 4] * (2 * ell + 1) * h
    return -1j * k / (16.0 * np.pi ** 2) * legval(khat @ (x / r), c)


def point_patterns(k, khat, points, centre, sign=1.0):
    """``exp(sign * jk khat . (points - centre))``, shape ``(npts, K)``."""
    return np.exp(sign * 1j * k * ((points - centre) @ khat.T))


def rwg_patterns(rwg, k, sphere, idx, centre, degree=5, turned=False):
    """Transverse radiation patterns of the RWG functions ``idx`` about
    ``centre``: ``(len(idx), K, 2)``, the theta and phi components of
    ``S_n(khat)``. The radial component never enters the EFIE.

    ``centre`` is one point, or one for each function (``(len(idx), 3)``).
    ``turned=True`` gives the pattern ``U_n`` of ``f_n x n`` instead, the
    function turned a quarter turn in its own triangles, which is what
    the MFIE receives with."""
    mesh = rwg.mesh
    idx = np.asarray(idx, dtype=np.int64)
    centre = np.asarray(centre, dtype=np.float64)
    if centre.ndim == 2:
        centre = centre[:, None, :]
    bq, wq = quad.symmetric(degree)
    out = np.zeros((len(idx), len(sphere), 2), dtype=np.complex128)
    basis = np.stack([sphere.theta_hat, sphere.phi_hat], axis=2)   # (K, 3, 2)
    for tri, loc, sgn in ((rwg.tri_p[idx], rwg.loc_p[idx], 0.5),
                          (rwg.tri_m[idx], rwg.loc_m[idx], -0.5)):
        tv = mesh.tv[tri]                                   # (n, 3, 3)
        pts = np.einsum('ab,nbk->nak', bq, tv)              # (n, nq, 3)
        arm = pts - tv[np.arange(len(idx)), loc][:, None, :]
        if turned:
            arm = np.cross(arm, mesh.normal[tri][:, None, :])
        phase = np.exp(1j * k * ((pts - centre) @ sphere.khat.T))  # (n, nq, K)
        # sum over the rule's points as one matrix product for each function
        vec = (arm * wq[:, None]).transpose(0, 2, 1) @ phase       # (n, 3, K)
        amp = (sgn * rwg.length[idx])[:, None]
        for t in range(2):
            out[:, :, t] += amp * np.einsum('ncK,Kc->nK', vec,
                                            basis[:, :, t])
    return out


def shift(k, sphere, d):
    """``exp(+jk khat.d)``: multiplies a radiation pattern about ``c`` into
    the pattern about ``c - d`` (``d`` from the new centre to the old)."""
    return np.exp(1j * k * (sphere.khat @ np.asarray(d, dtype=np.float64)))


def _polynomial(xs, ws, xd):
    """Polynomial interpolation from the Gauss-Legendre nodes ``xs``
    (weights ``ws``) to the points ``xd``, in barycentric form."""
    lam = (-1.0) ** np.arange(len(xs)) * np.sqrt((1.0 - xs * xs) * ws)
    d = xd[:, None] - xs[None, :]
    hit = d == 0.0
    d[hit] = 1.0
    m = lam[None, :] / d
    m /= m.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    m[rows] = hit[rows]
    return m


def _stencil(nodes, x, p):
    """The ``p`` consecutive ``nodes`` (ascending) around each ``x`` and
    their Lagrange weights: ``(first index, weights (len(x), p))``."""
    first = np.clip(np.searchsorted(nodes, x) - p // 2, 0, len(nodes) - p)
    xn = nodes[first[:, None] + np.arange(p)[None, :]]
    w = np.ones_like(xn)
    for a in range(p):
        for b in range(p):
            if a != b:
                w[:, a] *= (x - xn[:, b]) / (xn[:, a] - xn[:, b])
    return first, w


def interpolation(src, dst, points=None):
    """The matrix that resamples a transverse pattern from the rule
    ``src`` to the rule ``dst``: real, ``(len(dst), len(src))``, the same
    for the theta and the phi component. Its transpose takes a field
    sampled on ``dst`` back down (anterpolation).

    ``points=None`` is exact for a vector pattern whose Cartesian
    components are band-limited to degree ``src.order - 1``. In phi it is
    trigonometric interpolation (an FFT, in a fast code). In theta, the
    azimuthal mode ``m`` of a transverse component is a polynomial in
    ``cos(theta)`` for odd ``m`` and ``sin(theta)`` times one for even
    ``m``, the reverse of a scalar, so each parity is polynomial
    interpolation between the Gauss-Legendre nodes. Dense.

    ``points=p`` is local Lagrange interpolation on ``p x p`` samples in
    the two angles, continued through the poles with the sign change.
    Sparse, ``p*p`` entries a row; its accuracy depends on how far the
    pattern is oversampled by ``src``.
    """
    (ts, ns), (td, nd) = src.shape, dst.shape
    if points is None:
        half = min(ns, nd) // 2
        m = np.arange(-half, half + 1)
        c = np.ones(len(m))
        c[0] = c[-1] = 0.5                      # the Nyquist mode, split
        dphi = dst.phi[:, None] - src.phi[None, :]
        az = [np.einsum('m,mds->ds', c[m % 2 == par],
                        np.cos(m[m % 2 == par][:, None, None] * dphi)) / ns
              for par in (0, 1)]
        poly = _polynomial(src.mu, src.wmu, dst.mu)
        sin_s = np.sqrt(1.0 - src.mu ** 2)
        sin_d = np.sqrt(1.0 - dst.mu ** 2)
        return (np.kron(sin_d[:, None] * poly / sin_s[None, :], az[0])
                + np.kron(poly, az[1]))
    p = int(points)
    if p < 2 or p > min(ts, ns // 2):
        raise ValueError('%d interpolation points do not fit the rule' % p)
    # theta: the nodes and their images through both poles, where the
    # sample comes from phi + pi and changes sign
    th = np.arccos(src.mu)
    ext = np.concatenate([-th, th, 2.0 * np.pi - th])
    row = np.tile(np.arange(ts), 3)
    image = np.repeat([True, False, True], ts)
    order = np.argsort(ext)
    ext, row, image = ext[order], row[order], image[order]
    first_t, w_t = _stencil(ext, np.arccos(dst.mu), p)             # (td, p)
    it = first_t[:, None] + np.arange(p)[None, :]
    # phi: periodic
    nodes = 2.0 * np.pi * np.arange(-p, ns + p) / ns
    first_p, w_p = _stencil(nodes, dst.phi, p)                     # (nd, p)
    jp = first_p[:, None] + np.arange(p)[None, :] - p
    cols = (row[it][:, None, :, None] * ns
            + (jp[None, :, None, :]
               + np.where(image[it], ns // 2, 0)[:, None, :, None]) % ns)
    vals = (np.where(image[it], -1.0, 1.0) * w_t)[:, None, :, None] \
        * w_p[None, :, None, :]
    rows = np.broadcast_to(
        (np.arange(td)[:, None] * nd + np.arange(nd)[None, :])[:, :, None, None],
        cols.shape)
    return sparse.csr_matrix((vals.ravel(), (rows.ravel(), cols.ravel())),
                             shape=(td * nd, ts * ns))


def cfie_receive(pat, turned, weight):
    """The pattern a CFIE row receives with: used as ``pat_obs`` in
    :func:`efie_block` it gives ``w Z^E + (1 - w) eta Z^M``.

    ``pat`` and ``turned`` are the two kinds of :func:`rwg_patterns` of
    the same functions and ``weight`` is ``w``, a number or one per
    function (:attr:`formulation.Formulation.weight`: 1 on an EFIE piece,
    where the result is ``pat``)."""
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim == 1:
        w = w[:, None]
    out = np.empty_like(pat)
    out[..., 0] = w * pat[..., 0] + (1.0 - w) * turned[..., 1]
    out[..., 1] = w * pat[..., 1] - (1.0 - w) * turned[..., 0]
    return out


def efie_block(k, sphere, trans, pat_obs, pat_src, eta=ETA0):
    """EFIE interactions between two well-separated groups from their
    patterns and the translator sampled on ``sphere``: ``(n_obs, n_src)``.
    With ``pat_obs`` from :func:`cfie_receive` it is the CFIE block."""
    wt = sphere.w * trans
    return 1j * k * eta * np.einsum('mKt,K,nKt->mn', pat_obs.conj(), wt,
                                    pat_src)
