# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Mie series for a perfectly conducting sphere: the analytic reference.

Notation of Bohren and Huffman. With size parameter ``x = k a`` and the
Riccati-Bessel functions ``psi_n(x) = x j_n(x)`` and
``xi_n(x) = x h_n^(1)(x)``, the perfect-conductor limit of the
coefficients is

    a_n = psi_n'(x) / xi_n'(x)        b_n = psi_n(x) / xi_n(x)

and the scattering amplitudes at scattering angle ``theta`` (zero is
forward) are

    S1 = sum (2n+1)/(n(n+1)) (a_n pi_n + b_n tau_n)
    S2 = sum (2n+1)/(n(n+1)) (a_n tau_n + b_n pi_n)

For an incident wave travelling along +z with E along x, observed at
polar angle ``theta`` and azimuth ``phi`` (measured from x):

    sigma_theta = (4 pi / k^2) |S2|^2 cos^2(phi)     (E-plane is phi = 0)
    sigma_phi   = (4 pi / k^2) |S1|^2 sin^2(phi)     (H-plane is phi = 90)

Bohren and Huffman use ``exp(-i w t)``; a radar cross-section is a
squared magnitude and does not see the convention.
"""
import numpy as np
from scipy.special import spherical_jn, spherical_yn


def nmax_for(x):
    """Wiscombe's truncation, with a little headroom."""
    return int(np.ceil(x + 4.05 * x ** (1.0 / 3.0) + 2.0)) + 2


def coefficients(x, nmax=None):
    """``a_n`` and ``b_n`` for ``n = 1..nmax`` (arrays of length nmax)."""
    nmax = nmax_for(x) if nmax is None else nmax
    n = np.arange(1, nmax + 1)
    jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, dhn = jn + 1j * yn, djn + 1j * dyn
    psi, dpsi = x * jn, jn + x * djn
    xi, dxi = x * hn, hn + x * dhn
    return dpsi / dxi, psi / xi


def amplitudes(x, theta, nmax=None):
    """``S1`` and ``S2`` at scattering angles ``theta`` (radians)."""
    a, b = coefficients(x, nmax)
    mu = np.cos(np.atleast_1d(np.asarray(theta, dtype=np.float64)))
    s1 = np.zeros(mu.shape, dtype=np.complex128)
    s2 = np.zeros(mu.shape, dtype=np.complex128)
    pi_prev, pi_n = np.zeros_like(mu), np.ones_like(mu)     # pi_0, pi_1
    for n in range(1, len(a) + 1):
        tau_n = n * mu * pi_n - (n + 1) * pi_prev
        f = (2.0 * n + 1.0) / (n * (n + 1.0))
        s1 += f * (a[n - 1] * pi_n + b[n - 1] * tau_n)
        s2 += f * (a[n - 1] * tau_n + b[n - 1] * pi_n)
        pi_prev, pi_n = pi_n, ((2 * n + 1) * mu * pi_n
                               - (n + 1) * pi_prev) / n
    return s1, s2


def rcs(k, a, theta, phi, nmax=None):
    """``(sigma_theta, sigma_phi)`` in m^2; see the module docstring."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, float),
                                     np.asarray(phi, float))
    s1, s2 = amplitudes(k * a, theta.ravel(), nmax)
    scale = 4.0 * np.pi / k ** 2
    return (scale * np.abs(s2.reshape(theta.shape)) ** 2 * np.cos(phi) ** 2,
            scale * np.abs(s1.reshape(theta.shape)) ** 2 * np.sin(phi) ** 2)


def efficiencies(x, nmax=None):
    """``(Q_ext, Q_sca, Q_back)``: cross-sections over ``pi a^2``."""
    a, b = coefficients(x, nmax)
    n = np.arange(1, len(a) + 1)
    q_ext = 2.0 / x ** 2 * np.sum((2 * n + 1) * (a + b).real)
    q_sca = 2.0 / x ** 2 * np.sum((2 * n + 1)
                                  * (np.abs(a) ** 2 + np.abs(b) ** 2))
    q_back = np.abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2 / x ** 2
    return q_ext, q_sca, q_back
