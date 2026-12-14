# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Exact scattering by an infinite PEC circular cylinder at normal incidence.

Time convention ``exp(+j w t)``. The wave travels along ``+x`` and the
cylinder's axis is ``z``; ``phi`` is measured from the forward direction,
so backscatter is ``phi = pi``.

    TM  (E along the axis):   a_n = -J_n(ka)  / H_n^(2)(ka)
    TE  (H along the axis):   a_n = -J_n'(ka) / H_n^(2)'(ka)

    scattering width  sigma_2D(phi) = (4/k) |sum_n a_n exp(j n phi)|^2

A cylinder of finite length ``L``, many wavelengths long and seen broadside,
scatters as a length ``L`` of the infinite one:

    sigma_3D = (2 L^2 / lambda) sigma_2D

which for ``ka >> 1`` is the familiar ``k a L^2``. The ends are left out,
so this is a physical check on a long pole, not an exact reference.
"""
import numpy as np
from scipy import special as sp


def coefficients(ka, pol, nmax=None):
    """``a_n`` for ``n = 0 .. nmax``; ``a_{-n} = a_n``."""
    if nmax is None:
        nmax = int(np.ceil(ka + 4.05 * ka ** (1.0 / 3.0) + 10))
    n = np.arange(nmax + 1)
    if pol == 'tm':
        return -sp.jv(n, ka) / sp.hankel2(n, ka)
    if pol == 'te':
        return -sp.jvp(n, ka) / sp.h2vp(n, ka)
    raise ValueError("pol must be 'tm' or 'te'")


def width(k, a, phi, pol):
    """Scattering width (metres) at the angles ``phi`` (radians)."""
    c = coefficients(k * a, pol)
    phi = np.asarray(phi, dtype=np.float64)
    n = np.arange(1, len(c))
    s = c[0] + 2.0 * np.tensordot(np.cos(np.multiply.outer(phi, n)), c[1:],
                                  axes=([-1], [0]))
    return 4.0 / k * np.abs(s) ** 2


def broadside_rcs(k, a, length, pol, phi=np.pi):
    """RCS (square metres) of a length of the cylinder seen broadside."""
    lam = 2.0 * np.pi / k
    return 2.0 * length ** 2 / lam * width(k, a, phi, pol)
