# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Far field and radar cross-section of a surface current.

Time convention ``exp(+j w t)``. For a current ``J`` on the surface the
radiated field at large ``r`` along the unit vector ``rhat`` is

    E(r) -> F(rhat) exp(-jkr) / r
    F = -j k eta / (4 pi) * [N - rhat (rhat . N)]
    N(rhat) = Int J(r') exp(+j k rhat . r') dS'

and the radar cross-section for an incident plane wave of amplitude
``E0`` is ``sigma = 4 pi |F|^2 / |E0|^2`` (in m^2).
"""
import numpy as np

import quadrature as quad
from dense import ETA0


def directions(theta, phi):
    """Unit vectors ``rhat``, ``theta_hat``, ``phi_hat`` for angles (rad)."""
    theta, phi = np.broadcast_arrays(np.asarray(theta, float),
                                     np.asarray(phi, float))
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rhat = np.stack([st * cp, st * sp, ct], axis=-1)
    that = np.stack([ct * cp, ct * sp, -st], axis=-1)
    phat = np.stack([-sp, cp, np.zeros_like(st)], axis=-1)
    return rhat, that, phat


def far_field(rwg, coef, k, rhat, eta=ETA0, degree=5):
    """Far-field vector amplitude ``F`` along each row of ``rhat``.

    ``coef`` is ``(n,)`` or ``(n, m)`` (one column per solution); returns
    ``(ndir, 3)`` or ``(ndir, 3, m)``.
    """
    mesh = rwg.mesh
    rhat = np.atleast_2d(np.asarray(rhat, dtype=np.float64))
    coef = np.asarray(coef)
    single = coef.ndim == 1
    bq, wq = quad.symmetric(degree)
    pts = np.einsum('ab,nbk->nak', bq, mesh.tv)             # (nt, nq, 3)
    cur = rwg.current_at(coef.reshape(rwg.n, -1), bq)       # (nt, nq, 3, m)
    cur = cur * (mesh.area[:, None] * wq[None, :])[:, :, None, None]
    flat_p = pts.reshape(-1, 3)
    flat_j = cur.reshape(len(flat_p), 3, -1)
    out = np.empty((len(rhat), 3, flat_j.shape[2]), dtype=np.complex128)
    step = max(1, 4_000_000 // len(flat_p))
    for s in range(0, len(rhat), step):
        rh = rhat[s:s + step]
        phase = np.exp(1j * k * (rh @ flat_p.T))            # (nd, npts)
        nvec = np.einsum('dp,pkm->dkm', phase, flat_j)
        radial = np.einsum('dk,dkm->dm', rh, nvec)
        out[s:s + step] = (-1j * k * eta / (4.0 * np.pi)
                           * (nvec - rh[:, :, None] * radial[:, None, :]))
    return out[..., 0] if single else out


def rcs(f, e0=1.0):
    """Radar cross-section from a far-field amplitude (any components).

    Pass the full vector ``F`` (``(..., 3)``) for the total, or a scalar
    component such as ``F @ theta_hat`` for one polarisation.
    """
    f = np.asarray(f)
    power = np.abs(f) ** 2
    if f.ndim >= 1 and f.shape[-1] == 3:
        power = power.sum(axis=-1)
    return 4.0 * np.pi * power / abs(e0) ** 2


def monostatic(v_e, coef, k, eta=ETA0, e0=1.0):
    """Far-field amplitude back towards the source, by reciprocity.

    ``v_e`` is the tested incident field of a plane wave of amplitude
    ``e0`` (:func:`excitation.plane_wave`) and ``coef`` a current. The
    result is the component, along that wave's polarisation, of the field
    the current radiates back the way the wave came:

        p . F(-d) = -j k eta / (4 pi e0)  sum_m v_e[m] coef[m]

    With ``coef`` the response to the same wave this is the co-polar
    backscatter; with the response to the other polarisation from the
    same direction it is the cross-polar one. Columns are paired.
    """
    return -1j * k * eta / (4.0 * np.pi * e0) * np.sum(v_e * coef, axis=0)
