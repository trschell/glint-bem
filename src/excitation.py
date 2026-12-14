# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Right-hand sides: incident plane waves and delta-gap ports.

Time convention ``exp(+j w t)``. A plane wave travelling along the unit
vector ``d`` with electric polarisation ``p`` (``p . d = 0``) is

    E_inc(r) = E0 p exp(-j k d.r)        H_inc = (d x E_inc) / eta
"""
import numpy as np

import quadrature as quad
from dense import ETA0


def _unit(v, name):
    v = np.asarray(v, dtype=np.float64)
    nrm = np.linalg.norm(v)
    if nrm == 0.0:
        raise ValueError('%s is the zero vector' % name)
    return v / nrm


def plane_wave(rwg, k, direction, polarization, eta=ETA0, e0=1.0, degree=5):
    """Tested incident fields ``(V_E, V_M)`` of a plane wave.

    ``V_E[m] = <f_m, E_inc>`` and ``V_M[m] = <f_m, n x H_inc>``. The
    polarisation is used as given apart from normalisation, and must be
    transverse to the direction of travel.
    """
    mesh = rwg.mesh
    d = _unit(direction, 'direction')
    p = _unit(polarization, 'polarization')
    if abs(np.dot(d, p)) > 1e-10:
        raise ValueError('polarization is not transverse to direction')
    bq, wq = quad.symmetric(degree)
    pts = np.einsum('ab,nbk->nak', bq, mesh.tv)             # (nt, nq, 3)
    phase = e0 * np.exp(-1j * k * (pts @ d)) * wq           # (nt, nq)
    h = np.cross(d, p) / eta
    nxh = np.cross(mesh.normal, h)                          # (nt, 3)
    v_e = np.zeros(rwg.n, dtype=np.complex128)
    v_m = np.zeros(rwg.n, dtype=np.complex128)
    for i in range(3):
        arm = pts - mesh.tv[:, i][:, None, :]               # r - free vertex
        se = np.sum((arm @ p) * phase, axis=1)
        sm = np.sum(np.einsum('nak,nk->na', arm, nxh) * phase, axis=1)
        for s in range(rwg.slots):
            e = rwg.tri_fun[:, i, s]
            ok = e >= 0
            amp = rwg.tri_sign[:, i, s] * rwg.tri_len[:, i] / 2.0   # (nt,)
            np.add.at(v_e, e[ok], (amp * se)[ok])
            np.add.at(v_m, e[ok], (amp * sm)[ok])
    return v_e, v_m


class DeltaGap(object):
    """A voltage gap across a chain of mesh edges.

    ``edges`` are RWG indices whose edges together cut the conductor;
    ``direction`` is the sense of positive port current. A gap voltage
    ``V`` is an impressed field ``V delta(s)`` along that sense across the
    edges, so ``<f_m, E> = +-V l_m`` on a port edge and zero elsewhere.

    At a junction the mesh edges alone do not say where the gap is: three
    surfaces meet there and the gap parts one or two of them from the
    rest. ``beyond`` says it, in place of ``direction``: the triangles on
    the far side of the gap (a mask over the triangles, or their
    numbers), positive current flowing into them. Of the functions
    ``edges``, the port is then those with one triangle among ``beyond``
    and one not; the others lie wholly on one side of the gap and are
    left out. The current through the port does not depend on how the
    triangles at the junction are paired into functions
    (``validation/validate_port.py``).
    """

    def __init__(self, rwg, edges, direction=None, beyond=None):
        mesh = rwg.mesh
        edges = np.atleast_1d(np.asarray(edges, dtype=np.int64))
        if (direction is None) == (beyond is None):
            raise ValueError('give the direction of the port or the '
                             'triangles beyond its gap, one of the two')
        if beyond is not None:
            far = np.zeros(mesh.nt, dtype=bool)
            far[np.asarray(beyond)] = True
            fp, fm = far[rwg.tri_p[edges]], far[rwg.tri_m[edges]]
            cross = fp != fm
            if not np.any(cross):
                raise ValueError('no port edge crosses the gap')
            edges = edges[cross]
            self.sign = np.where(fm[cross], 1.0, -1.0)      # T+ -> T-
        else:
            d = _unit(direction, 'direction')
            flow = mesh.centroid[rwg.tri_m[edges]] \
                - mesh.centroid[rwg.tri_p[edges]]           # T+ -> T-
            s = flow @ d
            if np.any(s == 0.0):
                raise ValueError('a port edge carries no current along the '
                                 'port direction')
            self.sign = np.sign(s)
        self.edges = edges
        self.length = rwg.length[self.edges]
        self.n = rwg.n

    def rhs(self, voltage=1.0):
        """EFIE right-hand side for a gap voltage."""
        v = np.zeros(self.n, dtype=np.complex128)
        v[self.edges] = voltage * self.sign * self.length
        return v

    def current(self, coef):
        """Total current through the port for a solution vector."""
        return np.sum(self.sign * self.length * np.asarray(coef)[self.edges])


def edges_on_plane(rwg, axis, value, tol=1e-9):
    """RWG functions whose edge lies in the plane ``coordinate == value``."""
    v = rwg.mesh.v[rwg.edge]                                 # (n, 2, 3)
    return np.flatnonzero(np.all(np.abs(v[:, :, axis] - value) < tol,
                                 axis=1))
