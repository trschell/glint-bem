# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Delta-gap ports: a strip dipole, power balance, a two-port.

Gates
-----
1. Resonance. A strip dipole 0.47 wavelengths long and 0.01 wide (the
   equivalent of a wire of radius 0.0025) is at resonance with the
   textbook 72 ohm: |X| < 5 ohm and 68 < R < 76. Measured 2026-12-10:
   71.6 - 1.9j at 79 unknowns, 72.3 + 0.8j at 398.
2. Power. The power the gap delivers, Re(V I*)/2, equals the power in the
   far field, (1/2 eta) Int |F|^2 dOmega, to 1e-8. The Galerkin EFIE
   conserves energy exactly, so this checks the port, the solve and the
   far-field normalisation against each other, on an open surface.
3. A two-port of two different dipoles, offset and of unequal length (no
   symmetry between them): the admittance matrix is symmetric to 1e-6,
   its real part is positive definite (a passive network), and the total
   radiated power with both ports driven is Re(v^H Y v)/2.
4. Ports at a junction. A strip dipole that passes through a plate lying
   in its plane of symmetry, off centre: the mesh edge where they cross
   has four triangles and three functions. Such a plate sees no
   tangential field from the dipole, so with half the voltage in a gap
   just above the plate and half in a gap just below it (``DeltaGap``
   with ``beyond``) each gap carries the current of the dipole alone
   with the whole voltage across its middle, and the plate carries
   none. The same after the triangles are renumbered so that the
   functions at the junction pair them otherwise and the ports are made
   of other functions; and the power the two gaps deliver is the power
   radiated. Measured 2026-12-14: the currents 2.7e-15 apart and the
   plate's 1.8e-14 of the dipole's; renumbered, 1.2e-14; the power to
   9.5e-11.
"""
import sys

import numpy as np
import scipy.linalg as sla
from numpy.polynomial.legendre import leggauss

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm

fails = []
K = 2 * np.pi
ETA = dense.ETA0


def check(name, ok, detail=''):
    print('%-56s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


mu, wmu = leggauss(40)
nphi = 80
phi = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
T, P = np.meshgrid(np.arccos(mu), phi, indexing='ij')
RH = ff.directions(T.ravel(), P.ravel())[0]
WD = (wmu[:, None] * np.full(nphi, 2 * np.pi / nphi)[None, :]).ravel()


def radiated(rwg, coef):
    f = ff.far_field(rwg, coef, K, RH)
    return np.sum(np.sum(np.abs(f) ** 2, axis=1) * WD) / (2 * ETA)


# ---- 1, 2: one dipole ------------------------------------------------------
rwg = tm.RWG(tm.plate(0.47, 0.01, 40, 1))
z = dense.assemble(rwg, K)
port = exc.DeltaGap(rwg, exc.edges_on_plane(rwg, 0, 0.0), [1, 0, 0])
check('the gap is one edge across the strip', len(port.edges) == 1)
coef = sla.solve(z, port.rhs(1.0))
i_in = port.current(coef)
z_in = 1.0 / i_in
check('resonant strip dipole: 68 < R < 76 and |X| < 5 ohm',
      68 < z_in.real < 76 and abs(z_in.imag) < 5,
      'Z_in = %.2f %+.2fj' % (z_in.real, z_in.imag))
p_in = 0.5 * np.real(np.conj(i_in))
p_rad = radiated(rwg, coef)
check('power delivered at the gap = power radiated',
      abs(p_rad / p_in - 1) < 1e-8, 'ratio - 1 = %.1e' % (p_rad / p_in - 1))
# a finer strip, two cells across: the gap is two edges and R barely moves
rwg2 = tm.RWG(tm.plate(0.47, 0.01, 80, 2))
port2 = exc.DeltaGap(rwg2, exc.edges_on_plane(rwg2, 0, 0.0), [1, 0, 0])
z2 = 1.0 / port2.current(sla.solve(dense.assemble(rwg2, K), port2.rhs(1.0)))
check('refined strip (gap of %d edges): R within 2%%' % len(port2.edges),
      abs(z2.real / z_in.real - 1) < 0.02 and len(port2.edges) == 2,
      'Z_in = %.2f %+.2fj' % (z2.real, z2.imag))

# ---- 3: two unlike dipoles -------------------------------------------------
mesh = tm.concatenate([tm.plate(0.47, 0.01, 40, 1),
                       tm.plate(0.35, 0.02, 30, 1, center=(0.1, 0.0, 0.3))])
rwg = tm.RWG(mesh)
z = dense.assemble(rwg, K)
ports = [exc.DeltaGap(rwg, exc.edges_on_plane(rwg, 0, 0.0), [1, 0, 0]),
         exc.DeltaGap(rwg, exc.edges_on_plane(rwg, 0, 0.1), [1, 0, 0])]
check('two dipoles: each port is one edge',
      all(len(p.edges) == 1 for p in ports)
      and ports[0].edges[0] != ports[1].edges[0])
lu = sla.lu_factor(z)
sols = [sla.lu_solve(lu, p.rhs(1.0)) for p in ports]
y = np.array([[ports[b].current(sols[a]) for a in range(2)]
              for b in range(2)])
d = abs(y[0, 1] - y[1, 0]) / abs(y[0, 1])
check('two-port admittance is symmetric (reciprocity)', d < 1e-6,
      '|Y12 - Y21| / |Y12| = %.1e' % d)
ev = np.linalg.eigvalsh(0.5 * (y + y.conj().T))
check('its real part is positive definite (passive)', ev.min() > 0,
      'eigenvalues %.2e, %.2e S' % tuple(ev))
volts = np.array([1.0, 0.6 * np.exp(1.1j)])
coef = volts[0] * sols[0] + volts[1] * sols[1]
p_in = 0.5 * np.real(np.vdot(volts, y @ volts))
p_rad = radiated(rwg, coef)
check('both ports driven: Re(v^H Y v)/2 = power radiated',
      abs(p_rad / p_in - 1) < 1e-8, 'ratio - 1 = %.1e' % (p_rad / p_in - 1))

# ---- 4: ports at a junction ------------------------------------------------
W, HALF = 0.02, 0.235
above = tm.placed(tm.plate(HALF, W, 10, 1), origin=(0.0, 0.0, HALF / 2),
                  x=(0, 0, 1), y=(1, 0, 0))           # in y = 0, z from 0 up
below = tm.TriMesh(above.v * np.array([1.0, 1.0, -1.0]), above.t[:, ::-1])
sheet = tm.plate(0.14, 0.12, 7, 6, center=(0.02, 0.02, 0.0))    # in z = 0
alone = tm.RWG(tm.weld([above, below]).orient())
gap = exc.DeltaGap(alone, exc.edges_on_plane(alone, 2, 0.0), [0, 0, 1])
i_alone = gap.current(sla.solve(dense.assemble(alone, K), gap.rhs(1.0)))
CENTRE = np.full((1, 3), 1.0 / 3.0)


def through(mesh):
    """The dipole through the plate, half a volt in each gap: the basis,
    the two ports, the current up through each and the largest current
    density on the plate over the largest on the dipole."""
    basis = tm.RWG(mesh)
    cz = mesh.centroid[:, 2]
    every = np.arange(basis.n)
    p_up = exc.DeltaGap(basis, every, beyond=cz > 1e-9)
    p_dn = exc.DeltaGap(basis, every, beyond=cz < -1e-9)
    x = sla.solve(dense.assemble(basis, K), p_up.rhs(0.5) + p_dn.rhs(-0.5))
    dens = np.linalg.norm(basis.current_at(x, CENTRE)[:, 0], axis=1)
    on_plate = np.abs(cz) < 1e-9
    return (basis, p_up, p_dn, x, p_up.current(x), -p_dn.current(x),
            dens[on_plate].max() / dens[~on_plate].max())


joined = tm.weld([sheet, above, below]).orient()
rwg, p_up, p_dn, coef, i_up, i_dn, leak = through(joined)
check('the dipole crosses the plate at one edge of four triangles',
      rwg.n_junction == 1 and int(rwg.junction.sum()) == 3,
      '%d functions on it' % int(rwg.junction.sum()))
d = max(abs(i_up / i_alone - 1), abs(i_dn / i_alone - 1))
check('each gap carries the current of the dipole alone', d < 1e-6,
      'apart by %.1e; Z = %.2f %+.2fj' % (d, (1 / i_alone).real,
                                           (1 / i_alone).imag))
check('... and the plate carries none', leak < 1e-6,
      'largest on it %.1e of the largest on the dipole' % leak)
p_in = 0.5 * np.real(0.5 * np.conj(p_up.current(coef))
                     - 0.5 * np.conj(p_dn.current(coef)))
p_rad = radiated(rwg, coef)
check('... power delivered at the two gaps = power radiated',
      abs(p_rad / p_in - 1) < 1e-8, 'ratio - 1 = %.1e' % (p_rad / p_in - 1))
# renumbered: at the junction the row of triangles now runs plate,
# dipole above, plate, dipole below
cz, cy = joined.centroid[:, 2], joined.centroid[:, 1]
rank = np.where(cz > 1e-9, 1, np.where(cz < -1e-9, 3, np.where(cy < 0, 0, 2)))
again = tm.TriMesh(joined.v, joined.t[np.argsort(rank, kind='stable')])
rwg2, q_up, q_dn, coef2, j_up, j_dn, leak2 = through(again)


def from_plate(basis, port):
    """Whether the port's functions all start on a plate triangle."""
    return bool(np.all(np.abs(
        basis.mesh.centroid[basis.tri_p[port.edges], 2]) < 1e-9))


check('renumbered: the ports are made of other functions',
      (len(p_up.edges), len(p_dn.edges)) == (2, 1)
      and (len(q_up.edges), len(q_dn.edges)) == (2, 1)
      and not from_plate(rwg, p_dn) and from_plate(rwg2, q_dn),
      'the lower gap is crossed from the dipole above it, then from '
      'the plate')
d = max(abs(j_up / i_up - 1), abs(j_dn / i_dn - 1))
check('... and carry the same currents', d < 1e-9 and leak2 < 1e-6,
      'apart by %.1e; the plate %.1e' % (d, leak2))
for bad in (dict(), dict(direction=[0, 0, 1], beyond=cz > 0),
            dict(beyond=np.zeros(joined.nt, dtype=bool))):
    try:
        exc.DeltaGap(rwg, np.arange(rwg.n), **bad)
        refused = False
    except ValueError:
        refused = True
    check('a port with %s is refused'
          % ('no side given' if not bad else 'both a direction and a side'
             if len(bad) == 2 else 'nothing beyond its gap'), refused)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
