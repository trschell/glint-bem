# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Green's functions of a layered medium, for currents that lie flat.

A printed board is metal in a stack of dielectric sheets. Here the stack
is taken to run on sideways without end, and what it does to the field
is put into the kernel: the two functions below are, for a stack, what
``exp(-jkR) / (4 pi R)`` is for empty space. The unknowns of a solver
built on them are then on the metal only.

Formulation
-----------
Time convention ``exp(+j w t)`` and free-space wavenumber ``k0``, as in
:mod:`dense`. For a current density ``J`` that has no vertical part, at
height ``z'``, the horizontal field at height ``z`` is

    E_t = -j w mu0 Int G_A J dS'  -  grad_t (1/eps0) Int K_Phi q dS'
    q   = -div J / (j w)

(the mixed-potential form, "formulation C" of Michalski and Zheng,
IEEE Trans. AP 38, 1990, which for flat currents needs these two
kernels and no more). Tested with RWG functions this is the EFIE of
:mod:`dense` with ``G`` replaced by ``G_A`` in its first term and by
``K_Phi`` in its second:

    Z_mn = j k0 eta0 [ <f_m, G_A f_n> - (1/k0^2) <div f_m, K_Phi div f_n> ]

In empty space both are ``exp(-j k0 R) / (4 pi R)``. In a dielectric
that fills all space ``K_Phi`` is that (with the dielectric's ``k``)
over ``eps_r``. Both depend on the horizontal distance ``rho`` and on
the two heights, and are the same with the heights exchanged. Materials
are not magnetic. Vertical currents (vias) need three more kernels,
which are not here.

Spectral domain
---------------
A plane wave of horizontal wavenumber ``krho`` sees the stack as a
transmission line along ``z``, one line for each polarisation: TM
("e", impedance ``kz / (w eps)``) and TE ("h", ``w mu0 / kz``), with
``kz = sqrt(k^2 - krho^2)``, ``Im kz <= 0``, in each region. With
``V(z | z')`` the voltage on the line at ``z`` for a current source of
one ampere at ``z'``, the transforms of the kernels are (Michalski and
Mosig, IEEE Trans. AP 45, 1997)

    G_A~   = V_h / (j w mu0)
    K_Phi~ = j w eps0 (V_e - V_h) / krho^2

and a kernel is the Sommerfeld integral of its transform,

    F(rho) = (1 / 2 pi) Int_0^inf F~(krho) J0(krho rho) krho dkrho.

``V`` is written with the reflection coefficients seen looking down and
looking up from each region, found by recursion from the two ends of
the stack, so that every exponential in it decays.

Extraction
----------
For large ``krho`` every region has ``kz -> -j krho`` and the
reflection coefficients become numbers, so the transform becomes a sum
of terms ``c exp(-krho g) / (2 krho)``: the source and its images, at
path lengths ``g``, as in electrostatics. Each is the transform of
``c / (4 pi sqrt(rho^2 + g^2))``. The nearest ones are taken out of the
transform and added back in closed form, in the dynamic form
``c exp(-j k R) / (4 pi R)``. What is left to integrate is smooth at
``rho = 0``; a solver integrates the terms taken out in closed form
over a triangle, as it does ``1 / R`` in empty space.

With source and observer on one interface between dielectrics ``a`` and
``b`` the term at ``R = rho`` is given the wavenumber that also takes
out the next power of ``1 / krho``:

    G_A     1                    k^2 = k0^2 (eps_a + eps_b) / 2
    K_Phi   2 / (eps_a + eps_b)  k^2 = k0^2 2 eps_a eps_b / (eps_a + eps_b)

so that the rest has no term in ``rho`` to the first power.

Integration
-----------
From 0 to ``a``, beyond every pole and branch point, along half an
ellipse above the real axis (the poles of a stack without loss are on
the axis), by an adaptive Gauss-Kronrod rule. From ``a`` on along the
real axis: in panels that double while the Bessel function has not
turned, then in panels of half a period whose partial sums are
extrapolated (Wynn's epsilon algorithm).

A table
-------
:meth:`Kernel.table` holds what is left after the extraction as a cubic
spline in ``rho``, refined until it interpolates to a tolerance, with
the terms taken out beside it.
"""
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, jv

FOURPI = 4.0 * np.pi

# Gauss-Kronrod (7, 15) on [-1, 1]: the nodes, the Kronrod weights, and
# the Gauss weights at the Gauss nodes (every other one), zero elsewhere.
_XK = np.array([0.991455371120812639, 0.949107912342758525,
                0.864864423359769073, 0.741531185599394440,
                0.586087235467691130, 0.405845151377397167,
                0.207784955007898468, 0.0])
_WK = np.array([0.022935322010529225, 0.063092092629978553,
                0.104790010322250184, 0.140653259715525919,
                0.169004726639267903, 0.190350578064785410,
                0.204432940075298892, 0.209482141084727828])
_WG = np.array([0.0, 0.129484966168869693, 0.0, 0.279705391489276668,
                0.0, 0.381830050505118945, 0.0, 0.417959183673469388])
_XK = np.concatenate([-_XK[:-1], _XK[::-1]])
_WK = np.concatenate([_WK[:-1], _WK[::-1]])
_WG = np.concatenate([_WG[:-1], _WG[::-1]])
_XG, _WGL = np.polynomial.legendre.leggauss(16)


def _is_pec(what):
    return isinstance(what, str) and what.lower() == 'pec'


def _eps(value, tan_delta=0.0):
    """Relative permittivity ``eps_r (1 - j tan_delta)``."""
    if isinstance(value, (tuple, list)):
        value, tan_delta = value
    if isinstance(value, str):
        raise ValueError("a material is a number or (eps_r, tan_delta); "
                         "'pec' is for below and above only")
    e = complex(value) * (1.0 - 1j * float(tan_delta))
    if not (e.real > 0.0 and e.imag <= 0.0 and np.isfinite(e.real)
            and np.isfinite(e.imag)):
        raise ValueError('a relative permittivity has a positive real part '
                         'and, with exp(+jwt), an imaginary part that is '
                         'not positive: %r' % (e,))
    return complex(e.real, e.imag + 0.0)


class Stack(object):
    """Dielectric sheets, one on another, between two ends.

    layers : from the bottom up, each ``(eps_r, thickness)`` or
        ``(eps_r, thickness, tan_delta)``; thickness in metres. May be
        empty.
    below, above : what the stack ends in: ``'pec'`` (a ground plane),
        or the half-space's relative permittivity, as a number or as
        ``(eps_r, tan_delta)``. Air by default.

    ``z = 0`` is the bottom of the first layer (the lowest interface, or
    the ground plane), and ``top`` the top of the last.

    A microstrip board, 1.5 mm of FR-4 on a ground plane, metal at
    ``z = 1.5e-3``::

        Stack([(4.3, 1.5e-3, 0.02)], below='pec')
    """

    def __init__(self, layers=(), below=1.0, above=1.0):
        self.pec_below, self.pec_above = _is_pec(below), _is_pec(above)
        eps, zb, zt = [], [], []
        z = 0.0
        if not self.pec_below:
            eps.append(_eps(below)), zb.append(-np.inf), zt.append(0.0)
        for layer in layers:
            layer = tuple(layer)
            if len(layer) not in (2, 3):
                raise ValueError('a layer is (eps_r, thickness) or (eps_r, '
                                 'thickness, tan_delta): %r' % (layer,))
            d = float(layer[1])
            if not (d > 0.0 and np.isfinite(d)):
                raise ValueError('a layer has a thickness above zero: %r'
                                 % (layer,))
            eps.append(_eps(layer[0], *layer[2:])), zb.append(z)
            z += d
            zt.append(z)
        if not self.pec_above:
            eps.append(_eps(above)), zb.append(z), zt.append(np.inf)
        if not eps:
            raise ValueError('two ground planes with nothing between them')
        self.eps = np.array(eps, dtype=np.complex128)
        self.zb, self.zt = np.array(zb), np.array(zt)
        self.top = z
        self.lo, self.hi = np.isfinite(self.zb), np.isfinite(self.zt)
        with np.errstate(invalid='ignore'):
            self.d = self.zt - self.zb                  # inf for a half-space
        finite = self.d[np.isfinite(self.d)]
        self.tol = 1e-9 * finite.min() if len(finite) else 1e-15

    def __len__(self):
        return len(self.eps)

    def regions(self, z):
        """The regions that height ``z`` is in: two on an interface."""
        z = float(z)
        found = [r for r in range(len(self.eps))
                 if self.zb[r] - self.tol <= z <= self.zt[r] + self.tol]
        if not found:
            raise ValueError('z = %g is behind a ground plane' % z)
        return found

    def pair(self, z, zp):
        """``(n, m)``: the region taken for the source at ``zp`` and the
        one for the observer at ``z``: the same one where there is one
        that holds both."""
        cz, czp = self.regions(z), self.regions(zp)
        both = sorted(set(cz) & set(czp))
        if both:
            return both[-1], both[-1]
        return (max(czp), min(cz)) if z > zp else (min(czp), max(cz))

    def grounded(self, z):
        """Whether height ``z`` is on a ground plane, where a flat
        current radiates nothing and both kernels are zero."""
        return bool((self.pec_below and abs(z - self.zb[0]) <= self.tol)
                    or (self.pec_above and abs(z - self.zt[-1]) <= self.tol))

    def interface(self, z):
        """``(a, b)``, the regions below and above, if ``z`` is on an
        interface between two dielectrics; else None."""
        found = self.regions(z)
        return tuple(found) if len(found) == 2 else None


def _kz(k, krho):
    """``sqrt(k^2 - krho^2)`` with ``Im <= 0``, and positive where real."""
    kz = -1j * np.sqrt(krho * krho - k * k)
    flip = (kz.imag > 0.0) | ((kz.imag == 0.0) & (kz.real < 0.0))
    return np.where(flip, -kz, kz)


class _Lines(object):
    """The two transmission lines at given ``krho``: ``kz`` and the
    round-trip factor ``t`` of each region, and for TM (0) and TE (1) the
    reflection coefficients seen looking down from the bottom of each
    region (``gd``) and up from its top (``gu``)."""

    def __init__(self, stack, k, krho):
        m = len(stack)
        self.kz = np.array([_kz(k[r], krho) for r in range(m)])
        self.t = np.zeros_like(self.kz)
        for r in range(m):
            if stack.lo[r] and stack.hi[r]:
                self.t[r] = np.exp(-2j * self.kz[r] * stack.d[r])
        self.gd, self.gu = [], []
        for pol in (0, 1):
            zc = (self.kz / stack.eps[:, None]) if pol == 0 else 1.0 / self.kz
            gd, gu = np.zeros_like(self.kz), np.zeros_like(self.kz)
            if stack.pec_below:
                gd[0] = -1.0
            for r in range(1, m):
                x = gd[r - 1] * self.t[r - 1]
                f = (zc[r - 1] - zc[r]) / (zc[r - 1] + zc[r])
                gd[r] = (f + x) / (1.0 + f * x)
            if stack.pec_above:
                gu[m - 1] = -1.0
            for r in range(m - 2, -1, -1):
                x = gu[r + 1] * self.t[r + 1]
                f = (zc[r + 1] - zc[r]) / (zc[r + 1] + zc[r])
                gu[r] = (f + x) / (1.0 + f * x)
            self.gd.append(gd), self.gu.append(gu)


def _transfer(stack, lines, pol, n, m, z, zp):
    """``2 V(z | zp) / Z_n``: one for the direct wave in the source's own
    region ``n``; ``z`` is in region ``m``."""
    kz, t, gd, gu = lines.kz, lines.t, lines.gd[pol], lines.gu[pol]
    zb, zt, d = stack.zb, stack.zt, stack.d

    def own(zo):
        """The source's region, observed at ``zo`` in it."""
        def e(g):
            return np.exp(-1j * kz[n] * g)
        out = e(abs(zo - zp))
        if stack.lo[n] and stack.hi[n]:
            u, up, v, vp = zo - zb[n], zp - zb[n], zt[n] - zo, zt[n] - zp
            both = gd[n] * gu[n]
            out = out + (gd[n] * e(u + up) + gu[n] * e(v + vp)
                         + both * (e(d[n] + u + vp) + e(d[n] + up + v))
                         ) / (1.0 - both * t[n])
        elif stack.lo[n]:
            out = out + gd[n] * e(zo - zb[n] + zp - zb[n])
        elif stack.hi[n]:
            out = out + gu[n] * e(zt[n] - zo + zt[n] - zp)
        return out

    if m == n:
        return own(z)
    if m > n:                       # up through the regions between
        v = own(zt[n])
        for r in range(n + 1, m):
            v = v * ((1.0 + gu[r]) * np.exp(-1j * kz[r] * d[r])
                     / (1.0 + gu[r] * t[r]))
        x = z - zb[m]
        if stack.hi[m]:
            return v * ((np.exp(-1j * kz[m] * x)
                         + gu[m] * np.exp(-1j * kz[m] * (2.0 * d[m] - x)))
                        / (1.0 + gu[m] * t[m]))
        return v * np.exp(-1j * kz[m] * x)
    v = own(zb[n])                  # down
    for r in range(n - 1, m, -1):
        v = v * ((1.0 + gd[r]) * np.exp(-1j * kz[r] * d[r])
                 / (1.0 + gd[r] * t[r]))
    x = zt[m] - z
    if stack.lo[m]:
        return v * ((np.exp(-1j * kz[m] * x)
                     + gd[m] * np.exp(-1j * kz[m] * (2.0 * d[m] - x)))
                    / (1.0 + gd[m] * t[m]))
    return v * np.exp(-1j * kz[m] * x)


# ---- the images: the same lines for krho -> infinity -------------------------
class _Rays(object):
    """Sums of ``c exp(-krho g)`` held as ``{g / unit: c}``, with the
    arithmetic of the transmission-line formulas, cut off at path length
    ``reach``."""

    def __init__(self, unit, reach):
        self.unit, self.cut, self.work = unit, int(round(reach / unit)), 0

    def key(self, g):
        return int(round(g / self.unit))

    def add(self, *parts):
        out = {}
        for part in parts:
            for g, c in part.items():
                out[g] = out.get(g, 0.0) + c
        return out

    def scale(self, a, c):
        return {g: c * v for g, v in a.items()} if c != 0.0 else {}

    def shift(self, a, g):
        g = self.key(g)
        return {h + g: v for h, v in a.items() if h + g <= self.cut}

    def mul(self, a, b):
        out = {}
        self.work += len(a) * len(b)
        for ga, ca in a.items():
            for gb, cb in b.items():
                if ga + gb <= self.cut:
                    out[ga + gb] = out.get(ga + gb, 0.0) + ca * cb
        return {g: c for g, c in out.items() if abs(c) > 1e-13}

    def inv1p(self, x):
        """``1 / (1 + x)`` as a series; every path of ``x`` is longer
        than nothing."""
        if any(g <= 0 for g in x):
            raise ValueError('a layer too thin to tell from none')
        out, term, minus = {0: 1.0}, {0: 1.0}, self.scale(x, -1.0)
        while term:
            term = self.mul(term, minus)
            out = self.add(out, term)
        return out


def _static_rays(stack, pol, n, m, z, zp, unit, reach):
    """:func:`_transfer` for ``krho -> infinity``, as rays: ``{g: c}``
    for a sum of ``c exp(-krho g)``; and the work it took."""
    ry = _Rays(unit, reach)
    count, eps, d = len(stack), stack.eps, stack.d
    zb, zt = stack.zb, stack.zt

    def fresnel(r, s):              # from region r into region s
        return ((eps[r] - eps[s]) / (eps[r] + eps[s])) if pol == 0 else 0.0

    def step(far, far_d, f):
        x = ry.shift(far, 2.0 * far_d) if np.isfinite(far_d) else {}
        return ry.mul(ry.add({0: f} if f != 0.0 else {}, x),
                      ry.inv1p(ry.scale(x, f)))

    gd = [{0: -1.0} if stack.pec_below else {}]
    for r in range(1, count):
        gd.append(step(gd[r - 1], d[r - 1], fresnel(r, r - 1)))
    gu = [None] * count
    gu[count - 1] = {0: -1.0} if stack.pec_above else {}
    for r in range(count - 2, -1, -1):
        gu[r] = step(gu[r + 1], d[r + 1], fresnel(r, r + 1))

    def own(zo):
        out = {ry.key(abs(zo - zp)): 1.0}
        if stack.lo[n] and stack.hi[n]:
            u, up, v, vp = zo - zb[n], zp - zb[n], zt[n] - zo, zt[n] - zp
            both = ry.mul(gd[n], gu[n])
            num = ry.add(ry.shift(gd[n], u + up), ry.shift(gu[n], v + vp),
                         ry.shift(both, d[n] + u + vp),
                         ry.shift(both, d[n] + up + v))
            den = ry.inv1p(ry.scale(ry.shift(both, 2.0 * d[n]), -1.0))
            out = ry.add(out, ry.mul(num, den))
        elif stack.lo[n]:
            out = ry.add(out, ry.shift(gd[n], zo - zb[n] + zp - zb[n]))
        elif stack.hi[n]:
            out = ry.add(out, ry.shift(gu[n], zt[n] - zo + zt[n] - zp))
        return out

    def through(g, r):              # across region r, its far side g
        return ry.mul(ry.shift(ry.add({0: 1.0}, g[r]), d[r]),
                      ry.inv1p(ry.shift(g[r], 2.0 * d[r])))

    def arrive(g, r, x, bounded):   # to depth x into the last region
        if not bounded:
            return {ry.key(x): 1.0}
        return ry.mul(ry.add({ry.key(x): 1.0},
                             ry.shift(g[r], 2.0 * d[r] - x)),
                      ry.inv1p(ry.shift(g[r], 2.0 * d[r])))

    if m == n:
        v = own(z)
    elif m > n:
        v = own(zt[n])
        for r in range(n + 1, m):
            v = ry.mul(v, through(gu, r))
        v = ry.mul(v, arrive(gu, m, z - zb[m], stack.hi[m]))
    else:
        v = own(zb[n])
        for r in range(n - 1, m, -1):
            v = ry.mul(v, through(gd, r))
        v = ry.mul(v, arrive(gd, m, zt[m] - z, stack.lo[m]))
    return v, ry.work


class _Pair(object):
    """One pair of heights: the regions, and the terms taken out.

    ``terms[0]`` (for ``G_A``) and ``terms[1]`` (for ``K_Phi``) are
    arrays ``(coefficient, wavenumber, path length)``, nearest first: a
    term is ``c exp(-j k R) / (4 pi R)``, ``R = sqrt(rho^2 + g^2)``."""

    def __init__(self, kernel, z, zp):
        stack = kernel.stack
        self.kernel, self.z, self.zp = kernel, float(z), float(zp)
        self.n, self.m = stack.pair(z, zp)
        n, m = self.n, self.m
        self.zero = stack.grounded(z) or stack.grounded(zp)
        self.terms = [self._nearest(pol, 0 if self.zero else kernel.terms)
                      for pol in (1, 0)]
        # on an interface the term at R = rho carries its own wavenumber
        between = stack.interface(z)
        if between and abs(self.z - self.zp) <= stack.tol and n == m:
            ea, eb = stack.eps[between[0]], stack.eps[between[1]]
            for which, k2 in ((0, 0.5 * (ea + eb)),
                              (1, 2.0 * ea * eb / (ea + eb))):
                c, k, g = self.terms[which]
                k[g == 0.0] = kernel.k0 * np.sqrt(k2)
        self.terms[1][0][:] /= stack.eps[n]

    def _nearest(self, pol, wanted):
        """The ``wanted`` shortest rays of polarisation ``pol``."""
        stack, z, zp, n, m = self.kernel.stack, self.z, self.zp, self.n, self.m
        lengths = [x for x in stack.d if np.isfinite(x)] + [abs(z - zp)]
        for r in (n, m):
            lengths += [abs(h - e) for h in (z, zp)
                        for e in (stack.zb[r], stack.zt[r]) if np.isfinite(e)]
        lengths = [x for x in lengths if x > stack.tol]
        if not lengths:             # two half-spaces, both on the interface
            lengths = [1.0]
        unit = 1e-10 * max(lengths)
        reach, most = 2.0 * min(lengths), 64.0 * sum(lengths)
        while True:
            rays, work = _static_rays(stack, pol, n, m, z, zp, unit, reach)
            rays = sorted((g, c) for g, c in rays.items() if abs(c) > 1e-13)
            if len(rays) >= wanted or reach >= most or work > 200000:
                break
            reach *= 2.0
        rays = rays[:wanted]
        c = np.array([c for g, c in rays], dtype=np.complex128)
        g = np.array([g * unit for g, c in rays])
        g[g <= stack.tol] = 0.0
        k = np.full(len(rays), self.kernel.k[n], dtype=np.complex128)
        return [c, k, g]

    def taken(self, krho):
        """The transforms of the terms taken out, ``(2, len(krho))``."""
        out = np.zeros((2, len(krho)), dtype=np.complex128)
        for which in (0, 1):
            for c, k, g in zip(*self.terms[which]):
                kz = _kz(k, krho)
                out[which] += c * np.exp(-1j * kz * g) / (2j * kz)
        return out

    def rest(self, krho):
        """The transforms with the terms taken out."""
        if self.zero:
            return np.zeros((2, len(krho)), dtype=np.complex128)
        return (np.array(self.kernel.spectral(krho, self.z, self.zp))
                - self.taken(krho))

    def closed(self, rho, which, keep=None):
        """The terms taken out, at ``rho``; ``keep`` picks some."""
        rho = np.asarray(rho, dtype=np.float64)
        out = np.zeros(rho.shape, dtype=np.complex128)
        c, k, g = self.terms[which]
        for i in range(len(c)):
            if keep is not None and not keep[i]:
                continue
            r = np.sqrt(rho * rho + g[i] * g[i])
            with np.errstate(divide='ignore', invalid='ignore'):
                out += c[i] * np.exp(-1j * k[i] * r) / (FOURPI * r)
        return out


def _adaptive(f, lo, hi, tol, scale, first=8, levels=40):
    """Integral of ``f`` over ``[lo, hi]``; ``f(x)`` is ``(2, len(x))``.
    Panels are halved until the 7- and the 15-point value of each agree
    to ``tol`` times the larger of ``scale`` and the integral's size, or
    until there are too many of them or they are too small.
    Returns the integral and whether every panel got there."""
    edges = np.linspace(lo, hi, first + 1)
    a, b = edges[:-1], edges[1:]
    total, good = np.zeros(2, dtype=np.complex128), True
    for level in range(levels + 1):
        half, mid = 0.5 * (b - a), 0.5 * (a + b)
        x = mid[:, None] + half[:, None] * _XK[None, :]
        y = f(x.ravel()).reshape(2, len(a), len(_XK))
        ik, ig = (y @ _WK) * half, (y @ _WG) * half
        err = np.abs(ik - ig).max(axis=0)
        size = max(scale, np.abs(total + ik.sum(axis=1)).max())
        done = err <= 0.125 * tol * size
        if level == levels or len(a) > 8192:   # no more halving
            good = bool(done.all())
            done[:] = True
        total += ik[:, done].sum(axis=1)
        if done.all():
            break
        a, b, mid = a[~done], b[~done], mid[~done]
        a, b = np.concatenate([a, mid]), np.concatenate([mid, b])
    return total, good


def _epsilon(sums):
    """Wynn's epsilon algorithm on a sequence of partial sums: the entry
    of the highest even column."""
    cur = np.array(sums, dtype=np.complex128)
    old = np.zeros(len(cur) + 1, dtype=np.complex128)
    best = cur[-1]
    for column in range(1, len(sums)):
        diff = cur[1:] - cur[:-1]
        if column % 2 == 1 and abs(diff[-1]) <= 1e-15 * abs(cur[-1]):
            break                   # the even column has stopped moving
        if np.any(diff == 0.0):
            break
        old, cur = cur, old[1:-1] + 1.0 / diff
        if column % 2 == 0:
            best = cur[-1]
    return best


class Kernel(object):
    """``G_A`` and ``K_Phi`` of a stack at one frequency.

    stack : a :class:`Stack`.
    k0 : free-space wavenumber (rad/m).
    terms : how many of the nearest images are taken out in closed form
        (the source itself counts as one). The answer does not depend on
        it; the smoothness of what is left does, and with none taken out
        the integral only exists where the two heights differ.
    tol : what the Sommerfeld integrals are computed to, against the
        size of ``k / (4 pi)`` or of the integral, whichever is larger.

    ``kernel(rho, z, zp)`` gives the two kernels; ``kernel.smooth`` what
    is left of them after ``kernel.taken`` is taken out; and
    ``kernel.table`` the same as a table in ``rho``. ``unconverged``
    counts the integrals that did not reach ``tol``.
    """

    def __init__(self, stack, k0, terms=9, tol=1e-9):
        self.stack, self.k0, self.terms, self.tol = stack, float(k0), terms, tol
        if not self.k0 > 0.0:
            raise ValueError('k0 is above zero')
        if terms < 0:
            raise ValueError('terms is a count')
        self.k = self.k0 * np.sqrt(stack.eps)           # Im <= 0
        self.kmax = float(self.k.real.max())
        self.unconverged = 0
        self._pairs = {}

    # ---- spectral domain --------------------------------------------------
    def spectral(self, krho, z, zp):
        """The transforms ``(G_A~, K_Phi~)`` at ``krho`` (not zero)."""
        krho = np.atleast_1d(np.asarray(krho, dtype=np.complex128))
        n, m = self.stack.pair(z, zp)
        lines = _Lines(self.stack, self.k, krho)
        te = _transfer(self.stack, lines, 1, n, m, float(z), float(zp))
        tm = _transfer(self.stack, lines, 0, n, m, float(z), float(zp))
        kz = lines.kz[n]
        return (te / (2j * kz),
                0.5j / (krho * krho) * (kz / self.stack.eps[n] * tm
                                        - self.k0 ** 2 / kz * te))

    def _pair(self, z, zp):
        key = (float(z), float(zp))
        if key not in self._pairs:
            self._pairs[key] = _Pair(self, z, zp)
        return self._pairs[key]

    def taken(self, z, zp):
        """The terms taken out, for ``G_A`` and for ``K_Phi``: each
        ``(c, k, g)``, arrays, for a sum of
        ``c exp(-j k R) / (4 pi R)``, ``R = sqrt(rho^2 + g^2)``."""
        pair = self._pair(z, zp)
        return ([a.copy() for a in pair.terms[0]],
                [a.copy() for a in pair.terms[1]])

    # ---- Sommerfeld integrals ---------------------------------------------
    def _integral(self, pair, rho):
        """What is left of the two kernels at one ``rho``."""
        if pair.zero:
            return np.zeros(2, dtype=np.complex128), True
        a = max(self.kmax, float(np.concatenate(
            [t[1].real for t in pair.terms] + [[0.0]]).max())) + self.k0
        b = self.k0 if rho * self.k0 <= 1.0 else 1.0 / rho
        scale = a / FOURPI

        def on_path(t):
            c, s = np.cos(t), np.sin(t)
            kr = 0.5 * a * (1.0 - c) + 1j * b * s
            return pair.rest(kr) * (jv(0, kr * rho) * kr
                                    * (0.5 * a * s + 1j * b * c)
                                    / (2.0 * np.pi))

        def on_axis(x):
            return pair.rest(x) * (j0(x * rho) * x / (2.0 * np.pi))

        def panel(x0, x1):
            half = 0.5 * (x1 - x0)
            return (on_axis(0.5 * (x0 + x1) + half * _XG) @ _WGL) * half

        total, good = _adaptive(on_path, 0.0, np.pi, self.tol, scale)
        # the tail: panels that double until the Bessel function turns
        x0, small, period = a, 0, (np.pi / rho if rho > 0.0 else np.inf)
        for doubling in range(200):
            if x0 > period:
                break
            part = panel(x0, 2.0 * x0)
            total, x0 = total + part, 2.0 * x0
            small = small + 1 if (np.abs(part).max() <= 0.1 * self.tol
                                  * max(scale, np.abs(total).max())) else 0
            if small == 2:
                return total, good
        else:
            return total, False
        # and then panels of half a period, extrapolated
        sums, last, agreed = [total], total, 0
        for count in range(60):
            sums.append(sums[-1] + panel(x0, x0 + period))
            x0 += period
            if len(sums) < 4:
                continue
            best = np.array([_epsilon([s[i] for s in sums]) for i in (0, 1)])
            agreed = agreed + 1 if (np.abs(best - last).max() <= self.tol
                                    * max(scale, np.abs(best).max())) else 0
            last = best
            if agreed == 2:
                return best, good
        return last, False

    def smooth(self, rho, z, zp):
        """``(G_A, K_Phi)`` at ``rho`` (>= 0) with the terms of
        :meth:`taken` taken out; finite at ``rho = 0``."""
        pair = self._pair(z, zp)
        rho = np.asarray(rho, dtype=np.float64)
        out = np.empty((2,) + rho.shape, dtype=np.complex128)
        for i in np.ndindex(rho.shape):
            value, good = self._integral(pair, float(rho[i]))
            out[(slice(None),) + i] = value
            if not good:
                self.unconverged += 1
                warnings.warn('a Sommerfeld integral did not reach its '
                              'tolerance (rho = %g, z = %g, zp = %g)'
                              % (rho[i], z, zp), RuntimeWarning, stacklevel=2)
        return out[0], out[1]

    def __call__(self, rho, z, zp):
        """``(G_A, K_Phi)`` at horizontal distance ``rho`` between a
        source at height ``zp`` and an observer at height ``z``."""
        pair = self._pair(z, zp)
        ga, kphi = self.smooth(rho, z, zp)
        return ga + pair.closed(rho, 0), kphi + pair.closed(rho, 1)

    def table(self, z, zp, rho_max, reach=np.inf, tol=1e-6, most=4000):
        """A :class:`Table` of the pair of heights out to ``rho_max``.

        reach : the terms with a path length up to ``reach`` stay apart,
            for a solver to integrate in closed form; the others are
            put back into the tabulated part.
        tol : what the spline interpolates to, against the largest value
            in the table, or ``k0 / (4 pi)`` where that is larger.
        """
        return Table(self, z, zp, rho_max, reach, tol, most)


class Table(object):
    """The two kernels of one pair of heights, against ``rho``.

    ``near[0]`` (for ``G_A``) and ``near[1]`` (for ``K_Phi``) are the
    terms kept apart, each ``(c, k, g)`` as in :meth:`Kernel.taken`.
    ``smooth(rho)`` is the rest of ``(G_A, K_Phi)``, from the spline, and
    ``table(rho)`` the whole kernels. ``rho`` holds the points the
    integrals were computed at.
    """

    def __init__(self, kernel, z, zp, rho_max, reach, tol, most):
        pair = kernel._pair(z, zp)
        self.z, self.zp, self.rho_max = float(z), float(zp), float(rho_max)
        self._pair = pair
        self._keep = [pair.terms[w][2] <= reach for w in (0, 1)]
        self.near = [[a[self._keep[w]].copy() for a in pair.terms[w]]
                     for w in (0, 1)]

        def values(rho):
            ga, kphi = kernel.smooth(rho, z, zp)
            return np.stack([ga + pair.closed(rho, 0, ~self._keep[0]),
                             kphi + pair.closed(rho, 1, ~self._keep[1])], 1)

        def spline(x, y):
            return CubicSpline(x, y, bc_type=((1, np.zeros(2)), 'not-a-knot'))

        count = max(8, int(np.ceil(4.0 * rho_max * kernel.kmax / np.pi)))
        x = np.linspace(0.0, rho_max, count + 1)
        y = values(x)
        todo = np.ones(count, dtype=bool)               # intervals to check
        while todo.any() and len(x) < most:
            mid = 0.5 * (x[:-1] + x[1:])[todo]
            got = values(mid)
            miss = np.abs(spline(x, y)(mid) - got)
            size = np.maximum(np.abs(np.concatenate([y, got])).max(axis=0),
                              kernel.k0 / FOURPI)
            bad = (miss > tol * size).any(axis=1)
            at = np.flatnonzero(todo) + 1
            x, y = np.insert(x, at, mid), np.insert(y, at, got, axis=0)
            todo = np.zeros(len(x) - 1, dtype=bool)
            where = at[bad] + np.arange(len(at))[bad]   # the new points
            todo[where - 1] = todo[where] = True
        self.refined = not todo.any()
        self.rho, self._spline = x, spline(x, y)

    def smooth(self, rho):
        got = self._spline(np.asarray(rho, dtype=np.float64))
        return got[..., 0], got[..., 1]

    def whole(self, rho_min=0.0, tol=1e-6, most=20000):
        """A spline of the whole kernels from ``rho_min`` to ``rho_max``,
        the terms kept apart included: ``spline(rho)[..., 0]`` is ``G_A``
        and ``[..., 1]`` is ``K_Phi``. For the pairs of a solver that are
        far enough apart to need no term in closed form. It interpolates
        to ``tol`` of the value there, or of a thousandth of the largest
        value where that is more.

        ``rho_min`` is above zero where a term kept apart is singular at
        ``rho = 0``, as the source's own is for two equal heights."""
        if rho_min <= 0.0 and any(np.any(self.near[w][2] == 0.0)
                                  for w in (0, 1)):
            raise ValueError('the kernel is singular at rho = 0 for these '
                             'heights: rho_min is above zero')
        if not 0.0 <= rho_min < self.rho_max:
            raise ValueError('rho_min is between 0 and rho_max')

        def values(rho):
            return np.stack(self(rho), 1)

        x = np.unique(np.concatenate([[rho_min],
                                      self.rho[self.rho > rho_min]]))
        y = values(x)
        todo = np.ones(len(x) - 1, dtype=bool)
        while todo.any() and len(x) < most:
            mid = 0.5 * (x[:-1] + x[1:])[todo]
            got = values(mid)
            floor = 1e-3 * np.abs(y).max(axis=0)
            bad = (np.abs(CubicSpline(x, y)(mid) - got)
                   > tol * np.maximum(np.abs(got), floor)).any(axis=1)
            at = np.flatnonzero(todo) + 1
            x, y = np.insert(x, at, mid), np.insert(y, at, got, axis=0)
            todo = np.zeros(len(x) - 1, dtype=bool)
            where = at[bad] + np.arange(len(at))[bad]
            todo[where - 1] = todo[where] = True
        if todo.any():
            warnings.warn('the spline of the whole kernels stopped at %d '
                          'points short of its tolerance' % len(x),
                          RuntimeWarning, stacklevel=2)
        return CubicSpline(x, y)

    def __call__(self, rho):
        ga, kphi = self.smooth(rho)
        return (ga + self._pair.closed(rho, 0, self._keep[0]),
                kphi + self._pair.closed(rho, 1, self._keep[1]))
