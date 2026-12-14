# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Which integral equation tests which piece of a mesh.

The rule (ruled 2026-12-10; docs/prototype_plan.md, Decision 2)
---------------------------------------------------------------
* The EFIE everywhere unless something else is asked for. It is valid on
  every surface, open or closed, and it conserves energy at any mesh.
* The CFIE is asked for piece by piece (``cfie=``), and only a CLOSED
  piece can have it: the MFIE half states that the field inside a closed
  conductor is zero, and an open sheet has no inside. Asking for it on an
  open piece is an error, not a warning, because the wrong answer is
  better conditioned than the right one and converges three times faster
  (``studies/formulation_choice.py``, part A); nothing later would show
  it.
* Closed is necessary, not sufficient. Asking for the CFIE on a closed
  piece draws a warning (:class:`FormulationWarning`) in two cases, both
  measured in ``studies/formulation_choice.py`` with RWG testing at
  lambda/10 and alpha = 0.5:

  - a THIN piece, its two faces under a quarter wavelength of thickness
    apart: 0.6 to 0.9 dB off the normal on a closed plate (part B);
  - a SLENDER piece, five or more times longer than it is thick, when
    the wave that travels along it would lose half a decibel or more.
    The CFIE damps that wave by 0.16 dB for every wavelength of length
    on a rod a third of a wavelength thick and 0.04 dB on one a
    wavelength thick (part D). The loss is second order in the mesh and
    a little under half as large at alpha = 0.8.

* A closed piece left on the EFIE that is thick enough for its interior
  to resonate draws advice to ask for the CFIE. The first interior
  resonance comes at a thickness of 0.47 wavelengths for a cube, 0.58
  for a sphere and 0.59 for a long rod; near each one the EFIE is nearly
  singular and iterates slowly. Advice is in the table only.
* ``print(choice)`` is the table of pieces: open or closed, size in
  wavelengths, equation, and why.
* The CFIE's weight on the EFIE is ``ALPHA = 0.8`` unless another is
  given (ruled 2026-12-11; docs/prototype_plan.md, prototype 6). In the
  fast solver with its near inverse, 0.8 takes about twice the
  iterations of 0.5 and is several times more accurate; the warnings
  above were measured at 0.5 and are given as measured.

Two numbers describe a piece. Its LENGTH is its extent along its longest
principal axis. Its THICKNESS, for a closed piece, is four times its
volume over its area: the diameter of a rod, twice the thickness of a
slab, two thirds of the diameter of a sphere and of the side of a cube.
Unlike a bounding box it does not change when a thin body is bent, so a
bent rod is not mistaken for a fat body. It does not see a flat closed
body's cavity modes, which need only two of the three dimensions to be
half a wavelength: a thin closed plate gets no advice, and is better
meshed as an open sheet.

Junctions (docs/prototype_plan.md, prototype 16). A part fastened to a
body along a line (a fin on a fuselage) is a piece of its own, open,
and the body under it stays closed: what is closed is decided triangle
by triangle (:mod:`surfmesh`). The functions on the junction edges that
join the body to the part have one triangle on each. Such a function is
an EFIE row whatever the body has: the MFIE is not valid on its open
half, and a row cannot weigh its two halves differently, since the
EFIE's charge term is tested with the divergence of the whole function.
The weight is therefore each testing function's own
(:attr:`Formulation.weight`), the CFIE's only where BOTH its triangles
are on pieces that have the CFIE, and a triangle of the body at the
junction has rows of both kinds.

What this does not do: set the weight by region inside one piece (a
closed body one part of which is thin). A weight by function would
allow it; nothing here decides the regions.
"""
import warnings

import numpy as np

ALPHA = 0.8            # the CFIE's weight on the EFIE, where none is given
THIN = 0.25            # thickness (wavelengths) below which a piece is thin
SLENDER = 5.0          # length over thickness from which a piece is slender
RESONANT = 0.45        # thickness from which the interior can resonate
LOSS_TO_WARN = 0.5     # dB lost along a slender piece that draws a warning
# dB lost per wavelength of length at lambda/10, alpha 0.5, by thickness:
# measured at 0.33 and at 0.95 wavelengths; a step between the two, not a law
_RATE = ((0.5, 0.16), (np.inf, 0.044))


class FormulationWarning(UserWarning):
    """The CFIE was asked for where it is valid but inaccurate."""


class Piece(object):
    """One connected piece of a mesh, as the table shows it.

    ``index``, ``closed``, ``triangles``, ``unknowns``; ``length`` and
    ``thickness`` in wavelengths (``thickness`` is None for an open
    piece) and ``edge``, the mesh size, likewise; ``equation`` ('EFIE' or
    'CFIE'), ``why``, and ``advice`` / ``warning`` (text or None).
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)


class Formulation(object):
    """The equation for every piece of ``rwg``'s mesh at wavenumber ``k``.

    Parameters
    ----------
    cfie : which pieces get the CFIE. ``None`` (default): none, the EFIE
        everywhere. A sequence of piece numbers
        (:meth:`surfmesh.TriMesh.components`; pieces are numbered by
        their first triangle). ``'closed'``: every closed piece.
        ``'all'``: every piece, which is an error if one of them is open.
    alpha : the CFIE's weight on the EFIE, ``alpha EFIE + (1 - alpha) eta
        MFIE``. Default: ``ALPHA``, 0.8.

    Attributes
    ----------
    weight : (n,) the weight on the EFIE in each testing function's row:
        ``alpha`` where both its triangles are on CFIE pieces, 1
        elsewhere. The right-hand side is
        ``dense.combine(v_e, v_m, choice.weight)``. The assemblies go by
        this alone.
    tri_weight : (nt,) ``alpha`` for a triangle of a CFIE piece, 1 for
        the others: what the piece was given, not what a row gets.
    joining : how many functions join a CFIE piece to a piece without
        it across a junction, and are EFIE rows for that.
    pieces : list of :class:`Piece`.
    """

    def __init__(self, rwg, k, cfie=None, alpha=ALPHA, _stack=2):
        mesh = rwg.mesh
        self.rwg, self.k, self.alpha = rwg, float(k), float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError('alpha must lie in [0, 1]')
        lam = 2.0 * np.pi / self.k
        label, closed = mesh.components()
        npiece = len(closed)
        if cfie is None:
            ask = np.zeros(0, dtype=np.int64)
        elif isinstance(cfie, str):
            if cfie == 'closed':
                ask = np.flatnonzero(closed)
            elif cfie == 'all':
                ask = np.arange(npiece)
            else:
                raise ValueError("cfie must be None, 'closed', 'all' or a "
                                 "list of piece numbers, not %r" % (cfie,))
        else:
            ask = np.unique(np.asarray(cfie, dtype=np.int64).ravel())
            if len(ask) and (ask[0] < 0 or ask[-1] >= npiece):
                raise ValueError('the mesh has pieces 0 to %d; there is no '
                                 'piece %d' % (npiece - 1,
                                               ask[0] if ask[0] < 0
                                               else ask[-1]))
        pairs, inv, counts, fwd = mesh._edges()
        free = np.bincount(label, weights=(counts[inv] == 1).sum(axis=1),
                           minlength=npiece).astype(np.int64)
        unknowns = np.bincount(rwg.piece, minlength=npiece)
        bad = [int(p) for p in ask if not closed[p]]
        if bad:
            raise ValueError(
                "the CFIE needs a closed surface, and piece%s %s of this "
                "mesh %s open (%d boundary edges, %d of the %d unknowns). "
                "The MFIE half is not valid on an open sheet, and its wrong "
                "answer converges faster than the right one. Leave open "
                "pieces on the EFIE: cfie='closed' asks for the CFIE on "
                "every closed piece, cfie=[...] on the ones listed. If the "
                "piece is meant to be closed, a seam has not been welded "
                "into shared vertices."
                % ('s' if len(bad) > 1 else '',
                   ', '.join(str(p) for p in bad),
                   'are' if len(bad) > 1 else 'is',
                   int(free[bad].sum()), int(unknowns[bad].sum()), rwg.n))
        volume = mesh.piece_volumes()
        inward = np.bincount(label, weights=mesh.inward(), minlength=npiece)
        turned = [int(p) for p in ask if inward[p] > 0]
        if turned:
            raise ValueError('closed piece %s has inward normals, which the '
                             'MFIE cannot use; call mesh.orient()'
                             % ', '.join(str(p) for p in turned))
        area = np.bincount(label, weights=mesh.area, minlength=npiece)
        ntri = np.bincount(label, minlength=npiece)
        wants = np.zeros(npiece, dtype=bool)
        wants[ask] = True
        self.pieces = []
        for p in range(npiece):
            pts = mesh.v[np.unique(mesh.t[label == p])]
            pts = pts - pts.mean(axis=0)
            axes = np.linalg.eigh(pts.T @ pts)[1]
            length = np.ptp(pts @ axes, axis=0).max() / lam
            edge = np.sqrt(2.0 * area[p] / ntri[p]) / lam
            thick = 4.0 * abs(volume[p]) / area[p] / lam if closed[p] else None
            advice = warning = None
            if not closed[p]:
                why = 'open: the EFIE is the only valid equation'
            elif not wants[p]:
                why = 'the default'
                if thick >= RESONANT:
                    why = 'the default; see the advice'
                    advice = (
                        'piece %d is closed and %.2f wavelengths thick, '
                        'enough for its interior to resonate (from 0.47 for '
                        'a cube, 0.58 for a sphere, 0.59 for a long rod). '
                        'Near a resonance the EFIE is nearly singular and '
                        'iterates slowly; the CFIE has none: cfie=[%d].'
                        % (p, thick, p))
            else:
                why = 'asked for'
                rate = next(r for t, r in _RATE if thick < t)
                loss = rate * length * (10.0 * edge) ** 2
                if thick < THIN:
                    warning = (
                        'the CFIE was asked for on piece %d, which is closed '
                        'but only %.2f wavelengths thick. With RWG testing '
                        'the CFIE is 0.6 to 0.9 dB off away from the normal '
                        'on a closed plate that thin at lambda/10 (0.3 to '
                        '0.4 dB at lambda/20), measured at alpha = 0.5. The '
                        'EFIE is accurate there.'
                        % (p, thick))
                elif length >= SLENDER * thick and loss >= LOSS_TO_WARN:
                    warning = (
                        'the CFIE was asked for on piece %d, which is '
                        '%.1f wavelengths long and %.2f thick. The CFIE '
                        'damps a wave travelling along a slender body: '
                        'expect about %.1f dB lost over this length at this '
                        'mesh (lambda/%.0f) and alpha = 0.5, a little under '
                        'half of that at alpha = 0.8. The EFIE does not '
                        'damp it.' % (p, length, thick, loss, 1.0 / edge))
                if warning:
                    why = 'asked for; see the warning'
            self.pieces.append(Piece(
                index=p, closed=bool(closed[p]), triangles=int(ntri[p]),
                unknowns=int(unknowns[p]), length=float(length),
                thickness=thick, edge=float(edge),
                equation='CFIE' if wants[p] else 'EFIE', why=why,
                advice=advice, warning=warning))
        self.tri_weight = np.where(wants[label], self.alpha, 1.0)
        wp, wm = wants[label[rwg.tri_p]], wants[label[rwg.tri_m]]
        self.weight = np.where(wp & wm, self.alpha, 1.0)
        self.joining = int(np.sum(wp != wm))
        for piece in self.pieces:
            if piece.warning:
                warnings.warn(piece.warning, FormulationWarning,
                              stacklevel=_stack)

    @property
    def warnings(self):
        return [p.warning for p in self.pieces if p.warning]

    @property
    def advice(self):
        return [p.advice for p in self.pieces if p.advice]

    def __str__(self):
        lam = 2.0 * np.pi / self.k
        out = ['pieces of the mesh at a wavelength of %.4g m (lengths in '
               'wavelengths)' % lam,
               'piece  surface  triangles  unknowns   length  thickness  '
               'equation  why']
        for p in self.pieces:
            thick = '%9.2f' % p.thickness if p.closed else '        -'
            eq = p.equation
            if eq == 'CFIE':
                eq = 'CFIE %.2g' % self.alpha
            out.append('%5d  %-7s  %9d  %8d  %7.2f  %s  %-8s  %s'
                       % (p.index, 'closed' if p.closed else 'open',
                          p.triangles, p.unknowns, p.length, thick, eq,
                          p.why))
        if self.joining:
            out.append('%d function%s on junction edges join%s a CFIE piece '
                       'to a piece without it, and %s tested with the EFIE'
                       % (self.joining, '' if self.joining == 1 else 's',
                          's' if self.joining == 1 else '',
                          'is' if self.joining == 1 else 'are'))
        out += ['advice: ' + text for text in self.advice]
        out += ['WARNING: ' + text for text in self.warnings]
        return '\n'.join(out)
