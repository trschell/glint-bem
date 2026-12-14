# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Which integral equation goes on which piece of a mesh.

The MFIE, and so the CFIE, is valid only on a surface that bounds a
volume. The rule (src/formulation.py; ruled 2026-12-10): the EFIE
everywhere by default; the CFIE asked for piece by piece; asking for it
on an open piece is an error, not a warning
(``studies/formulation_choice.py`` measures why: the wrong answer
converges faster than the right one); asking for it on a closed piece
that is thin or slender draws a warning with the loss to expect; a closed
piece thick enough to resonate that is left on the EFIE draws advice; and
the table of pieces says all of it.

Gates
-----
1. Pieces. A plate is one open piece, a box one closed piece; bodies
   listed together keep their order; bodies that share only a vertex are
   separate; a box with a triangle missing is open, and so is one whose
   triangle was never welded to its neighbours (the test is topological).
2. ``orient()`` turns every closed piece outward on its own.
3. The guard. The CFIE on an open piece is refused however it is asked
   for (``'cfie'``, ``'mfie'``, ``'both'``, ``cfie='all'``, the piece by
   number), the message names the piece and the way out; a piece that
   does not exist and inward normals are refused too.
4. The default is the EFIE on every piece, closed ones included, bit for
   bit; the CFIE asked for on every piece of a closed mesh is the
   ``'cfie'`` matrix, bit for bit; ``cfie='closed'`` on an open mesh
   asks for nothing. Where the CFIE is asked for and no weight is given
   the weight on the EFIE is 0.8 (ruled 2026-12-11), in ``Formulation``,
   in ``dense.assemble`` and in ``dense.combine`` alike.
5. A box over a plate, 650 unknowns, the CFIE asked for on the box:
   * the plate's rows are the EFIE's, bit for bit, and the box's own
     block is the CFIE matrix of the box alone;
   * the box's MFIE rows must see the plate's currents. The EFIE solution
     satisfies the box's CFIE rows to the discretisation error, and stops
     doing so when the plate's columns are taken out of the MFIE part.
     Measured 2026-12-10: residual 8.0e-2 with them, 2.7e-1 without. At
     2632 unknowns the first falls to 3.9e-2 and the second stays at
     2.7e-1;
   * the two solutions give the same bistatic RCS. Measured: 1.7e-2 rms
     (5.1e-3 at 2632 unknowns).
6. A sphere over a plate, swept through the sphere's cavity resonance
   (ka from 2.70 to 2.80): the EFIE's condition number peaks, and with
   the CFIE on the sphere (at alpha = 0.5) it does not. Measured: EFIE
   34 to 484, CFIE on the sphere 10.6 falling smoothly to 9.3.
7. Thickness and the notes. A piece's thickness is four times its volume
   over its area: the diameter of a rod, two thirds of a sphere's, and
   unchanged when the rod is bent into a quarter circle, where the middle
   side of its bounding box grows from 0.33 to 2.2 wavelengths and would
   call it fat. The 10 mm pole on the EFIE draws nothing;
   asked for the CFIE it draws the warning, with 0.8 dB for the 0.15 m
   pole (0.73 measured) and 6.7 dB for 1.2 m (5.99 measured). A closed
   plate a twentieth of a wavelength thick draws the thin warning. The
   30 mm pole on the EFIE draws advice, and so does a sphere above its
   first resonance; a sphere on the CFIE draws nothing.
"""
import sys

import warnings

import numpy as np
import scipy.linalg as sla

import dense
import excitation as exc
import farfield as ff
import surfmesh as tm
from formulation import Formulation, FormulationWarning

fails = []
K = 2 * np.pi
ETA = dense.ETA0


def check(name, ok, detail=''):
    print('%-62s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def shifted(mesh, dx):
    return tm.TriMesh(mesh.v + np.asarray(dx, dtype=np.float64), mesh.t)


def refuses(rwg, formulation, *words):
    """True if assembling raises a ValueError that has every word."""
    try:
        dense.assemble(rwg, K, formulation=formulation)
    except ValueError as err:
        return all(w in str(err) for w in words)
    return False


def refuses_choice(rwg, cfie, *words):
    try:
        Formulation(rwg, K, cfie=cfie)
    except ValueError as err:
        return all(w in str(err) for w in words)
    return False


def choose(rwg, k, **kw):
    """A Formulation and the warnings it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        choice = Formulation(rwg, k, **kw)
    return choice, [w for w in caught
                    if issubclass(w.category, FormulationWarning)]


# ---- 1: pieces ---------------------------------------------------------------
label, closed = tm.plate(1.0, 1.0, 4, 4).components()
check('a plate is one open piece',
      len(closed) == 1 and not closed[0] and np.all(label == 0))
box = tm.box(0.8, 0.5, 0.3, 4, 3, 2)
label, closed = box.components()
check('a box is one closed piece', len(closed) == 1 and closed[0])
plate = tm.plate(0.8, 0.8, 4, 4, center=(0.0, 0.0, -0.45))
trio = tm.concatenate([box, plate, shifted(box, (2.0, 0.0, 0.0))])
label, closed = trio.components()
want = np.repeat([0, 1, 2], [box.nt, plate.nt, box.nt])
check('box, plate, box: three pieces in order, closed / open / closed',
      np.array_equal(label, want) and closed.tolist() == [True, False, True])
tube = tm.cylinder(0.3, 2.0, 12, 8, caps=False)
check('an open tube is open', not tube.components()[1][0])
tet = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
va = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
vb = np.array([[0, 0, 1.0], [1, 0, 2], [0, 1, 2], [0, 0, 2]])   # shares (0,0,1)
two = tm.TriMesh(np.vstack([va, vb[1:]]),
                 np.vstack([tet, np.where(tet == 0, 3, tet + 3)]))
label, closed = two.components()
check('bodies that share only a vertex are two pieces',
      len(closed) == 2 and closed.all()
      and np.array_equal(label, np.repeat([0, 1], 4)))
holed = tm.TriMesh(box.v, box.t[1:])
check('a box with a triangle missing is open',
      holed.components()[1].tolist() == [False])
loose = tm.TriMesh(np.vstack([box.v, box.v[box.t[0]]]),
                   np.vstack([box.t[1:], [[box.nv, box.nv + 1, box.nv + 2]]]))
label, closed = loose.components()
check('... and so is one with a triangle not welded to its neighbours',
      len(closed) == 2 and not closed.any(),
      '%d pieces, %d boundary edges' % (len(closed), tm.RWG(loose).n_boundary))

# ---- 2: orientation, piece by piece ------------------------------------------
turned = tm.TriMesh(box.v, box.t[:, [0, 2, 1]])
mixed_up = tm.concatenate([turned, plate, shifted(box, (2.0, 0.0, 0.0))])
before = mixed_up.piece_volumes()
after = mixed_up.orient().piece_volumes()
check('orient() turns each closed piece outward on its own',
      before[0] < 0 < before[2] and after[0] > 0 and after[2] > 0
      and abs(after[0] - 0.12) < 1e-14 and abs(after[2] - 0.12) < 1e-14)
rwg = tm.RWG(mixed_up)
check('RWG.on_closed marks the functions of the closed pieces',
      int(rwg.on_closed.sum()) == 2 * tm.RWG(box).n
      and int((~rwg.on_closed).sum()) == tm.RWG(plate).n
      and np.array_equal(rwg.tri_closed, np.repeat([True, False, True],
                                                   [box.nt, plate.nt, box.nt])))

# ---- 3: the guard ------------------------------------------------------------
r_plate = tm.RWG(tm.plate(0.8, 0.8, 4, 4))
r_box = tm.RWG(box)
both = tm.concatenate([box, plate])
r_both = tm.RWG(both)
check("'cfie', 'mfie', 'both' refuse an open mesh",
      refuses(r_plate, 'cfie', 'piece 0', 'open')
      and all(refuses(r_plate, f, 'open') for f in ('mfie', 'both')))
check('... and a mesh with one open piece among closed ones',
      refuses(r_both, 'cfie', 'piece 1', 'open', "cfie='closed'")
      and all(refuses(r_both, f, 'open') for f in ('mfie', 'both')))
check("the open piece is refused by number and under cfie='all'",
      refuses_choice(r_both, [1], 'piece 1', 'open')
      and refuses_choice(r_both, [0, 1], 'piece 1', 'open')
      and refuses_choice(r_both, 'all', 'piece 1', 'open'))
check('a piece that does not exist is refused',
      refuses_choice(r_both, [2], 'no piece 2')
      and refuses_choice(r_both, 'box', 'cfie must be'))
check('a closed piece with inward normals is refused',
      refuses(tm.RWG(turned), 'cfie', 'orient')
      and refuses_choice(tm.RWG(tm.concatenate([turned, plate])), 'closed',
                         'orient'))
check('a Formulation made for another basis or wavenumber is refused',
      refuses(r_plate, Formulation(r_box, K), 'another basis')
      and refuses(r_box, Formulation(r_box, 2 * K), 'wavenumber'))

# ---- 4: the default, and a mesh of one kind ----------------------------------
ze_box = dense.assemble(r_box, K)
default = Formulation(r_box, K)
check('the default is the EFIE on every piece, a closed one included',
      np.all(default.weight == 1.0)
      and default.pieces[0].equation == 'EFIE'
      and np.array_equal(dense.assemble(r_box, K, formulation=default), ze_box)
      and np.array_equal(dense.assemble(r_box, K, formulation='efie'), ze_box))
zc_box = dense.assemble(r_box, K, formulation='cfie', alpha=0.3)
check("the CFIE asked for on a closed mesh is the 'cfie' matrix, bit for bit",
      all(np.array_equal(dense.assemble(
          r_box, K, formulation=Formulation(r_box, K, cfie=c, alpha=0.3)),
          zc_box) for c in ('closed', [0])))
unsaid = Formulation(r_box, K, cfie='all')
pair = np.arange(6.0).reshape(3, 2)
check('no weight given: 0.8 on the EFIE, wherever it is a default',
      unsaid.alpha == 0.8 and np.all(unsaid.weight == 0.8)
      and np.array_equal(dense.assemble(r_box, K, formulation='cfie'),
                         dense.assemble(r_box, K, formulation=unsaid))
      and np.array_equal(dense.combine(pair, 2 * pair),
                         dense.combine(pair, 2 * pair, 0.8)))
nothing = Formulation(r_plate, K, cfie='closed')
check("cfie='closed' on an open mesh asks for nothing: the EFIE matrix",
      np.all(nothing.weight == 1.0)
      and np.array_equal(dense.assemble(r_plate, K, formulation=nothing),
                         dense.assemble(r_plate, K)))

# ---- 5: a box over a plate ---------------------------------------------------
ALPHA = 0.5
fine = tm.box(0.8, 0.5, 0.3, 8, 5, 3)
r_box = tm.RWG(fine)
zc_box = dense.assemble(r_box, K, formulation='cfie', alpha=ALPHA)
r_both = tm.RWG(tm.concatenate(
    [fine, tm.plate(0.8, 0.8, 8, 8, center=(0.0, 0.0, -0.45))]))
ze = dense.assemble(r_both, K, formulation='efie')
choice = Formulation(r_both, K, cfie=[0], alpha=ALPHA)
za = dense.assemble(r_both, K, formulation=choice)
c, o = r_both.piece == 0, r_both.piece == 1
w = choice.weight
check('the weight: alpha on the box, 1 on the plate',
      np.all(w[c] == ALPHA) and np.all(w[o] == 1.0) and c.sum() == r_box.n
      and [p.equation for p in choice.pieces] == ['CFIE', 'EFIE'])
check("the plate's rows are the EFIE's, bit for bit",
      np.array_equal(za[o], ze[o]))
err = rel(za[np.ix_(c, c)], zc_box)
check("the box's own block is the CFIE matrix of the box alone",
      err < 1e-13, 'rel %.1e' % err)

d = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])
p = np.cross(d, [1.0, 0.2, 0.0])
p /= np.linalg.norm(p)
ve, vm = exc.plane_wave(r_both, K, d, p)
rhs = dense.combine(ve, vm, w)
check('combine() takes one weight per row, for one or many columns',
      np.array_equal(rhs[o], ve[o])
      and rel(rhs[c], ALPHA * ve[c] + (1 - ALPHA) * ETA * vm[c]) < 1e-15
      and np.array_equal(dense.combine(np.stack([ve, ve], 1),
                                       np.stack([vm, vm], 1), w)[:, 1], rhs))
i_e = sla.solve(ze, ve)
i_a = sla.solve(za, rhs)
res = za[c] @ i_e - rhs[c]
with_plate = np.linalg.norm(res) / np.linalg.norm(rhs[c])
mfie_part = za[np.ix_(c, o)] - ALPHA * ze[np.ix_(c, o)]
without = np.linalg.norm(res - mfie_part @ i_e[o]) / np.linalg.norm(rhs[c])
check("the EFIE solution satisfies the box's CFIE rows",
      with_plate < 0.12, 'residual %.1e' % with_plate)
check("... only with the plate's currents in the MFIE part",
      without > 2.5 * with_plate, '%.1e without them' % without)
th = np.linspace(0.0, np.pi, 91)
rhat = np.concatenate([ff.directions(th, np.full_like(th, ph))[0]
                       for ph in (0.0, 0.5 * np.pi)])
s_e = ff.rcs(ff.far_field(r_both, i_e, K, rhat))
s_a = ff.rcs(ff.far_field(r_both, i_a, K, rhat))
err = np.sqrt(np.mean((s_a - s_e) ** 2) / np.mean(s_e ** 2))
check('CFIE on the box and the EFIE give the same bistatic RCS', err < 0.03,
      'rms %.1e' % err)

# ---- 6: the cavity resonance of a closed piece -------------------------------
A = 1.0
sphere = tm.icosphere(A, 3)
r_sp = tm.RWG(tm.concatenate([sphere,
                              tm.plate(1.5, 1.5, 4, 4, center=(0, 0, -1.6))]))


def conds(ka):
    k = ka / A
    return (np.linalg.cond(dense.assemble(r_sp, k)),
            np.linalg.cond(dense.assemble(
                r_sp, k,
                formulation=Formulation(r_sp, k, cfie=[0], alpha=0.5))))


scan = np.array([conds(ka) for ka in np.arange(2.70, 2.805, 0.01)])
lo, hi = scan.min(axis=0), scan.max(axis=0)
print("   sphere over a plate, condition number for ka in [2.70, 2.80]: "
      "EFIE %.0f to %.0f, CFIE on the sphere %.1f to %.1f"
      % (lo[0], hi[0], lo[1], hi[1]))
check('the EFIE is nearly singular at the cavity resonance',
      hi[0] > 5 * lo[0], 'x%.0f across the sweep' % (hi[0] / lo[0]))
check('with the CFIE on the sphere it is not: no peak, and monotonic',
      hi[1] < 1.3 * lo[1] and np.all(np.diff(scan[:, 1]) < 0),
      'x%.2f' % (hi[1] / lo[1]))

# ---- 7: thickness, warnings and advice ---------------------------------------
LAM = dense.C0 / 10e9
KX = 2 * np.pi / LAM


def pole(radius, length):
    n_around = max(8, int(round(2 * np.pi * radius / (0.1 * LAM))))
    return tm.cylinder(radius, length, n_around, int(round(length / (0.1 * LAM))))


rod = pole(0.005, 0.30)
straight = Formulation(tm.RWG(rod), KX).pieces[0]
rb = 0.30 / (0.5 * np.pi)                    # bent into a quarter circle
ang = rod.v[:, 2] / rb
bent_mesh = tm.TriMesh(np.stack([(rb + rod.v[:, 0]) * np.cos(ang) - rb,
                                 rod.v[:, 1],
                                 (rb + rod.v[:, 0]) * np.sin(ang)], axis=1),
                       rod.t)
bent = Formulation(tm.RWG(bent_mesh), KX).pieces[0]
box_mid = np.sort(np.ptp(bent_mesh.v, axis=0))[1] / LAM
check('thickness of a rod is its diameter (a little less, for the caps)',
      0.9 < straight.thickness * LAM / 0.010 < 1.0
      and abs(straight.length - 0.30 / LAM) < 0.01,
      '%.3f wavelengths against %.3f' % (straight.thickness, 0.010 / LAM))
check('... and does not change when the rod is bent',
      abs(bent.thickness / straight.thickness - 1) < 0.01 and box_mid > 2.0,
      '%.3f; the middle side of its bounding box is %.1f'
      % (bent.thickness, box_mid))
ball = Formulation(tm.RWG(tm.icosphere(0.5, 4)), 2 * np.pi).pieces[0]
check('thickness of a sphere is two thirds of its diameter',
      abs(ball.thickness - 2.0 / 3.0) < 0.01, '%.3f' % ball.thickness)

quiet, caught = choose(tm.RWG(pole(0.005, 0.15)), KX)
check('the thin pole on the EFIE: no warning and no advice',
      not caught and not quiet.warnings and not quiet.advice)
for length, measured in ((0.15, 0.73), (1.20, 5.99)):
    loud, caught = choose(tm.RWG(pole(0.005, length)), KX, cfie='closed')
    text = loud.warnings[0] if loud.warnings else ''
    words = text.split('expect about ')[-1].split(' dB')[0] if text else 'nan'
    check('the %.2f m pole asked for the CFIE: one warning, with the loss'
          % length,
          len(caught) == 1 and 'slender' in text
          and abs(float(words) / measured - 1) < 0.2
          and 'see the warning' in str(loud),
          '%s dB (measured %.2f)' % (words, measured))
slab, caught = choose(tm.RWG(tm.box(1.0, 1.0, 0.05, 10, 10, 1)), 2 * np.pi,
                      cfie=[0])
check('a closed plate lambda/20 thick asked for the CFIE: the thin warning',
      len(caught) == 1 and 'thick' in slab.warnings[0]
      and slab.pieces[0].thickness < 0.1)
fat, caught = choose(tm.RWG(pole(0.015, 0.30)), KX)
check('the 30 mm pole left on the EFIE: advice, naming the piece to ask for',
      not caught and len(fat.advice) == 1 and 'cfie=[0]' in fat.advice[0]
      and 'advice' in str(fat), 'thickness %.2f' % fat.pieces[0].thickness)
fat_c, caught = choose(tm.RWG(pole(0.015, 0.30)), KX, cfie=[0])
check('... and asked for the CFIE at 10 wavelengths: nothing to say',
      not caught and not fat_c.advice)
big, caught = choose(tm.RWG(tm.icosphere(0.5, 4)), 2 * np.pi)
ok_c, caught_c = choose(tm.RWG(tm.icosphere(0.5, 4)), 2 * np.pi, cfie='all')
check('a sphere a wavelength across: advice on the EFIE, silence on the CFIE',
      len(big.advice) == 1 and not caught and not caught_c
      and not ok_c.advice and not ok_c.warnings)
table = str(choose(r_both, K, cfie=[0])[0]).splitlines()
check('the table has a row for every piece',
      len(table) == 4 and 'closed' in table[2] and 'CFIE' in table[2]
      and 'open' in table[3] and 'EFIE' in table[3])

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
