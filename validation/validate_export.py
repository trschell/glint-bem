# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Files for ParaView (``export.py``): what is in them.

The files are read back here by a reader of this validator's own,
written from the VTK file format's description and sharing nothing with
the writer. (That VTK and ParaView themselves read the files is gated in
``validate_export_vtk.py`` and ``validate_export_paraview.py``.)

Gates
-----
1. The file. Points, triangles and four-sided cells, and arrays of every
   kind (numbers, vectors, whole numbers, yes or no, complex ones, a
   name that XML has to have escaped) come back to the last bit; in
   single precision, rounded to it. A complex array is three: ``_re``,
   ``_im`` and ``_abs``. The file's text is well-formed XML, the counts
   in it are the arrays', and the blocks of numbers lie end to end up
   to the closing lines.
2. A mesh. Vertices shared and triangles as the mesh has them, each with
   its shape, its area, its piece, whether that is closed, and how many
   of its edges are free and how many junctions: on a plate, a fin on a
   plate and a box with a fin. A mesh with triangles on top of each
   other is written without the pieces.
3. A current, from the file alone. Three points a triangle, at its
   corners. At both ends of every edge of every triangle, the current's
   component out across that edge is the sum of the edge's functions'
   coefficients with their signs there (one at a plain edge, two at a
   junction, none at a free one), which with the current lying in the
   triangle fixes it at every corner; so the file holds the basis's own
   current. The triangle's value is the functions' at its centroid, its
   divergence times its area is what leaves it across its edges, the
   charge is the divergence over ``-j w`` and adds up to nothing over
   the mesh, and ``_abs`` is the size of ``_re`` and ``_im`` together.
   Written without the split, the same per triangle on the mesh's own
   vertices. Two solutions by name are each as when written alone.
4. A cycle. The ``.pvd`` file names every step with its angle; the step
   at 0 is ``_re``, the one at 90 degrees ``-_im``, and the mean square
   over the steps is half of ``_abs`` squared. From step to step the
   charge of each triangle changes by what flows into it, which is the
   time convention and the sign of the charge seen from the files.
5. A pattern. The point of each direction at its radius from the centre
   along ``farfield.directions``, four-sided cells that face outward,
   the arrays carried, and the seam closed when ``phi`` ends a turn on.
6. Refusals, each a ``ValueError``: an array of the wrong length, a
   number that is not finite, two arrays of one name, text for numbers,
   a cell with a missing point, a radius below zero, coefficients of
   the wrong number.
"""
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

import farfield as ff
import export
import surfmesh as tm
from dense import C0
from junction_shapes import box_fin, tee

rng = np.random.default_rng(5)
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


# ---- a reader of its own -----------------------------------------------------
KINDS = {'Float64': '<f8', 'Float32': '<f4', 'Int64': '<i8', 'Int32': '<i4',
         'UInt8': '<u1'}


class Read(object):
    """A ``.vtp`` file as the format describes it: the text up to the
    appended data is XML; each array names its type, its components and
    where its block starts after the underscore; a block is its length
    in bytes as an 8-byte whole number, and then its numbers."""

    def __init__(self, path):
        with open(path, 'rb') as fh:
            raw = fh.read()
        mark = b'<AppendedData encoding="raw">'
        cut = raw.index(mark)
        self.root = ET.fromstring(raw[:cut] + mark + b'</AppendedData>'
                                  + b'</VTKFile>')
        base = raw.index(b'_', cut) + 1
        self.tail = raw[-len(b'\n</AppendedData>\n</VTKFile>\n'):]
        piece = self.root.find('PolyData/Piece')
        self.counts = (int(piece.get('NumberOfPoints')),
                       int(piece.get('NumberOfPolys')))
        self.end, self.gaps = base, 0

        def take(el):
            at = base + int(el.get('offset'))
            size = int(np.frombuffer(raw, '<u8', 1, at)[0])
            a = np.frombuffer(raw, KINDS[el.get('type')],
                              size // np.dtype(KINDS[el.get('type')]).itemsize,
                              at + 8)
            self.gaps += at != self.end
            self.end = at + 8 + size
            comps = el.get('NumberOfComponents')
            return a.reshape(-1, int(comps)) if comps else a

        def group(where):
            found = self.root.find(where)
            return ({} if found is None else
                    {el.get('Name'): take(el) for el in found})

        self.field = group('PolyData/FieldData')
        self.points = take(piece.find('Points/DataArray'))
        polys = group('PolyData/Piece/Polys')
        self.flat, self.offsets = polys['connectivity'], polys['offsets']
        self.point = group('PolyData/Piece/PointData')
        self.cell = group('PolyData/Piece/CellData')
        self.whole = (self.end == len(raw) - len(self.tail)
                      and self.gaps == 0
                      and self.tail == b'\n</AppendedData>\n</VTKFile>\n')

    def cells(self, m):
        ok = np.array_equal(self.offsets, m * np.arange(1, len(self.offsets)
                                                        + 1))
        return self.flat.reshape(-1, m) if ok else None

    def sound(self):
        return (self.whole and self.root.tag == 'VTKFile'
                and self.root.get('type') == 'PolyData'
                and self.root.get('byte_order') == 'LittleEndian'
                and self.root.get('header_type') == 'UInt64'
                and self.counts == (len(self.points), len(self.offsets)))

    def complex(self, where, name):
        d = getattr(self, where)
        return d[name + '_re'] + 1j * d[name + '_im']


def refused(call, *args, **kw):
    try:
        call(*args, **kw)
    except ValueError:
        return True
    return False


work = tempfile.mkdtemp(prefix='glint_pv_')
try:
    def out(name):
        return os.path.join(work, name)

    # ---- 1: the file ---------------------------------------------------------
    pts = rng.normal(size=(40, 3))
    tri = rng.integers(0, 40, size=(25, 3))
    quad = rng.integers(0, 40, size=(11, 4))
    odd = 'a<b & "c"'
    cell = {'number': rng.normal(size=25), 'vector': rng.normal(size=(25, 3)),
            'whole': rng.integers(-9, 9, size=25), 'yes': rng.random(25) < 0.5,
            'wave': rng.normal(size=25) + 1j * rng.normal(size=25),
            'field': rng.normal(size=(25, 3)) + 1j * rng.normal(size=(25, 3)),
            odd: rng.normal(size=25)}
    point = {'height': pts[:, 2].copy(), 'pair': rng.normal(size=(40, 2))}
    field = {'frequency': 1.5e9, 'three': [1.0, 2.0, 3.0]}
    path = export.write_vtp(out('plain'), pts, tri, cell, point, field)
    r = Read(path)
    same = (np.array_equal(r.points, pts) and np.array_equal(r.cells(3), tri)
            and r.points.dtype == np.float64 and r.flat.dtype == np.int64)
    check('points and triangles to the last bit, .vtp put on',
          path == out('plain.vtp') and r.sound() and same)
    check('arrays of every kind to the last bit',
          np.array_equal(r.cell['number'], cell['number'])
          and np.array_equal(r.cell['vector'], cell['vector'])
          and np.array_equal(r.cell['whole'], cell['whole'])
          and r.cell['whole'].dtype == np.int64
          and np.array_equal(r.cell['yes'], cell['yes'])
          and r.cell['yes'].dtype == np.uint8
          and np.array_equal(r.cell[odd], cell[odd])
          and np.array_equal(r.point['height'], point['height'])
          and np.array_equal(r.point['pair'], point['pair'])
          and np.array_equal(r.field['frequency'], [1.5e9])
          and np.array_equal(r.field['three'], [1.0, 2.0, 3.0]),
          '%d arrays a cell, %d a point' % (len(r.cell), len(r.point)))
    size = np.sqrt(np.sum(np.abs(cell['field']) ** 2, axis=1))
    check('a complex array as _re, _im and _abs',
          np.array_equal(r.complex('cell', 'wave'), cell['wave'])
          and np.array_equal(r.cell['wave_abs'], np.abs(cell['wave']))
          and np.array_equal(r.complex('cell', 'field'), cell['field'])
          and np.array_equal(r.cell['field_abs'], size)
          and 'wave' not in r.cell and 'field' not in r.cell)
    r = Read(export.write_vtp(out('single.vtp'), pts, quad, None, point,
                                single=True))
    check('single precision: arrays rounded to it, points not',
          r.sound() and np.array_equal(r.points, pts)
          and np.array_equal(r.cells(4), quad)
          and r.point['height'].dtype == np.float32
          and np.array_equal(r.point['height'], pts[:, 2].astype(np.float32))
          and not r.cell and not r.field)

    # ---- 2: a mesh -----------------------------------------------------------
    A = 1.0
    for name, mesh in (('a plate', tm.plate(A, A, 4, 3)),
                       ('a fin on a plate', tee(A, 4)),
                       ('a box with a fin', box_fin(A, 4))):
        r = Read(export.write_mesh(out('mesh'), mesh,
                                     cell={'mine': np.arange(mesh.nt)}))
        pairs, inv, counts, fwd = mesh._edges()
        label, closed = mesh.components()
        check('%s: its vertices, triangles and what they carry' % name,
              r.sound() and np.array_equal(r.points, mesh.v)
              and np.array_equal(r.cells(3), mesh.t)
              and np.array_equal(r.cell['shape'], mesh.quality())
              and np.array_equal(r.cell['area'], mesh.area)
              and np.array_equal(r.cell['piece'], label)
              and np.array_equal(r.cell['closed'], closed[label])
              and np.array_equal(r.cell['mine'], np.arange(mesh.nt))
              and int(r.cell['free_edges'].sum()) == int((counts == 1).sum())
              and int(r.cell['junction_edges'].sum())
              == int((counts * (counts > 2)).sum()),
              '%d free edges, %d triangles at junctions'
              % (r.cell['free_edges'].sum(), r.cell['junction_edges'].sum()))
    flap = tm.TriMesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 0],
                                [0, 0, 1]], float),
                      np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]))
    r = Read(export.write_mesh(out('flap'), flap))
    check('triangles on top of each other: written, without pieces',
          refused(flap.components) and r.sound() and 'piece' not in r.cell
          and np.array_equal(r.cell['junction_edges'], [1, 1, 1]))

    # ---- 3: a current --------------------------------------------------------
    K0 = 2 * np.pi / 0.7
    for name, mesh in (('a sphere', tm.icosphere(0.4, 3)),
                       ('a fin on a plate', tee(A, 6)),
                       ('a box with a fin', box_fin(A, 4))):
        rwg = tm.RWG(mesh)
        coef = rng.normal(size=rwg.n) + 1j * rng.normal(size=rwg.n)
        r = Read(export.write_current(out('current'), rwg, coef, K0))
        nt = mesh.nt
        corners = r.points.reshape(nt, 3, 3)
        check('%s: three points a triangle, its corners' % name,
              r.sound() and np.array_equal(corners, mesh.v[mesh.t])
              and np.array_equal(r.cells(3), np.arange(3 * nt).reshape(nt, 3)))
        cur = r.complex('point', 'J').reshape(nt, 3, 3)
        # across edge i (opposite corner i), out of the triangle, in its plane
        worst, lifted, leaving = 0.0, 0.0, np.zeros(nt, dtype=complex)
        for i in range(3):
            a, b = corners[:, (i + 1) % 3], corners[:, (i + 2) % 3]
            along = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
            across = np.cross(along, mesh.normal)
            f = rwg.tri_fun[:, i]
            want = np.sum(np.where(f >= 0, coef[np.maximum(f, 0)], 0.0)
                          * rwg.tri_sign[:, i], axis=1)
            for end in ((i + 1) % 3, (i + 2) % 3):
                got = np.einsum('nk,nk->n', cur[:, end], across)
                worst = max(worst, np.abs(got - want).max())
            leaving += want * np.linalg.norm(b - a, axis=1)
            lifted = max(lifted, np.abs(np.einsum('nk,nk->n', cur[:, i],
                                                  mesh.normal)).max())
        free = (rwg.tri_fun[:, :, 0] < 0).sum()
        check('... across every edge, what the functions there carry',
              worst < 1e-12 and lifted < 1e-12,
              '%.1e, out of the plane %.1e; %d free edges, %d junction '
              'functions' % (worst, lifted, free, rwg.junction.sum()))
        div = r.complex('cell', 'divJ')
        charge = r.complex('cell', 'charge')
        # at the centroid, from the functions themselves: each is its
        # coefficient times l / 2A times the vector from its far corner
        middle = np.zeros((nt, 3), dtype=complex)
        for i in range(3):
            f = rwg.tri_fun[:, i]
            amp = np.sum(np.where(f >= 0, coef[np.maximum(f, 0)], 0.0)
                         * rwg.tri_sign[:, i], axis=1)
            side = np.linalg.norm(corners[:, (i + 2) % 3]
                                  - corners[:, (i + 1) % 3], axis=1)
            middle += ((amp * side / (2.0 * mesh.area))[:, None]
                       * (mesh.centroid - corners[:, i]))
        err = (np.abs(r.complex('cell', 'J') - middle).max(),
               np.abs(div * mesh.area - leaving).max(),
               np.abs(charge - div / (-1j * K0 * C0)).max()
               / np.abs(charge).max(),
               abs(np.sum(charge * mesh.area))
               / np.sum(np.abs(charge) * mesh.area))
        check('... the mean, the divergence, the charge, no net charge',
              max(err) < 1e-12, '%.1e, %.1e, %.1e and %.1e' % err)
        pj = r.complex('point', 'J')
        check('... _abs, the wavenumber and the frequency',
              np.allclose(r.point['J_abs'],
                          np.sqrt(np.sum(np.abs(pj) ** 2, axis=1)),
                          rtol=1e-14, atol=0)
              and np.array_equal(r.cell['divJ_abs'], np.abs(div))
              and np.array_equal(r.field['wavenumber'], [K0])
              and np.array_equal(r.field['frequency'],
                                 [K0 * C0 / (2 * np.pi)])
              and np.array_equal(r.cell['shape'], mesh.quality()))
        s = Read(export.write_current(out('shared'), rwg, coef, K0,
                                        split=False))
        check('... without the split: the same on the mesh\'s vertices',
              s.sound() and np.array_equal(s.points, mesh.v)
              and np.array_equal(s.cells(3), mesh.t) and not s.point
              and sorted(s.cell) == sorted(r.cell)
              and all(np.array_equal(s.cell[n], r.cell[n]) for n in r.cell))
    other = rng.normal(size=rwg.n) + 1j * rng.normal(size=rwg.n)
    two = Read(export.write_current(out('two'), rwg,
                                      {'H': coef, 'V': other}, K0))
    one = Read(export.write_current(out('one'), rwg, other, K0))
    check('two solutions by name: each as when written alone',
          two.sound()
          and np.array_equal(two.point['J_H_re'], r.point['J_re'])
          and np.array_equal(two.point['J_V_im'], one.point['J_im'])
          and np.array_equal(two.cell['divJ_V_abs'], one.cell['divJ_abs'])
          and np.array_equal(two.cell['charge_H_re'], r.cell['charge_re'])
          and 'J_re' not in two.point)
    r = Read(export.write_current(out('nok'), rwg, coef))
    check('without a wavenumber: no charge, nothing of the file\'s own',
          r.sound() and 'divJ_re' in r.cell and 'charge_re' not in r.cell
          and not r.field)

    # ---- 4: a cycle ----------------------------------------------------------
    STEPS = 8
    full = Read(export.write_current(out('ref'), rwg, coef, K0, single=True))
    pvd = export.write_cycle(out('turn'), rwg, coef, K0, steps=STEPS)
    sets = ET.parse(pvd).getroot().findall('Collection/DataSet')
    angles = [float(d.get('timestep')) for d in sets]
    files = [d.get('file') for d in sets]
    frames = [Read(os.path.join(work, f)) for f in files]
    check('a cycle: a .pvd file that names each step with its angle',
          pvd == out('turn.pvd') and ET.parse(pvd).getroot().get('type')
          == 'Collection' and angles == [45.0 * i for i in range(STEPS)]
          and files == ['turn_%03d.vtp' % i for i in range(STEPS)]
          and all(f.sound() for f in frames)
          and [float(f.field['phase'][0]) for f in frames] == angles)
    peak = np.abs(full.point['J_abs']).max()
    err = (np.abs(frames[0].point['J'] - full.point['J_re']).max() / peak,
           np.abs(frames[2].point['J'] + full.point['J_im']).max() / peak,
           np.abs(frames[2].cell['charge'] + full.cell['charge_im']).max()
           / np.abs(full.cell['charge_abs']).max())
    square = np.mean([np.sum(f.point['J'].astype(float) ** 2, axis=1)
                      for f in frames], axis=0)
    err += (np.abs(square - 0.5 * full.point['J_abs'].astype(float) ** 2).max()
            / peak ** 2,)
    check('... _re at 0, -_im at 90 degrees, mean square half of _abs^2',
          max(err) < 1e-6 and frames[0].point['J'].dtype == np.float32,
          '%.1e, %.1e, %.1e and %.1e' % err)
    # charge is kept as time goes: its rate of change is what flows in.
    # Between the steps on either side of one, 45 degrees off, a sine
    # changes by 2 sin 45 times its rate a radian there.
    rate = (K0 * C0 * (frames[3].cell['charge'].astype(float)
                       - frames[1].cell['charge'].astype(float))
            / (2.0 * np.sin(np.radians(45.0))))
    flow = frames[2].cell['divJ'].astype(float)
    err = np.abs(rate + flow).max() / np.abs(full.cell['divJ_abs']).max()
    check('... and from step to step the charge grows by what flows in',
          err < 1e-5, '%.1e' % err)

    # ---- 5: a pattern --------------------------------------------------------
    theta = np.radians(np.arange(0.0, 181.0, 15.0))
    phi = np.radians(np.arange(0.0, 361.0, 30.0))
    level = 1.0 + rng.random((len(theta), len(phi)))
    level[:, -1] = level[:, 0]
    far = (rng.normal(size=level.shape + (3,))
           + 1j * rng.normal(size=level.shape + (3,)))
    centre = np.array([0.3, -0.2, 0.1])
    r = Read(export.write_pattern(out('pattern'), theta, phi, level,
                                    {'level': level, 'F': far}, centre))
    rhat = ff.directions(theta[:, None], phi[None, :])[0]
    want = centre + level[..., None] * rhat
    grid = r.points.reshape(len(theta), len(phi), 3)
    q = r.cells(4)
    mid = r.points[q].mean(axis=1) - centre
    normal = np.cross(r.points[q[:, 2]] - r.points[q[:, 0]],
                      r.points[q[:, 3]] - r.points[q[:, 1]])
    check('a pattern: each direction at its radius from the centre',
          r.sound() and np.abs(grid - want).max() < 1e-15
          and len(q) == (len(theta) - 1) * (len(phi) - 1)
          and np.all(np.einsum('nk,nk->n', normal, mid) > 0),
          '%d points, %d cells, all facing out' % (len(r.points), len(q)))
    check('... what it carries, and the seam closed a full turn on',
          np.array_equal(r.point['level'], level.ravel())
          and np.array_equal(r.complex('point', 'F'), far.reshape(-1, 3))
          and np.array_equal(r.point['radius'], level.ravel())
          and np.array_equal(r.point['theta'].reshape(level.shape)[:, 0],
                             theta)
          and np.array_equal(r.point['phi'].reshape(level.shape)[0], phi)
          and np.abs(grid[:, 0] - grid[:, -1]).max() < 1e-15)
    r = Read(export.write_pattern(out('ball'), theta, phi, 2.0))
    check('one radius for all: a sphere',
          np.abs(np.linalg.norm(r.points, axis=1) - 2.0).max() < 1e-15)

    # ---- 6: refusals ---------------------------------------------------------
    check('refused: an array of the wrong length',
          refused(export.write_vtp, out('x'), pts, tri, {'a': np.ones(24)})
          and refused(export.write_vtp, out('x'), pts, tri, None,
                      {'a': np.ones(25)})
          and refused(export.write_mesh, out('x'), mesh,
                      {'a': np.ones((mesh.nt, 2, 2))}))
    bad = np.ones(25)
    bad[3] = np.nan
    check('refused: a number that is not finite',
          refused(export.write_vtp, out('x'), pts, tri, {'a': bad})
          and refused(export.write_vtp, out('x'), pts * np.inf, tri))
    check('refused: two arrays of one name, text for numbers',
          refused(export.write_vtp, out('x'), pts, tri,
                  {'a': np.ones(25) + 1j, 'a_re': np.ones(25)})
          and refused(export.write_vtp, out('x'), pts, tri,
                      {'a': np.array(['no'] * 25)}))
    check('refused: a cell with a missing point',
          refused(export.write_vtp, out('x'), pts, tri + 20)
          and refused(export.write_vtp, out('x'), pts, -tri - 1))
    check('refused: a radius below zero, a pattern of the wrong shape',
          refused(export.write_pattern, out('x'), theta, phi, level - 1.5)
          and refused(export.write_pattern, out('x'), theta, phi, 1.0,
                      {'a': level[:-1]}))
    check('refused: coefficients of the wrong number, steps without files',
          refused(export.write_current, out('x'), rwg, coef[:-1])
          and refused(export.write_current, out('x'), rwg,
                      np.stack([coef, coef], axis=1))
          and refused(export.write_series, out('x'), ['a.vtp'], [1, 2])
          and refused(export.write_series, out('x'), [], []))
finally:
    shutil.rmtree(work, ignore_errors=True)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
