# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Files for ParaView (``export.py``), read by VTK.

Needs the ``vtk`` package for Python (the library ParaView is built on);
SKIPs without it. What is in the files is gated without it in
``validate_export.py``; here VTK's own reader is asked what it finds.

Gates
-----
1. VTK's reader for XML PolyData takes each kind of file without a
   complaint and finds the points, the cells (triangles, and four-sided
   ones for a pattern) and every array, by name and to the last bit,
   in double and in single precision.
2. VTK's own count of free and junction edges (its Feature Edges
   filter, which goes by the shared points) is the mesh's: the rim of a
   plate, the foot of a fin, none on a closed box; and on a current
   written with three points a triangle every edge is free, as it must
   be.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

import export
import surfmesh as tm
from junction_shapes import box_fin, tee

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
except ImportError:
    print('SKIP: the vtk package for Python is not installed')
    sys.exit(0)

rng = np.random.default_rng(6)
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


class Loud(object):
    """Collects what VTK complains of, in place of its printing it."""

    def __init__(self):
        self.seen = 0
        self.window = vtk.vtkStringOutputWindow()
        vtk.vtkOutputWindow.SetInstance(self.window)

    def new(self):
        text = self.window.GetOutput()
        fresh, self.seen = text[self.seen:], len(text)
        return fresh.strip()


loud = Loud()


def read(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    data = reader.GetOutput()

    def arrays(group):
        return {group.GetArrayName(i): vtk_to_numpy(group.GetArray(i))
                for i in range(group.GetNumberOfArrays())}

    polys = data.GetPolys()
    return dict(
        points=vtk_to_numpy(data.GetPoints().GetData())
        if data.GetNumberOfPoints() else np.zeros((0, 3)),
        flat=vtk_to_numpy(polys.GetConnectivityArray()),
        offsets=vtk_to_numpy(polys.GetOffsetsArray()),
        point=arrays(data.GetPointData()), cell=arrays(data.GetCellData()),
        field=arrays(data.GetFieldData()), data=data, said=loud.new())


def same(got, want):
    return (sorted(got) == sorted(want)
            and all(got[n].dtype == want[n].dtype
                    and np.array_equal(got[n], want[n]) for n in want))


def edges(data, free, junction):
    f = vtk.vtkFeatureEdges()
    f.SetInputData(data)
    f.SetBoundaryEdges(free)
    f.SetNonManifoldEdges(junction)
    f.SetFeatureEdges(0)
    f.SetManifoldEdges(0)
    f.Update()
    return f.GetOutput().GetNumberOfCells()


work = tempfile.mkdtemp(prefix='glint_pvtk_')
try:
    def out(name):
        return os.path.join(work, name)

    # ---- 1: what VTK finds ---------------------------------------------------
    pts = rng.normal(size=(40, 3))
    tri = rng.integers(0, 40, size=(25, 3))
    odd = 'a<b & "c"'
    cell = {'number': rng.normal(size=25), 'vector': rng.normal(size=(25, 3)),
            'whole': rng.integers(-9, 9, size=25),
            'yes': (rng.random(25) < 0.5).astype(np.uint8),
            odd: rng.normal(size=25)}
    point = {'height': pts[:, 2].copy(), 'pair': rng.normal(size=(40, 2))}
    field = {'frequency': np.array([1.5e9]), 'three': np.array([1., 2., 3.])}
    r = read(export.write_vtp(out('plain'), pts, tri, cell, point, field))
    check('VTK reads points, triangles and every array, by name',
          not r['said'] and np.array_equal(r['points'], pts)
          and r['points'].dtype == np.float64
          and np.array_equal(r['flat'].reshape(-1, 3), tri)
          and np.array_equal(r['offsets'], 3 * np.arange(26))
          and same(r['cell'], cell) and same(r['point'], point)
          and same(r['field'], field)
          and r['data'].GetCell(0).GetCellType() == vtk.VTK_TRIANGLE,
          r['said'][:60])
    r = read(export.write_vtp(out('single'), pts, tri, cell, point,
                                single=True))
    as32 = {n: (a.astype(np.float32) if a.dtype == np.float64 else a)
            for n, a in cell.items()}
    check('... and in single precision',
          not r['said'] and np.array_equal(r['points'], pts)
          and same(r['cell'], as32), r['said'][:60])
    mesh = tee(1.0, 6)
    rwg = tm.RWG(mesh)
    coef = rng.normal(size=rwg.n) + 1j * rng.normal(size=rwg.n)
    k0 = 2 * np.pi / 0.7
    r = read(export.write_current(out('current'), rwg, coef, k0))
    corner = rwg.current_at(coef, np.eye(3)).reshape(-1, 3)
    check('VTK reads a current: three points a triangle, J at each',
          not r['said'] and np.array_equal(r['points'],
                                           mesh.v[mesh.t].reshape(-1, 3))
          and np.array_equal(r['flat'], np.arange(3 * mesh.nt))
          and np.array_equal(r['point']['J_re'], corner.real)
          and np.array_equal(r['point']['J_im'], corner.imag)
          and r['data'].GetPointData().GetArray('J_re')
          .GetNumberOfComponents() == 3
          and np.array_equal(r['field']['wavenumber'], [k0])
          and 'charge_abs' in r['cell'] and 'piece' in r['cell'],
          r['said'][:60])
    free_split = edges(r['data'], 1, 0)
    theta = np.radians(np.arange(0.0, 181.0, 15.0))
    phi = np.radians(np.arange(0.0, 361.0, 30.0))
    level = 1.0 + rng.random((len(theta), len(phi)))
    r = read(export.write_pattern(out('pattern'), theta, phi, level,
                                    {'level': level}))
    check('VTK reads a pattern: four-sided cells, what it carries',
          not r['said'] and len(r['points']) == level.size
          and np.array_equal(r['offsets'], 4 * np.arange(len(theta) * 12
                                                         - 12 + 1))
          and r['data'].GetCell(0).GetCellType() == vtk.VTK_QUAD
          and np.array_equal(r['point']['level'], level.ravel()),
          r['said'][:60])

    # ---- 2: VTK's own count of edges ----------------------------------------
    for name, m in (('a plate', tm.plate(1.0, 1.0, 4, 3)),
                    ('a fin on a plate', mesh),
                    ('a box with a fin', box_fin(1.0, 4)),
                    ('a closed box', tm.box(1.0, 1.0, 1.0, 3))):
        counts = m._edges()[2]
        r = read(export.write_mesh(out('mesh'), m))
        got = (edges(r['data'], 1, 0), edges(r['data'], 0, 1))
        check("%s: VTK's free and junction edges are the mesh's" % name,
              not r['said'] and got == (int((counts == 1).sum()),
                                        int((counts > 2).sum())),
              '%d and %d' % got)
    check('... and on a current every edge is free, 3 a triangle',
          free_split == 3 * mesh.nt, '%d' % free_split)
finally:
    shutil.rmtree(work, ignore_errors=True)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
