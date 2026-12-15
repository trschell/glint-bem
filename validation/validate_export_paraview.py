# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Files for ParaView (``export.py``), opened by ParaView.

Needs ``pvpython``, the Python that comes with ParaView; SKIPs without
it. ParaView is asked, without drawing anything, what it finds in the
files.

Gates
-----
1. A current: ParaView's reader finds the points and triangles, every
   array by name with its number of components, and the least and the
   greatest of each as NumPy has them.
2. A cycle: opened by its ``.pvd`` file, ParaView has the steps on its
   time line at their angles, and at each of them the current of that
   step.
3. A mesh and a pattern: their counts and arrays; ParaView's Feature
   Edges filter counts the mesh's free and junction edges.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import export
import surfmesh as tm
from junction_shapes import tee

if shutil.which('pvpython') is None:
    print('SKIP: pvpython (ParaView) is not installed')
    sys.exit(0)

rng = np.random.default_rng(8)
fails = []


def check(name, ok, detail=''):
    print('%-58s %s  %s' % (name, 'ok  ' if ok else 'FAIL', detail))
    if not ok:
        fails.append(name)


ASK = r'''
import json, sys
from paraview.simple import *


def tell(src):
    src.UpdatePipeline()
    info = src.GetDataInformation()
    out = {'points': info.GetNumberOfPoints(), 'cells': info.GetNumberOfCells()}
    for kind, data in (('point', src.PointData), ('cell', src.CellData),
                       ('field', src.FieldData)):
        out[kind] = {a.GetName(): [a.GetNumberOfComponents()]
                     + [list(a.GetRange(c))
                        for c in range(a.GetNumberOfComponents())]
                     for a in data}
    return out


d = sys.argv[1]
found = {}
found['current'] = tell(XMLPolyDataReader(FileName=[d + '/current.vtp']))
mesh = XMLPolyDataReader(FileName=[d + '/mesh.vtp'])
found['mesh'] = tell(mesh)
for name, free, junction in (('free', 1, 0), ('junction', 0, 1)):
    f = FeatureEdges(Input=mesh)
    f.BoundaryEdges, f.NonManifoldEdges = free, junction
    f.FeatureEdges, f.ManifoldEdges = 0, 0
    f.UpdatePipeline()
    found[name] = f.GetDataInformation().GetNumberOfCells()
found['pattern'] = tell(XMLPolyDataReader(FileName=[d + '/pattern.vtp']))
cycle = PVDReader(FileName=d + '/cycle.pvd')
found['steps'] = [float(x) for x in cycle.TimestepValues]
found['cycle'] = []
for t in found['steps']:
    cycle.UpdatePipeline(t)
    a = cycle.PointData['J']
    found['cycle'].append([list(a.GetRange(c)) for c in range(3)])
with open(d + '/found.json', 'w') as fh:
    json.dump(found, fh)
'''


def ranges(a):
    a = np.asarray(a, dtype=float)
    a = a.reshape(len(a), -1)
    return [a.shape[1]] + [[a[:, c].min(), a[:, c].max()]
                           for c in range(a.shape[1])]


def close(got, want, tol=1e-12):
    got, want = np.array(got[1:]), np.array(want[1:])
    return (got.shape == want.shape
            and np.abs(got - want).max() <= tol * max(np.abs(want).max(),
                                                      1e-300))


work = tempfile.mkdtemp(prefix='glint_pvapp_')
try:
    mesh = tee(1.0, 6)
    rwg = tm.RWG(mesh)
    coef = rng.normal(size=rwg.n) + 1j * rng.normal(size=rwg.n)
    k0 = 2 * np.pi / 0.7
    steps = 6
    theta = np.radians(np.arange(0.0, 181.0, 15.0))
    phi = np.radians(np.arange(0.0, 361.0, 30.0))
    level = 1.0 + rng.random((len(theta), len(phi)))
    export.write_current(os.path.join(work, 'current'), rwg, coef, k0)
    export.write_mesh(os.path.join(work, 'mesh'), mesh)
    export.write_pattern(os.path.join(work, 'pattern'), theta, phi, level,
                           {'level': level})
    export.write_cycle(os.path.join(work, 'cycle'), rwg, coef, k0,
                         steps=steps, single=False)
    with open(os.path.join(work, 'ask.py'), 'w') as fh:
        fh.write(ASK)
    # ParaView's Python is to see ParaView's modules, not these
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    run = subprocess.run(['pvpython', os.path.join(work, 'ask.py'), work],
                         capture_output=True, text=True, timeout=600, env=env)
    answered = os.path.exists(os.path.join(work, 'found.json'))
    check('ParaView opens the files and answers', answered,
          (run.stderr or run.stdout).strip()[-200:] if not answered else '')
    if answered:
        with open(os.path.join(work, 'found.json')) as fh:
            found = json.load(fh)
        # ---- 1: a current ----------------------------------------------------
        corner = rwg.current_at(coef, np.eye(3)).reshape(-1, 3)
        size = np.sqrt(np.sum(np.abs(corner) ** 2, axis=1))
        cur = found['current']
        check('a current: points, triangles, arrays by name',
              cur['points'] == 3 * mesh.nt and cur['cells'] == mesh.nt
              and sorted(cur['point']) == ['J_abs', 'J_im', 'J_re']
              and {'J_re', 'J_im', 'J_abs', 'divJ_re', 'charge_abs', 'shape',
                   'area', 'piece', 'closed', 'free_edges',
                   'junction_edges'} <= set(cur['cell'])
              and sorted(cur['field']) == ['frequency', 'wavenumber'],
              '%d arrays a point, %d a cell' % (len(cur['point']),
                                                len(cur['cell'])))
        check('... their components, their least and greatest',
              close(cur['point']['J_re'], ranges(corner.real))
              and close(cur['point']['J_im'], ranges(corner.imag))
              and close(cur['point']['J_abs'], ranges(size))
              and close(cur['cell']['shape'], ranges(mesh.quality()))
              and close(cur['cell']['area'], ranges(mesh.area))
              and close(cur['field']['wavenumber'], ranges([k0])))
        # ---- 2: a cycle ------------------------------------------------------
        angles = [360.0 * i / steps for i in range(steps)]
        each = [close([3] + got, ranges(
            (corner * np.exp(1j * np.radians(a))).real))
            for got, a in zip(found['cycle'], angles)]
        check('a cycle: its steps on the time line, at their angles',
              found['steps'] == angles, '%s' % found['steps'])
        check('... and at each of them the current of that step',
              len(each) == steps and all(each))
        # ---- 3: a mesh and a pattern -----------------------------------------
        counts = mesh._edges()[2]
        check("a mesh: its counts, and ParaView's free and junction edges",
              found['mesh']['points'] == mesh.nv
              and found['mesh']['cells'] == mesh.nt
              and not found['mesh']['point']
              and found['free'] == int((counts == 1).sum())
              and found['junction'] == int((counts > 2).sum()),
              '%d and %d edges' % (found['free'], found['junction']))
        pat = found['pattern']
        check('a pattern: its counts and what it carries',
              pat['points'] == level.size
              and pat['cells'] == (len(theta) - 1) * (len(phi) - 1)
              and close(pat['point']['level'], ranges(level.ravel()))
              and close(pat['point']['radius'], ranges(level.ravel()))
              and sorted(pat['point']) == ['level', 'phi', 'radius', 'theta'])
finally:
    shutil.rmtree(work, ignore_errors=True)

if fails:
    print('FAIL: %d check(s): %s' % (len(fails), '; '.join(fails)))
    sys.exit(1)
print('PASS')
