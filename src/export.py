# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Meshes, currents and patterns as files that ParaView opens.

The files are VTK's XML PolyData (``.vtp``), written here byte for byte:
nothing of VTK is needed to make them. A set of files that belong
together (the steps of a cycle, the frequencies of a sweep) is tied by a
``.pvd`` file, which ParaView opens as one thing with a time slider.
(The module is not called ``paraview``: that is the name of ParaView's
own package for Python, and would hide it.)

What is written
---------------
* :func:`write_mesh`: a mesh as it is, vertices shared, so that
  ParaView's own filters see how the triangles are joined (*Feature
  Edges* draws the free edges and the junctions). Each triangle carries
  its piece, whether that piece is closed, its shape, its area, and how
  many of its edges are free or junctions: what one looks at after an
  import or a remeshing.
* :func:`write_current`: a solution. The current of an RWG basis is
  linear in each triangle and has only its component ACROSS an edge in
  common with the next triangle, so every triangle is written with three
  points of its own and the current at each: what ParaView then draws,
  linear in each triangle and broken along the edges, is the current
  exactly as the basis has it, not a smoothed picture of it. Each
  triangle also carries the current at its centroid, its divergence and
  its charge.
* :func:`write_cycle`: the same solution at steps of its cycle, the
  current as it is at each instant, to be played.
* :func:`write_pattern`: a quantity over directions (a radar
  cross-section, a gain) as a surface round a point, its radius the
  quantity.
* :func:`write_series`: the ``.pvd`` file for files written one by one.

Conventions
-----------
* SI units: metres, A/m, A/m^2, C/m^2.
* A complex array ``x`` goes into the file as three: ``x_re``, ``x_im``
  and ``x_abs``. For a vector ``x_abs`` is ``sqrt(sum |x_k|^2)``, the
  root of twice its mean square over a cycle; the largest it gets
  within the cycle can be less.
* Time is ``exp(+j w t)`` as everywhere in glint: at the phase angle
  ``a`` of the cycle a quantity ``x`` is ``Re(x exp(j a))``, which is
  ``x_re`` at 0 and ``-x_im`` at 90 degrees. The charge is the current's
  divergence over ``-j w``.
* Numbers are written as 8-byte floats unless ``single`` is asked for,
  which halves the file and is all a picture needs.
"""
import os
from xml.sax.saxutils import quoteattr

import numpy as np

from dense import C0

_NAMES = {'float64': 'Float64', 'float32': 'Float32', 'int64': 'Int64',
          'int32': 'Int32', 'uint8': 'UInt8'}


# ---------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------
def _path(path, ending):
    path = os.fspath(path)
    return path if path.lower().endswith(ending) else path + ending


def _plain(name, value, rows, single):
    """One named array of a caller's as the real arrays that go into the
    file: ``[(name, array)]``, a complex one as three. ``rows`` is how
    many rows it must have (None: any, for data of the file as a whole).
    """
    a = np.asarray(value)
    if rows is None:
        a = np.atleast_1d(a)
    if a.ndim not in (1, 2) or (rows is not None and len(a) != rows):
        raise ValueError('%s: %s where %s rows of numbers or of vectors are '
                         'wanted' % (name, a.shape, 'some' if rows is None
                                     else rows))
    if np.iscomplexobj(a):
        size = np.abs(a) if a.ndim == 1 else np.sqrt(
            np.sum(np.abs(a) ** 2, axis=1))
        return (_plain(name + '_re', a.real, rows, single)
                + _plain(name + '_im', a.imag, rows, single)
                + _plain(name + '_abs', size, rows, single))
    if a.dtype == bool:
        a = a.astype(np.uint8)
    elif a.dtype.kind in 'iu':
        if a.dtype.name not in ('uint8', 'int32'):
            a = a.astype(np.int64)
    elif a.dtype.kind == 'f':
        a = a.astype(np.float32 if single else np.float64)
    else:
        raise ValueError('%s: numbers are wanted, not %s' % (name, a.dtype))
    if not np.all(np.isfinite(a)):
        raise ValueError('%s: a number that is not finite' % name)
    return [(name, np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<'))))]


def _gather(data, rows, single):
    out = []
    for name, value in (data or {}).items():
        out += _plain(str(name), value, rows, single)
    names = [name for name, _ in out]
    if len(set(names)) != len(names):
        raise ValueError('two arrays of one name: %s'
                         % sorted(n for n in set(names) if names.count(n) > 1))
    return out


def write_vtp(path, points, cells, cell=None, point=None, field=None,
              single=False):
    """Write polygons as a VTK XML PolyData file. Returns the path, with
    ``.vtp`` put on its end if it was not there.

    ``points`` is ``(np, 3)`` and ``cells`` ``(nc, m)``: the points of
    each polygon in order, triangles for ``m = 3``. ``cell`` and
    ``point`` are ``{name: array}`` with a row a polygon or a point, of
    numbers or of vectors, complex ones as three arrays (module
    docstring); ``field`` likewise for numbers that belong to the file
    as a whole (a frequency).
    """
    path = _path(path, '.vtp')
    points = np.ascontiguousarray(points, dtype='<f8')
    cells = np.ascontiguousarray(cells, dtype='<i8')
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must be (np, 3)')
    if cells.ndim != 2 or cells.shape[1] < 3:
        raise ValueError('cells must be (nc, m) with m of 3 or more')
    if len(cells) and (cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError('a cell refers to a missing point')
    if not np.all(np.isfinite(points)):
        raise ValueError('a point that is not finite')
    blocks, at = [], [0]

    def array(a, name=None, whole=False):
        text = '<DataArray type="%s"' % _NAMES[a.dtype.name]
        if name is not None:
            text += ' Name=%s' % quoteattr(name)
        if a.ndim == 2:
            text += ' NumberOfComponents="%d"' % a.shape[1]
        if whole:
            text += ' NumberOfTuples="%d"' % len(a)
        text += ' format="appended" offset="%d"/>' % at[0]
        blocks.append(a)
        at[0] += 8 + a.nbytes
        return text

    def group(tag, data, rows, whole=False):
        arrays = _gather(data, rows, single)
        if not arrays:
            return []
        return (['<%s>' % tag] + [array(a, name, whole) for name, a in arrays]
                + ['</%s>' % tag])

    step = cells.shape[1]
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="PolyData" version="1.0" '
             'byte_order="LittleEndian" header_type="UInt64">',
             '<PolyData>']
    lines += group('FieldData', field, None, whole=True)
    lines += ['<Piece NumberOfPoints="%d" NumberOfVerts="0" NumberOfLines="0" '
              'NumberOfStrips="0" NumberOfPolys="%d">'
              % (len(points), len(cells)),
              '<Points>', array(points), '</Points>', '<Polys>',
              array(cells.ravel(), 'connectivity'),
              array(step * np.arange(1, len(cells) + 1, dtype='<i8'),
                    'offsets'), '</Polys>']
    lines += group('PointData', point, len(points))
    lines += group('CellData', cell, len(cells))
    lines += ['</Piece>', '</PolyData>', '<AppendedData encoding="raw">']
    with open(path, 'wb') as fh:
        fh.write(('\n'.join(lines) + '\n_').encode('ascii'))
        for a in blocks:
            fh.write(np.uint64(a.nbytes).astype('<u8').tobytes())
            fh.write(a.tobytes())
        fh.write(b'\n</AppendedData>\n</VTKFile>\n')
    return path


def write_series(path, files, values):
    """Tie files together as the steps of one thing: a ``.pvd`` file
    that names each of ``files`` with its value of ``values`` (a time, a
    phase, a frequency), which ParaView shows on its time slider.
    Returns the path, with ``.pvd`` put on its end if it was not there.
    The files are named as seen from where the ``.pvd`` file is."""
    path = _path(path, '.pvd')
    files, values = list(files), [float(x) for x in values]
    if len(files) != len(values) or not files:
        raise ValueError('a value for each file is wanted, and one file at '
                         'least')
    here = os.path.dirname(os.path.abspath(path))
    lines = ['<?xml version="1.0"?>',
             '<VTKFile type="Collection" version="0.1" '
             'byte_order="LittleEndian">', '<Collection>']
    for name, value in zip(files, values):
        seen = os.path.relpath(os.path.abspath(os.fspath(name)), here)
        lines.append('<DataSet timestep="%.17g" group="" part="0" file=%s/>'
                     % (value, quoteattr(seen.replace(os.sep, '/'))))
    lines += ['</Collection>', '</VTKFile>']
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    return path


# ---------------------------------------------------------------------------
# a mesh
# ---------------------------------------------------------------------------
def _of_mesh(mesh):
    """What each triangle of a mesh is given to carry."""
    pairs, inv, counts, fwd = mesh._edges()
    counts = counts[inv]                          # of each triangle's edges
    out = {'shape': mesh.quality(), 'area': mesh.area,
           'free_edges': (counts == 1).sum(axis=1),
           'junction_edges': (counts > 2).sum(axis=1)}
    try:
        label, closed = mesh.components()
    except ValueError:              # triangles on top of each other: no pieces
        return out
    out['piece'], out['closed'] = label, closed[label]
    return out


def write_mesh(path, mesh, cell=None, point=None, field=None, single=False):
    """Write a mesh (:class:`surfmesh.TriMesh`) to look at. Returns the
    path (``.vtp``).

    Each triangle carries ``shape`` (:meth:`TriMesh.quality`, 1 for
    equilateral), ``area``, ``free_edges`` and ``junction_edges`` (how
    many of its three edges have one triangle, or three and more) and,
    unless the mesh has triangles lying on top of each other, ``piece``
    and ``closed`` (:meth:`TriMesh.components`). ``cell``, ``point`` and
    ``field`` add arrays of the caller's (:func:`write_vtp`).
    """
    data = _of_mesh(mesh)
    data.update(cell or {})
    return write_vtp(path, mesh.v, mesh.t, data, point, field, single)


# ---------------------------------------------------------------------------
# a solution
# ---------------------------------------------------------------------------
def _named(coef, n):
    """``{name: (n,) coefficients}`` of what the caller gave: one
    solution (named J) or several by name (J_name)."""
    if isinstance(coef, dict):
        out = {'J_%s' % name: np.asarray(c) for name, c in coef.items()}
    else:
        out = {'J': np.asarray(coef)}
    for name, c in out.items():
        if c.shape != (n,):
            raise ValueError('%s: %s where the %d coefficients of one '
                             'solution are wanted' % (name, c.shape, n))
    return out


def _divergence(rwg, c):
    """The surface divergence of the current in each triangle: what
    leaves it across its edges, over its area."""
    f = rwg.tri_fun
    out = np.where(f >= 0, c[np.maximum(f, 0)], 0.0) * rwg.tri_sign
    return (out.sum(axis=2) * rwg.tri_len).sum(axis=1) / rwg.mesh.area


def _frame(rwg, sols, k, split, turn=None):
    """The points, triangles and arrays of solutions ``sols``: complex,
    or with ``turn`` (``exp(j a)``) as they are at that instant."""
    mesh = rwg.mesh
    at = (lambda x: x) if turn is None else (lambda x: (x * turn).real)
    cell, point = _of_mesh(mesh), {}
    for name, c in sols.items():
        corner = rwg.current_at(c, np.eye(3))                 # (nt, 3, 3)
        cell[name] = at(corner.mean(axis=1))
        div = _divergence(rwg, c)
        cell['div' + name] = at(div)
        if k is not None:
            cell['charge' + name[1:]] = at(div / (-1j * k * C0))
        if split:
            point[name] = at(corner.reshape(-1, 3))
    if split:
        return (mesh.tv.reshape(-1, 3),
                np.arange(3 * mesh.nt).reshape(-1, 3), cell, point)
    return mesh.v, mesh.t, cell, point


def write_current(path, rwg, coef, k=None, split=True, cell=None, field=None,
                  single=False):
    """Write a solution: the surface current on the mesh of ``rwg``.
    Returns the path (``.vtp``).

    ``coef`` is the solution's ``(n,)`` coefficients, or ``{name:
    coefficients}`` for several on one mesh (two polarisations, two
    ports), whose arrays are then named ``J_name`` for ``J``.

    Every triangle has three points of its own, with the current ``J``
    (A/m) at each: the current as the basis has it (module docstring).
    Each triangle also carries ``J`` at its centroid, its divergence
    ``divJ`` (A/m^2) and, with the wavenumber ``k``, the charge
    ``charge`` (C/m^2), besides what :func:`write_mesh` gives it. All
    are complex, written as ``_re``, ``_im`` and ``_abs``.

    With ``split=False`` the triangles share their vertices as in the
    mesh and carry only the values at their centroids: a smaller file,
    and one that ParaView's filters can follow from triangle to
    triangle.
    """
    points, cells, data, point = _frame(rwg, _named(coef, rwg.n), k, split)
    data.update(cell or {})
    info = dict(field or {})
    if k is not None:
        info.setdefault('wavenumber', k)
        info.setdefault('frequency', k * C0 / (2.0 * np.pi))
    return write_vtp(path, points, cells, data, point, info, single)


def write_cycle(path, rwg, coef, k=None, steps=24, split=True, single=True):
    """Write a solution as it is at ``steps`` instants of its cycle, to
    be played. Returns the path of the ``.pvd`` file that ties them,
    which is the one to open; the steps are ``name_000.vtp`` and so on
    beside it, each with its phase angle in degrees for a time.

    The arrays are those of :func:`write_current`, real: ``J`` is
    ``Re(J exp(j a))`` at the angle ``a``, and so with the divergence
    and the charge. Single precision unless told otherwise.
    """
    path = _path(path, '.pvd')
    sols, stem = _named(coef, rwg.n), path[:-4]
    files, angles = [], 360.0 * np.arange(int(steps)) / int(steps)
    for i, angle in enumerate(angles):
        points, cells, data, point = _frame(
            rwg, sols, k, split, np.exp(1j * np.radians(angle)))
        files.append(write_vtp('%s_%03d.vtp' % (stem, i), points, cells, data,
                               point, {'phase': angle}, single))
    return write_series(path, files, angles)


# ---------------------------------------------------------------------------
# a pattern
# ---------------------------------------------------------------------------
def write_pattern(path, theta, phi, radius, data=None, centre=(0.0, 0.0, 0.0),
                  single=False):
    """Write a quantity over directions as a surface round a point: the
    direction ``(theta[i], phi[j])`` (radians, from the z axis and round
    it) is the point at ``radius[i, j]`` from ``centre``. Returns the
    path (``.vtp``).

    ``radius`` is ``(len(theta), len(phi))``, or one number for a
    sphere to colour. It is a length in the picture and has to be zero
    or more: a level in decibels wants a floor taken off it first, and a
    scale that suits the body it is drawn round. ``data`` is ``{name:
    array}`` of what the surface is to carry, a row a ``theta`` and a
    column a ``phi``, numbers or vectors (the far field's ``(len(theta),
    len(phi), 3)``), complex ones as three arrays. ``theta``, ``phi``
    and ``radius`` are carried as well.

    The surface joins each direction to the next in ``theta`` and in
    ``phi`` as they are given; for a closed one let ``phi`` end where it
    began, a full turn on.
    """
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    if theta.ndim != 1 or phi.ndim != 1 or len(theta) < 2 or len(phi) < 2:
        raise ValueError('theta and phi are each a row of two angles or more')
    nt, nph = len(theta), len(phi)
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float64),
                             (nt, nph))
    if not np.all(radius >= 0.0):
        raise ValueError('a radius below zero (take a floor off a level in '
                         'decibels first)')
    tt, pp = np.meshgrid(theta, phi, indexing='ij')
    rhat = np.stack([np.sin(tt) * np.cos(pp), np.sin(tt) * np.sin(pp),
                     np.cos(tt)], axis=-1)
    points = np.asarray(centre, dtype=np.float64) + radius[..., None] * rhat
    i, j = np.meshgrid(np.arange(nt - 1), np.arange(nph - 1), indexing='ij')
    cells = np.stack([i * nph + j, (i + 1) * nph + j, (i + 1) * nph + j + 1,
                      i * nph + j + 1], axis=-1).reshape(-1, 4)
    carried = {'theta': tt.ravel(), 'phi': pp.ravel(),
               'radius': radius.ravel()}
    for name, value in (data or {}).items():
        a = np.asarray(value)
        if a.shape[:2] != (nt, nph) or a.ndim not in (2, 3):
            raise ValueError('%s: %s where a row a theta and a column a phi '
                             'are wanted' % (name, a.shape))
        carried[str(name)] = a.reshape((nt * nph,) + a.shape[2:])
    return write_vtp(path, points.reshape(-1, 3), cells, None, carried, None,
                     single)
