# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Preconditioners for the multilevel operator, built from its near
matrix and nothing else.

Each is an approximate inverse applied on the right
(:func:`krylov.gmres`, ``m=``): something with ``m @ vector``, in the
basis's own order.

``block_diagonal``
    The exact inverse of each leaf box's own block. A box's functions are
    solved against each other and nothing else.

``near_inverse``
    A sparse approximate inverse on the near matrix's own pattern. For
    each leaf box, the functions of the box and of the boxes touching it
    form a group; the near matrix restricted to the group is inverted,
    and the COLUMNS of the inverse that belong to the box's own functions
    are kept: applied to a unit vector on one of them, the result is the
    current on the group that the group alone would need. That is a
    right approximate inverse whatever the matrix. (The EFIE's matrix is
    complex-symmetric, and for it these columns are also the rows of a
    left one.) Entries between two functions of a group whose boxes do
    not touch are not in the near matrix and count as zero. It lies on
    the near matrix's pattern and takes as much memory as the near
    matrix; built by the compiled kernel it uses the near matrix's
    index arrays and takes only as much as its values.

``Inner``
    An inner GMRES of a few iterations as the preconditioner of an outer
    flexible one: the outer iteration then keeps few vectors.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg as sla
from scipy import sparse

import kernels
import krylov
import threads


class Sorted(object):
    """A matrix held in box order, applied to vectors in the basis's
    order: by the compiled kernels ``lib`` (:class:`kernels.Csr`) if
    they are given and the matrix suits them, else by SciPy. ``bytes`` is
    what it takes, its values alone if its index arrays are another
    matrix's (``pattern_shared``); ``applications`` counts its use and
    ``seconds`` adds up what it took."""

    def __init__(self, order, mat, lib=None, pattern_shared=False):
        self.order, self.mat = order, mat
        self.bytes = mat.data.nbytes
        if not pattern_shared:
            self.bytes += mat.indices.nbytes + mat.indptr.nbytes
        self.applications, self.seconds = 0, 0.0
        self._csr = kernels.Csr(lib, mat) if kernels.Csr.fits(lib, mat) \
            else None

    def __matmul__(self, x):
        t0 = time.perf_counter()
        self.applications += 1
        xs = np.asarray(x)[self.order]
        out = np.empty(len(x), dtype=np.complex128)
        out[self.order] = (self.mat @ xs if self._csr is None
                           else self._csr.apply(xs))
        self.seconds += time.perf_counter() - t0
        return out


def _rows_of(op, b):
    """The near matrix's rows of box ``b`` as a dense ``(count, width)``
    array (a view), the box-order columns they hold, and where the box's
    own block starts among them."""
    near, start = op.near, op.tree.start
    lo = near.indptr[start[b]]
    width = near.indptr[start[b] + 1] - lo
    count = start[b + 1] - start[b]
    rows = near.data[lo:lo + count * width].reshape(count, width)
    cols = near.indices[lo:lo + width]
    return rows, cols, int(np.searchsorted(cols, start[b])), lo


def block_diagonal(op, dtype=None):
    """The inverse of every leaf box's own block of the near matrix."""
    start = op.tree.start
    count = np.diff(start)
    dtype = op.near.dtype if dtype is None else dtype
    data = np.empty(int(np.sum(count.astype(np.int64) ** 2)), dtype=dtype)
    indices = np.empty(len(data), dtype=np.int32)
    indptr = np.zeros(op.n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.repeat(count, count))
    with threads.blas(1):                  # many small inversions
        for b in range(len(count)):
            rows, cols, off, _ = _rows_of(op, b)
            blk = np.linalg.inv(
                rows[:, off:off + count[b]].astype(np.complex128))
            lo = indptr[start[b]]
            data[lo:lo + count[b] ** 2] = blk.ravel()
            indices[lo:lo + count[b] ** 2] = np.tile(
                np.arange(start[b], start[b + 1], dtype=np.int32), count[b])
    return Sorted(op.order, sparse.csr_matrix((data, indices, indptr),
                                              shape=(op.n, op.n)),
                  getattr(op, 'lib', None))


def cells(op, limit):
    """The leaf boxes cut into cells of at most ``limit`` functions: a box
    holding more is cut into its eight octants, and they again, until
    none does (or a cell is 1/256 of the leaf's side).

    Returns ``(cell, lo, side, first)``: ``cell`` (n,) the cell of each
    function, in BOX order; ``lo`` (cells, 3) and ``side`` (cells,) each
    cell's cube; ``first`` (boxes + 1,), the cells of leaf box ``b`` are
    ``first[b]:first[b + 1]``.
    """
    tree, rwg = op.tree, op.rwg
    pts = rwg.mesh.v[rwg.edge].mean(axis=1)[tree.order]
    start = tree.start
    cell = np.empty(op.n, dtype=np.int64)
    lo, side, first = [], [], [0]

    def cut(idx, corner, s):
        if len(idx) <= limit or s < tree.leaf / 200.0:
            cell[idx] = len(lo)
            lo.append(corner)
            side.append(s)
            return
        code = ((pts[idx] >= corner + 0.5 * s) * (4, 2, 1)).sum(axis=1)
        for c in range(8):
            part = idx[code == c]
            if len(part):
                cut(part, corner + 0.5 * s * np.array(
                    [(c >> 2) & 1, (c >> 1) & 1, c & 1]), 0.5 * s)

    for b in range(len(start) - 1):
        cut(np.arange(start[b], start[b + 1]),
            tree.origin + tree.boxes[0][b] * tree.leaf, tree.leaf)
        first.append(len(lo))
    return cell, np.array(lo), np.array(side), np.array(first)


def _cell_inverse(op, limit, dtype, workers):
    """:func:`near_inverse` with the groups made of cells; see there."""
    near, tree = op.near, op.tree
    cell, lo, side, first = cells(op, limit)
    hi = lo + side[:, None]
    by_cell = np.argsort(cell, kind='stable')
    cstart = np.searchsorted(cell[by_cell], np.arange(len(lo) + 1))
    leaf_of = np.repeat(np.arange(len(first) - 1), np.diff(first))
    na, nb = tree.near
    run = np.searchsorted(na, np.arange(len(first)))
    eps = 1e-9 * tree.leaf

    def one(c):
        b = leaf_of[c]
        cand = np.concatenate([np.arange(first[q], first[q + 1])
                               for q in nb[run[b]:run[b + 1]]])
        touch = cand[np.all((lo[cand] <= hi[c] + eps)
                            & (lo[c] <= hi[cand] + eps), axis=1)]
        own = by_cell[cstart[c]:cstart[c + 1]]
        group = np.sort(np.concatenate(
            [by_cell[cstart[q]:cstart[q + 1]] for q in touch]))
        mat = near[group][:, group].toarray().astype(np.complex128)
        unit = np.zeros((len(group), len(own)), dtype=np.complex128)
        unit[np.searchsorted(group, own), np.arange(len(own))] = 1.0
        blk = sla.solve(mat, unit, overwrite_a=True, overwrite_b=True,
                        check_finite=False).T.astype(dtype)
        return own, group, blk

    order = np.argsort(-np.diff(cstart), kind='stable')
    with threads.blas(1):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(one, order))
    rows = np.concatenate([np.repeat(own, len(group))
                           for own, group, _ in parts]).astype(np.int32)
    cols = np.concatenate([np.tile(group, len(own))
                           for own, group, _ in parts]).astype(np.int32)
    data = np.concatenate([blk.ravel() for _, _, blk in parts])
    held = sparse.csr_matrix((data, (rows, cols)), shape=near.shape)
    return Sorted(op.order, held.T.tocsr(), getattr(op, 'lib', None))


def near_inverse(op, dtype=None, workers=None, limit=None):
    """A sparse approximate inverse on the pattern of the near matrix;
    see the module docstring.

    Only the box's own columns of each group's inverse are wanted, so
    they are solved for (one factorisation and ``count``
    back-substitutions) and the rest of the inverse is never formed. They
    are written as the rows of a matrix on the near matrix's pattern,
    whose transpose is what is applied. The boxes are shared
    among ``workers`` threads (default: up to 8), each on one BLAS
    thread: on a fine mesh a group is thousands of functions and its
    factorisation is where the time goes.

    ``limit`` thins it where the mesh is fine. A leaf box holding more
    than ``limit`` functions is cut into cells (:func:`cells`), and a
    cell's group is the cells touching it, not the whole boxes: the rows
    of a function in fine mesh then hold its neighbourhood at the scale
    of that mesh. Where no box holds more than ``limit`` it changes
    nothing.
    """
    near, start = op.near, op.tree.start
    count = np.diff(start)
    dtype = near.dtype if dtype is None else dtype
    workers = min(8, os.cpu_count() or 1) if workers is None else workers
    if limit is not None and count.max() > limit:
        return _cell_inverse(op, int(limit), dtype, workers)
    built = _compiled_inverse(op, dtype)
    if built is not None:
        return built
    data = np.empty(near.nnz, dtype=dtype)

    def box(b):
        rows, cols, off, lo = _rows_of(op, b)
        group = near[cols][:, cols].toarray().astype(np.complex128)
        unit = np.zeros((len(cols), count[b]), dtype=np.complex128)
        unit[off + np.arange(count[b]), np.arange(count[b])] = 1.0
        # columns of the inverse, A^-1 e_i, held as rows
        data[lo:lo + rows.size] = sla.solve(
            group, unit, overwrite_a=True, overwrite_b=True,
            check_finite=False).T.ravel()

    with threads.blas(1):                  # many small factorisations
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(box, np.argsort(-count, kind='stable')))
    held = sparse.csr_matrix((data, near.indices, near.indptr),
                             shape=near.shape)
    return Sorted(op.order, held.T.tocsr(), getattr(op, 'lib', None))


def _compiled_inverse(op, dtype):
    """:func:`near_inverse` by the compiled kernel
    (``glint_inverse_*``, src/setup.f90), or None where that cannot be:
    no kernels, no pointer to LAPACK, another precision asked for than
    the near matrix's, or a near matrix that is not laid out as
    :func:`mlfmm.near_matrix` lays it out.

    The kernel gathers each group from the near matrix, has LAPACK solve
    it and writes the columns where the transposed matrix has them, the
    groups shared among its threads; the Python code above does the same
    with a pool of threads that mostly wait for each other. The result
    is on the near matrix's own pattern (boxes touch each other or not),
    so it uses the near matrix's index arrays and keeps none of its
    own."""
    near = op.near
    lib = kernels.setup(getattr(op, 'lib', None))
    gesv = kernels.lapack_gesv() if lib is not None else None
    if (gesv is None or dtype != near.dtype or near.format != 'csr'
            or near.dtype not in (np.complex64, np.complex128)):
        return None
    count, nb, run, block_off, row_len = op.tree.layout()
    indptr = np.zeros(op.n + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.repeat(row_len, count))
    if not np.array_equal(near.indptr, indptr):
        return None
    with threads.blas(1):                  # the kernel's threads call LAPACK
        data = kernels.near_inverse(lib, gesv, near, op.tree.start, nb, run,
                                    block_off, row_len)
    mat = sparse.csr_matrix((data, near.indices, near.indptr),
                            shape=near.shape)
    return Sorted(op.order, mat, lib,
                  pattern_shared=np.shares_memory(mat.indices, near.indices))


class Inner(object):
    """A fixed number of GMRES iterations on ``a`` (with its own right
    preconditioner ``m``) as a preconditioner for an outer flexible
    GMRES. ``matvecs`` counts the inner products with ``a``."""

    def __init__(self, a, iterations, m=None):
        self.a, self.iterations, self.m = a, int(iterations), m
        self.matvecs = 0

    def __matmul__(self, x):
        y, its, _ = krylov.gmres(self.a, x, tol=1e-12,
                                 maxit=self.iterations, m=self.m)
        self.matvecs += its
        return y
