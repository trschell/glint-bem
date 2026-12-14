# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""GMRES for an operator given as a matvec, full or restarted.

Plain and in memory. Full GMRES keeps the whole Arnoldi basis (``16 n``
bytes an iteration) and is what the iteration counts in ``studies/`` are
counted with, so that they measure the operator and the preconditioner
and not the solver. ``restart=k`` keeps ``k + 1`` vectors: after ``k``
iterations the iterate is formed, the basis is dropped, and the
iteration begins again from the residual. Nothing of the dropped basis
is carried into the next cycle (no augmentation, as SuperPEEC's streamed
GMRES has; ``studies/restart.py`` has what that costs here).

A preconditioner is applied on the RIGHT, so the residual the iteration
reports is the residual of the original system whatever the
preconditioner is. That is also what lets a restart begin from it: the
residual a cycle ends with is a combination of that cycle's basis and
costs no product.

An operator that brings its own threads says so with an attribute
``blas_threads`` (``mlfmm.Operator`` sets it to 1 when the compiled
kernels apply it), and the iteration then runs with that many BLAS
threads. The orthogonalisation here goes through the BLAS, and a
threaded BLAS that is woken between two products keeps its threads in
the way for 50 to 100 ms afterwards, which is when the operator's own
threads need the cores: measured on six cores with OpenBLAS, an
iteration through the kernels took 11 times longer at 17 000 unknowns
with the BLAS threaded, and a quarter longer at 276 000
(``studies/apply.py``, parts 4 and 5). On one thread the BLAS loses
nothing here: the orthogonalisation is a pass over the basis and is
held by memory either way.
"""
import numpy as np
import scipy.linalg as sla

import threads


def gmres(a, b, tol=1e-4, maxit=600, callback=None, m=None, flexible=False,
          restart=None):
    """Solve ``a x = b`` to a relative residual ``tol``.

    ``a`` is anything with ``a @ vector``. ``m``, if given, is a right
    preconditioner, anything with ``m @ vector`` that approximates the
    inverse of ``a``: the iteration is on ``a m`` and the answer is
    ``x = m y``. ``flexible=True`` keeps every preconditioned vector
    (FGMRES, another ``16 n`` bytes an iteration), which is needed when
    ``m`` is not the same linear map each time it is applied, an inner
    iterative solve for example.

    ``restart`` is the length of a cycle in iterations; ``None`` (the
    default) is full GMRES, one cycle of up to ``maxit``. ``maxit``
    counts the iterations of all cycles together.

    Returns ``(x, its, resid)``: the solution, the number of iterations
    taken (``maxit`` if the tolerance was not reached), and the residual
    norms the recurrence gave, relative to ``|b|``, one for each
    iteration. The true residual is the caller's to check
    (``|b - a @ x| / |b|``); with an inexact matvec it is the only one
    that means anything.
    """
    count = getattr(a, 'blas_threads', None)
    if count:
        with threads.blas(count):
            return _gmres(a, b, tol, maxit, callback, m, flexible, restart)
    return _gmres(a, b, tol, maxit, callback, m, flexible, restart)


def _gmres(a, b, tol, maxit, callback, m, flexible, restart):
    n = len(b)
    norm_b = np.linalg.norm(b)
    cycle = maxit if restart is None else max(1, min(int(restart), maxit))
    q = np.empty((cycle + 1, n), dtype=np.complex128)
    zs = (np.empty((cycle, n), dtype=np.complex128)
          if m is not None and flexible else None)
    h = np.zeros((cycle + 1, cycle), dtype=np.complex128)
    raw = np.zeros((cycle + 1, cycle), dtype=np.complex128)
    cs = np.zeros(cycle)
    sn = np.zeros(cycle, dtype=np.complex128)
    g = np.zeros(cycle + 1, dtype=np.complex128)
    x, r, beta = None, b, norm_b
    done = 0
    resid = []
    while True:
        # one cycle: Arnoldi from the residual r, |r| = beta
        steps = min(cycle, maxit - done)
        h[:] = 0.0
        g[:] = 0.0
        q[0] = r / beta
        g[0] = beta
        k, reached = steps, False
        for j in range(steps):
            if m is None:
                w = a @ q[j]
            else:
                z = m @ q[j]
                if zs is not None:
                    zs[j] = z
                w = a @ z
            for _ in range(2):                      # Gram-Schmidt, twice
                c = (q[:j + 1] @ w.conj()).conj()   # q^H w, no copy of q
                w -= c @ q[:j + 1]
                h[:j + 1, j] += c
            h[j + 1, j] = np.linalg.norm(w)
            q[j + 1] = w / h[j + 1, j]
            raw[:j + 2, j] = h[:j + 2, j]           # before the rotations
            for i in range(j):
                t = cs[i] * h[i, j] + sn[i] * h[i + 1, j]
                h[i + 1, j] = -np.conj(sn[i]) * h[i, j] + cs[i] * h[i + 1, j]
                h[i, j] = t
            rot = np.hypot(abs(h[j, j]), abs(h[j + 1, j]))
            ph = h[j, j] / abs(h[j, j]) if h[j, j] != 0 else 1.0
            cs[j] = abs(h[j, j]) / rot
            sn[j] = ph * np.conj(h[j + 1, j]) / rot
            h[j, j] = cs[j] * h[j, j] + sn[j] * h[j + 1, j]
            h[j + 1, j] = 0.0
            g[j + 1] = -np.conj(sn[j]) * g[j]
            g[j] = cs[j] * g[j]
            resid.append(abs(g[j + 1]) / norm_b)
            if callback is not None:
                callback(done + j + 1, resid[-1])
            if resid[-1] < tol:
                k, reached = j + 1, True
                break
        y = sla.solve_triangular(h[:k, :k], g[:k])
        if m is None:
            dx = y @ q[:k]
        elif zs is not None:
            dx = y @ zs[:k]
        else:
            dx = m @ (y @ q[:k])
        x = dx if x is None else x + dx
        done += k
        if reached or done >= maxit:
            return x, done, np.array(resid)
        # the residual the cycle ends with, from its own basis:
        # r - (a m) q y = q (beta e_1 - raw y), raw the Hessenberg matrix
        # as Arnoldi gave it
        t = -(raw[:k + 1, :k] @ y)
        t[0] += beta
        r = t @ q[:k + 1]
        beta = np.linalg.norm(r)
