# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""BLAS thread control for the parts of the solver that make many SMALL
BLAS calls.

A threaded BLAS wakes and synchronises its whole pool for every call. For
one large product that is what it is for; for ten thousand products of a
few hundred numbers each (one a leaf box, in the resampling and in the
preconditioner setup) the waking dwarfs the arithmetic, and on a busy
machine it was measured here at ten times the cost and more. SuperPEEC
met the same thing in its FMM and measured 5.5 times end to end
(``sppeec_threads.py``).

The dense oracle is the opposite case: its factorisation and its
matrix-vector products are single large calls that want every thread. So
the count is not pinned for the process, as SuperPEEC pins it; the
small-call sections ask for one thread while they run and put back what
was there:

    with threads.blas(1):
        ...many small products...

A third case came with the compiled kernels (:mod:`kernels`), which
run on OpenMP threads of their own. A threaded BLAS call between two
of their products leaves the BLAS's threads in the way for 50 to 100 ms,
and a product started in that time was measured at twelve times its
cost (``studies/apply.py``, part 5). So the solver asks for one BLAS
thread for as long as it iterates on an operator the kernels apply
(:func:`krylov.gmres`).

The runtime setter is lifted from SuperPEEC's
``sppeec_threads.enforce_blas`` (sppeec commit c61c703): it asks the
already-loaded OpenBLAS directly, so it works whatever the import order.
With any other BLAS (MKL, Accelerate) :func:`blas` does nothing, and the
environment variables ``OPENBLAS_NUM_THREADS`` / ``MKL_NUM_THREADS``, set
before NumPy is imported, are the fallback.

There can be more than one OpenBLAS in a process, and its functions go
by more than one name. NumPy and SciPy as ``pip`` installs them each
bring a library of their own, whose functions are called
``scipy_openblas_...``; a distribution's packages share the system's,
with the plain names. Every one that is loaded is set and put back:
the preconditioner's factorisations go through SciPy's and the dense
products through NumPy's.

The setting is global to the process: use it around a section, not from
inside worker threads.
"""
import contextlib
import ctypes
import sys

_LIB = []            # [[(setter, getter), ...], what was imported then]
_NAMES = [(pre + 'openblas_set_num_threads' + suf,
           pre + 'openblas_get_num_threads' + suf)
          for pre in ('', 'scipy_') for suf in ('', '64_')]


def _imported():
    """Which of the packages that bring a BLAS have been imported."""
    return tuple(name in sys.modules for name in ('numpy', 'scipy.linalg'))


def _openblas():
    """The thread setter and getter of every OpenBLAS that is loaded: a
    list, empty if there is none. Looked for again when NumPy or SciPy's
    linear algebra has been imported since, which may have loaded
    another."""
    if _LIB and _LIB[1] == _imported():
        return _LIB[0]
    found, known = [], set()
    try:
        seen = set()
        with open('/proc/self/maps') as maps:
            for line in maps:
                for tok in line.split():
                    if '.so' in tok and 'openblas' in tok.lower():
                        seen.add(tok)
        for path in sorted(seen):
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            for set_name, get_name in _NAMES:
                setter = getattr(lib, set_name, None)
                getter = getattr(lib, get_name, None)
                if setter is None or getter is None:
                    continue
                where = ctypes.cast(setter, ctypes.c_void_p).value
                if where not in known:         # one library under two paths
                    known.add(where)
                    found.append((setter, getter))
                break
    except Exception:
        found = []
    _LIB[:] = [found, _imported()]
    return found


def get():
    """BLAS threads now in force (the most any loaded OpenBLAS has), or
    None if the BLAS cannot be asked."""
    libs = _openblas()
    return max(int(getter()) for _, getter in libs) if libs else None


@contextlib.contextmanager
def blas(nthreads):
    """Run a block with ``nthreads`` BLAS threads, then restore the count
    that was in force. Yields the count set, or None if nothing could be
    set."""
    libs = _openblas()
    if not libs:
        yield None
        return
    before = [int(getter()) for _, getter in libs]
    for setter, _ in libs:
        setter(int(nthreads))
    try:
        yield int(nthreads)
    finally:
        for (setter, _), was in zip(libs, before):
            setter(was)
