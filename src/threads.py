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

The setting is global to the process: use it around a section, not from
inside worker threads.
"""
import contextlib
import ctypes

_LIB = []            # [(setter, getter)] once looked for; [None] if absent


def _openblas():
    """The loaded OpenBLAS's thread setter and getter, or None."""
    if _LIB:
        return _LIB[0]
    found = None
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
            for suffix in ('', '64_'):
                setter = getattr(lib, 'openblas_set_num_threads' + suffix,
                                 None)
                getter = getattr(lib, 'openblas_get_num_threads' + suffix,
                                 None)
                if setter is not None and getter is not None:
                    found = (setter, getter)
                    break
            if found:
                break
    except Exception:
        found = None
    _LIB.append(found)
    return found


def get():
    """BLAS threads now in force, or None if the BLAS cannot be asked."""
    lib = _openblas()
    return None if lib is None else int(lib[1]())


@contextlib.contextmanager
def blas(nthreads):
    """Run a block with ``nthreads`` BLAS threads, then restore the count
    that was in force. Yields the count set, or None if nothing could be
    set."""
    lib = _openblas()
    if lib is None:
        yield None
        return
    before = int(lib[1]())
    lib[0](int(nthreads))
    try:
        yield int(nthreads)
    finally:
        lib[0](before)
