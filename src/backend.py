# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
"""Where the heavy array work runs: on the host with NumPy, or on a CUDA
device with CuPy.

The code that can run on either is written once, against an array module
``xp`` it gets from :func:`array_module`: NumPy when its arrays are
NumPy's, CuPy when they are CuPy's. On the host that is the code as it
always was, call for call. This module is the only place that decides
whether a device is used, and it knows nothing about what is computed.
(The tree of the far pass, :mod:`devtree`, is device code of its own
and not written against ``xp``; whether it is used is this module's
answer too.)

Selection (:func:`device`)
--------------------------
A caller's own argument comes first: ``True`` asks for a device and fails
loudly without one, ``False`` asks for the host. With ``None`` the
environment decides:

``GLINT_GPU=0``
    The host, always.
``GLINT_GPU=1``
    A device, or an error.
unset, or anything else
    A device if CuPy imports and reports one, otherwise the host.

Memory (:func:`budget`)
-----------------------
Work is STREAMED through the device: handed over in batches sized to a
budget of bytes, each batch's result brought back before the next goes
in, so that the size of the problem never has to fit in the device's
memory, only one batch. The budget is ``GLINT_GPU_MEM`` (megabytes) if
set, and otherwise six tenths of what the device has free when asked.
:func:`limit` holds CuPy's memory pool to a budget for the length of a
block, so that a batch that would exceed it fails with an
out-of-memory error the caller can catch (:func:`is_oom`) and answer
with a smaller batch.

CuPy is imported only when a device is asked for or probed, never at
import of this module.
"""
import contextlib
import os

import numpy as np

_cupy = None            # the module once imported; False once known absent


def _load():
    """CuPy if it imports and reports a device, otherwise None."""
    global _cupy
    if _cupy is None:
        try:
            import cupy
            _cupy = cupy if cupy.cuda.runtime.getDeviceCount() > 0 else False
        except Exception:               # not installed, or no driver
            _cupy = False
    return _cupy or None


def device(want=None):
    """The array module of the device to use (CuPy), or None for the
    host. ``want``: True, False, or None to let ``GLINT_GPU`` decide; see
    the module docstring."""
    if want is None:
        env = os.environ.get('GLINT_GPU', '')
        if env == '0':
            return None
        want = True if env == '1' else None
    if want is False:
        return None
    xp = _load()
    if xp is None and want:
        raise RuntimeError('a device was asked for, and CuPy does not '
                           'import or reports no CUDA device')
    return xp


def array_module(*arrays):
    """NumPy, or CuPy if any of ``arrays`` is a CuPy array."""
    for a in arrays:
        if type(a).__module__.partition('.')[0] == 'cupy':
            return _load()
    return np


@contextlib.contextmanager
def errstate(xp, **kw):
    """``numpy.errstate`` on the host; nothing on a device, which raises
    no floating-point warnings to silence."""
    if xp is np:
        with np.errstate(**kw):
            yield
    else:
        yield


def to_host(a):
    """A NumPy array from a host or a device array."""
    return a if isinstance(a, np.ndarray) else a.get()


def name(xp):
    """What ``xp`` runs on, for a log line."""
    if xp is None or xp is np:
        return 'host'
    props = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
    return props['name'].decode()


def free(xp):
    """Bytes the device could still give: what it has free, and what
    CuPy's pool holds without using."""
    return (xp.cuda.Device().mem_info[0]
            + xp.get_default_memory_pool().free_bytes())


def budget(xp, megabytes=None):
    """The bytes one batch may use; see the module docstring."""
    if megabytes is None:
        env = os.environ.get('GLINT_GPU_MEM', '')
        megabytes = float(env) if env else None
    if megabytes is not None:
        return int(megabytes * 1e6)
    return int(0.6 * free(xp))


@contextlib.contextmanager
def limit(xp, nbytes):
    """Hold CuPy's memory pool to ``nbytes`` inside the block, and give
    back what the block took when it ends."""
    pool = xp.get_default_memory_pool()
    before = pool.get_limit()
    pool.free_all_blocks()
    pool.set_limit(size=int(nbytes))
    try:
        yield pool
    finally:
        pool.free_all_blocks()
        pool.set_limit(size=before)


def is_oom(exc):
    """Whether an exception is the device running out of memory."""
    return type(exc).__name__ == 'OutOfMemoryError'


def release(xp):
    """Give CuPy's unused blocks back to the device."""
    xp.get_default_memory_pool().free_all_blocks()
