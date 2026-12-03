#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# SPDX-License-Identifier: GPL-3.0-or-later
#
# Exoplanet astrometric orbit parameter estimation — single and multi-planet 
# joint inference.
#
# Copyright (C) 2026 David Hobbs  <david.hobbs@fysik.lu.se>.
# 
# This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  any later version.
#
# This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

###############################################################################

"""
Shared configuration for all ExoPlanetLab solver backends.

Edit here to change parameters that apply across solvers.
"""

import os

N_MIN = 1   # minimum number of planets in trans-dimensional searches
N_MAX = 3   # maximum number of planets in trans-dimensional searches

# Number of CPU cores available.  Set to an integer to override auto-detection;
# leave as None to use os.cpu_count() automatically.
N_CORES = None

_cpu  = N_CORES if N_CORES is not None else (os.cpu_count() or 2)
N_POOL = max(1, _cpu - 1)   # worker processes (one core reserved for the main process)
# EXOPLANETLAB_N_POOL overrides it -- Tools/run_batch.py sets 1 so that several runs
# can share the machine, one core each, without oversubscribing it.
N_POOL = max(1, int(os.environ.get('EXOPLANETLAB_N_POOL', N_POOL)))


def limit_blas_threads(n=1):
    """Limit OpenBLAS to n threads in the calling process; returns True on success.

    Used as the initializer of every multiprocessing worker pool: the pools
    already use all cores (N_POOL workers), and a multi-threaded BLAS inside
    each worker oversubscribes them (load averages of ~300 were seen on a
    10-core machine once detect.py switched to batched matrix products).
    Environment variables such as OPENBLAS_NUM_THREADS only act before numpy
    is loaded, which is too late in Spyder and in forked workers, so this sets
    the thread count at run time through OpenBLAS's own API. A no-op if the
    library or the call is not found (e.g. a numpy built against Accelerate).
    """
    import ctypes
    import glob
    import sys
    paths = (glob.glob(os.path.join(sys.prefix, 'lib', 'libopenblas*'))
             + glob.glob(os.path.join(os.path.dirname(__import__('numpy').__file__),
                                      '.dylibs', '*openblas*')))
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for fn in ('openblas_set_num_threads', 'scipy_openblas_set_num_threads64_',
                   'openblas_set_num_threads64_'):
            if hasattr(lib, fn):
                getattr(lib, fn)(int(n))
                return True
    return False


def _blas_task(conn=None):
    """One BLAS call, as the real workers make; the result is sent on conn."""
    import numpy as np
    a = np.random.default_rng(1).standard_normal((300, 300))
    out = float((a @ a).sum())
    if conn is not None:
        conn.send(out)
        conn.close()
    return out


def fork_pool_works(timeout=30.0):
    """True if a 'fork' worker process still works after this process has
    used BLAS; False if it hangs or dies.

    Every worker pool of the lab uses the 'fork' start method. On some macOS
    set-ups (reported on an Intel Mac with Python 3.13 and pip-installed numpy)
    a worker forked after the parent has used BLAS can hang or die, and
    multiprocessing.Pool then waits for ever with no CPU use. This test does
    what the real pools do -- BLAS in the parent, then BLAS in a forked
    process -- with a time limit, and kills the process if it hangs. It uses
    a bare Process (no pickling, no re-import), so it is safe to run while
    this module is being imported.
    """
    import multiprocessing as mp
    _blas_task()                        # use BLAS in this process first
    try:
        ctx = mp.get_context('fork')
    except ValueError:                  # no fork on this platform
        return False
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_blas_task, args=(send,), daemon=True)
    proc.start()
    send.close()
    ok = recv.poll(timeout)
    if ok:
        try:
            recv.recv()
        except Exception:
            ok = False
    proc.join(5.0)
    if proc.is_alive():
        proc.kill()
        proc.join(5.0)
        ok = False
    elif proc.exitcode != 0:
        ok = False
    return ok


# The test runs once, when this module is first imported in the main process,
# and only when worker pools would be used. EXOPLANETLAB_FORK_CHECK=0 skips it.
FORK_POOL_OK = True
if N_POOL > 1 and os.environ.get('EXOPLANETLAB_FORK_CHECK', '1') != '0':
    import multiprocessing as _mp
    if _mp.parent_process() is None:
        FORK_POOL_OK = fork_pool_works()
        if not FORK_POOL_OK:
            print(f"WARNING: worker processes started with 'fork' hang or die on this "
                  f"system, so the run uses one process (N_POOL = 1 instead of {N_POOL}). "
                  f"It is slower but finishes. See the user guide, 'Common Problems'.",
                  flush=True)
            N_POOL = 1
