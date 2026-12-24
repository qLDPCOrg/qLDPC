# SPDX-License-Identifier: Apache-2.0

"""Tools for constructing and analyzing quantum low density parity check (qLDPC) codes.

Documentation: https://qldpc.readthedocs.io

Two environment variables configure how qLDPC runs its costly work: ``QLDPC_NUM_THREADS`` sets the
thread limit for the work listed below, and ``NUMBA_CACHE_DIR`` sets where qLDPC caches its
compiled code.

Threads.  The costly parts of the following work can run on several threads:

- exact distances of classical binary codes and qubit codes, computed by a code's ``get_distance``
  method or by the distance functions of ``qldpc.codes.distance``;
- fault distances of circuits, computed by ``qldpc.circuits.get_fault_distance``;
- the batch queries ``find_first_not_within_max_weight`` and ``get_min_weights`` of
  ``qldpc.codes.distance.CosetLeaderSearch``;
- ``qldpc.circuits.certify_bounded_fault_propagation`` and
  ``qldpc.experimental.circuits.estimate_residual_weight_histogram``.

``qldpc.experimental.circuits.benchmarking.evaluate_preparation`` can use up to four of the
configured threads for large Clifford tables and large grouped sums for commuting rotations.

Brute-force searches run on one thread.  Functions that call these distance searches, such as
those of ``qldpc.experimental.logical_bases``, use threads too.

The default thread limit is ``numba.config.NUMBA_NUM_THREADS``: one thread for each CPU that numba
counts, unless the environment variable ``NUMBA_NUM_THREADS`` sets another number.  To change
qLDPC's limit, set the environment variable ``QLDPC_NUM_THREADS`` to a positive integer:

- Set it before Python starts, as in ``QLDPC_NUM_THREADS=1 python my_script.py``, so that every
  process, including each worker, sees it.  qLDPC reads it once, on import.  Setting it later, such
  as in a worker's initializer, has no effect in a process that has already imported qLDPC, or that
  was forked from one that had.
- Set it to 1 when several processes or threads run such work at once, as in a pool of workers.
- In a container, set it to the container's CPU quota, rounded down but at least 1, since numba does
  not read the quota.
- Import qLDPC before numba or galois, so that ``QLDPC_NUM_THREADS`` also sets the thread count of
  numba's own parallel code, such as some of galois's.  ``numba.set_num_threads`` does not change
  qLDPC's count.

Compiled code.  qLDPC compiles its inner loops with numba on first use, and caches the compiled code
on disk, in a ``qldpc-<hash>`` directory named by a hash of qLDPC's source files.  This directory
lies inside the directory that the environment variable ``NUMBA_CACHE_DIR`` names, if that is set,
and otherwise inside ``qldpc/numba`` in your user cache directory,
``platformdirs.user_cache_dir()``.

- Importing qLDPC deletes outdated directories of this kind, at most once a day.  A directory is
  outdated if no import has used it for 7 days and its code was compiled either from another
  version of this installation's source files (for example, before an upgrade) or from an
  installation that qLDPC can no longer find (such as a deleted checkout).
- If the cache cannot be used, qLDPC warns and recompiles in every process.  To avoid this, follow
  the warning's advice, such as setting ``NUMBA_CACHE_DIR`` to a writable directory that many jobs
  share.
"""

import importlib
import importlib.metadata
from typing import TYPE_CHECKING

# Read QLDPC_NUM_THREADS before any module of qLDPC imports numba (see _num_threads.py).
from . import _num_threads  # noqa: F401 - imported for its effect on the environment

# isort: split

from . import _deprecations, abstract, cache, codes, decoders, external, math, objects

__version__ = importlib.metadata.version("qldpc")

__all__ = [
    "__version__",
    "abstract",
    "cache",
    "circuits",
    "codes",
    "decoders",
    "experimental",
    "external",
    "math",
    "objects",
]

_deprecations.install_deprecated_methods()

# Subpackages that are imported on first access, to keep "import qldpc" fast.  The modules that
# "import qldpc" loads must not import them at import time, which import_test.py checks.
_LAZY_SUBPACKAGES = ("circuits", "experimental")

# Type checkers see the imports rather than __getattr__, so that they still reject unknown names.
if TYPE_CHECKING:
    from . import circuits, experimental
else:

    def __getattr__(name: str) -> object:
        if name in _LAZY_SUBPACKAGES:
            return importlib.import_module(f"{__name__}.{name}")
        return _deprecations.get_deprecated_attribute(__name__, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_SUBPACKAGES})
