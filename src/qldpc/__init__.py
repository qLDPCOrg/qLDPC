# SPDX-License-Identifier: Apache-2.0

"""Tools for constructing and analyzing quantum low density parity check (qLDPC) codes.

Two environment variables set how qLDPC runs its costly computations: ``QLDPC_NUM_THREADS`` sets
how many threads they use, and ``NUMBA_CACHE_DIR`` sets where qLDPC caches its compiled code.

Threads.  The costly parts of the following work run on several threads:

- exact distances of binary codes, as from a code's ``get_distance`` method or the functions of
  ``qldpc.codes.distance``, except by brute force;
- the batch queries ``find_first_not_within_max_weight`` and ``get_min_weights`` of
  ``qldpc.codes.distance.CosetLeaderSearch``;
- ``qldpc.circuits.certify_bounded_fault_propagation`` and
  ``qldpc.experimental.circuits.estimate_residual_weight_histogram``.

By default, they use ``numba.config.NUMBA_NUM_THREADS`` threads: one for each CPU that numba
counts, unless the environment variable ``NUMBA_NUM_THREADS`` sets another number.  To change that
number, set the environment variable ``QLDPC_NUM_THREADS`` to a positive integer:

- Set it before Python starts, so that every process, including each worker, sees it.  qLDPC reads
  it once, when qLDPC is imported.  Setting it later, such as in a worker's initializer, has no
  effect in a process that has already imported qLDPC, or that was forked from one that had.
- Set it to 1 when several processes or threads run such work at once, as in a pool of workers.
- In a container, set it to the container's CPU quota, rounded down but at least 1, since numba
  does not read the quota.
- ``QLDPC_NUM_THREADS`` also sets the thread count of numba's own parallel code, such as some of
  galois's, if your program imports qLDPC before it imports numba or galois.

Compiled code.  Numba compiles the inner loops of the searches on first use, and caches them on
disk, in a ``qldpc-<hash>`` directory named by a hash of qLDPC's source files.  This directory lies
inside the directory that the environment variable ``NUMBA_CACHE_DIR`` names, if that is set, and
otherwise inside the ``numba`` directory of qLDPC's user cache directory, which
``help(qldpc.cache)`` names.

- Importing qLDPC deletes outdated directories of this kind, at most once a day.  A directory is
  outdated if no import has used it for 7 days, and it holds code compiled from another version of
  this qLDPC installation, or from an installation that qLDPC cannot find, such as a deleted
  checkout.
- If the cache cannot be used, qLDPC warns, and compiles again in every process.  To avoid this,
  follow the warning's advice, such as setting ``NUMBA_CACHE_DIR`` to a writable directory that
  many jobs share.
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
