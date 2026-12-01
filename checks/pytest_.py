#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the pytest suite, excluding non-test scripts and duplicate notebook links."""

import os
import sys

import checks_superstaq

EXCLUDE = (
    "*/__init__.py",
    "checks/*.py",
    "examples/*.py",
    "experiments/*.py",
    "docs/source/conf.py",
    # The notebooks under docs/source/examples are symlinks to those under examples/, which would
    # otherwise run twice.
    "docs/source/examples/*",
)


def limit_numba_threads() -> None:
    """Default ``NUMBA_NUM_THREADS`` to ``QLDPC_NUM_THREADS``, or else to one.

    galois runs some kernels in Numba's parallel mode, and tests run in many processes at once, so
    Numba's default of one thread per CPU in each would only oversubscribe the CPU.  When
    ``QLDPC_NUM_THREADS`` is unset, qLDPC's threaded searches also default to Numba's count, and so
    to one unless ``NUMBA_NUM_THREADS`` is set.  Following ``QLDPC_NUM_THREADS`` keeps qLDPC from
    warning on import that it replaces ``NUMBA_NUM_THREADS`` (see ``qldpc._num_threads``).
    """
    os.environ.setdefault("NUMBA_NUM_THREADS", os.environ.get("QLDPC_NUM_THREADS", "1"))


if __name__ == "__main__":
    limit_numba_threads()
    sys.exit(checks_superstaq.pytest_.run(*sys.argv[1:], exclude=EXCLUDE))
