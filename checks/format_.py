#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Check the formatting of the code base with Ruff, and of ``pyproject.toml`` with pyproject-fmt.

Pass ``--check`` to report without modifying files, or ``--fix`` to apply Ruff's changes.  Without
``--check``, pyproject-fmt rewrites ``pyproject.toml``.
"""

import subprocess
import sys

import checks_superstaq

if __name__ == "__main__":
    args = sys.argv[1:]
    check = ["--check"] if "--check" in args else []

    returncode = checks_superstaq.format_.run(*args)

    # Silence only runpy's benign RuntimeWarning, which says that pyproject-fmt imported its own
    # `__main__` before -m ran it.
    returncode |= subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore::RuntimeWarning:runpy",
            "-m",
            "pyproject_fmt",
            *check,
            "pyproject.toml",
        ],
        check=False,
    ).returncode

    sys.exit(returncode)
