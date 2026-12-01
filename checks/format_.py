#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Check or fix the formatting of the code with Ruff, and of ``pyproject.toml`` with pyproject-fmt.

- With ``--check``, report problems without modifying files.
- With ``--fix``, apply Ruff's changes and rewrite ``pyproject.toml``.
- With neither, report Ruff's changes but rewrite ``pyproject.toml``.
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
