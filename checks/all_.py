#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the Ruff formatting, lint, mypy, and coverage checks, and on a full run, build the docs.

A full run, one given no files and no -i, builds the docs as ``build_docs.py`` does: it deletes
``docs/build``, builds strictly from scratch, and checks the rendered API pages for malformed
docstrings.  Under -F, or under -f after a failing format or lint check, it does all of this even if
that check failed.
"""

import sys
from unittest import mock

import build_docs
import checks_superstaq
import coverage_
import pytest_


def run_coverage(*args: str, exit_on_failure: bool = False, silent: bool = False) -> int:
    """Run ``checks/coverage_.py`` in place of the coverage step of ``checks_superstaq.all_.run``.

    CI checks coverage with ``checks/coverage_.py``, so this makes that function do the same.  That
    function passes ``exit_on_failure`` and ``silent``, which ``checks/coverage_.py`` does not take,
    so this drops them.  As a result:

    - a coverage failure does not stop that function early;
    - a run with -i lists the changed files a second time, limited to those that the coverage check
      selects; and
    - a run on files, or with -i and a revision, warns of each file that has no test file.
    """
    return coverage_.run(*args)


if __name__ == "__main__":
    pytest_.limit_numba_threads()
    build_docs.ensure_sphinx_on_path()
    build_docs.ensure_pandoc_on_path()

    # Run the coverage and docs steps as CI does.  Swap in this build_docs module whole: its run
    # calls checks_superstaq.build_docs.run, so patching that function would make it call itself.
    skip_files = ["--sysmon", "--skip=configs", "--skip=requirements"]
    with (
        mock.patch.object(checks_superstaq.coverage_, "run", run_coverage),
        mock.patch.object(checks_superstaq.all_, "build_docs", build_docs),
    ):
        sys.exit(checks_superstaq.all_.run(*skip_files, *sys.argv[1:]))
