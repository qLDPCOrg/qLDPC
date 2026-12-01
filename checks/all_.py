#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the Ruff formatting, lint, mypy, and coverage checks, and on a full run, build the docs.

A full run, one given no files and no -i, also checks the rendered API pages for malformed
docstrings, as ``build_docs.py`` does, if every other check passed.  Its docs build reuses the
output of earlier builds in ``docs/build``, unlike that of ``build_docs.py``, so it can miss
warnings of unchanged pages and check stale API pages; run ``build_docs.py`` for a build from
scratch.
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

    skip_files = ["--sysmon", "--skip=configs", "--skip=requirements"]
    with mock.patch.object(checks_superstaq.coverage_, "run", run_coverage):
        check_result = checks_superstaq.all_.run(*skip_files, *sys.argv[1:])

    # Only a full run builds the docs, so only a full run checks the rendered docstrings.
    full_run = not any(
        arg in ("-i", "--incremental") or not arg.startswith("-") for arg in sys.argv[1:]
    )
    sys.exit(check_result or (build_docs.validate_rendered_docstrings() if full_run else 0))
