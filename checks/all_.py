#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run the formatting, lint, mypy, and coverage checks, and on a full run, build the docs."""

import sys
from unittest import mock

import build_docs
import checks_superstaq
import coverage_
import pytest_


def run_coverage(*args: str, exit_on_failure: bool = False, silent: bool = False) -> int:
    """Run ``coverage_.py`` as the coverage step of the combined check.

    ``coverage_.py`` takes neither ``exit_on_failure`` nor ``silent``, so a coverage failure does
    not stop the combined check early.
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
