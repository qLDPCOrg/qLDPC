#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Run mypy over the tracked Python files, or only over those given or, with -i, those changed."""

import sys

import checks_superstaq

if __name__ == "__main__":
    sys.exit(checks_superstaq.mypy_.run(*sys.argv[1:]))
