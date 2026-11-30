Contributing
============

Contributing in brief
---------------------

1. Read the `project goals <../../../README.md#sec-goals>`__, and let them guide your change's scope, design, validation, and explanation.
2. Install qLDPC as the `development installation <development-installation_>`__ describes.
3. Find your kind of change in the `kinds-of-change table <kinds-of-change_>`__, and read the standards that it lists before editing.
4. While you work, run the drafting checks of the `validation commands <validation-commands_>`__.
5. Open a pull request, with a description that follows the `pull request standard <standards/pull_requests.rst>`__.
6. Maintainers review each pull request against the `standards <standards/index.rst>`__, often with AI agents, as `reviewing changes <reviewing.rst>`__ describes.
   You need not run that review yourself.

Contributors and maintainers
----------------------------

This guide and the `standards <standards/index.rst>`__ are for everyone who changes qLDPC.
AI-assisted changes must meet the same standards as other changes.
`Reviewing changes <reviewing.rst>`__ describes how changes are reviewed in the maintainer workflow.
`Decisions and recommendations <decisions.rst>`__ describes how decisions are recommended and made.
Maintainers and AI agents follow these pages; other contributors need not read them.
The README states how `qLDPC uses AI assistants <../../../README.md#sec-ai-usage>`__.
AI agents, including contributors' own, follow `AGENTS.md <../../../AGENTS.md>`__.

.. _kinds-of-change:

Kinds of change
---------------

Every change follows the `code <standards/code.rst>`__, `writing <standards/writing.rst>`__, and `testing <standards/testing.rst>`__ standards.
Some kinds of change have further requirements:

.. list-table::
   :header-rows: 1

   * - Change
     - Further requirements
   * - Code construction
     - Implementation standard: `code constructions <standards/implementation.rst#implementation-code-constructions>`__ and `algebra and code state <standards/implementation.rst#implementation-algebra>`__
   * - Code-core algebra or cached state
     - Implementation standard: `algebra and code state <standards/implementation.rst#implementation-algebra>`__
   * - Decoder
     - `Decoder standard <standards/decoders.rst>`__
   * - Circuit or tableau tool
     - Implementation standard: `circuits <standards/implementation.rst#implementation-circuits>`__
   * - External integration or caching
     - Implementation standard: `external systems and caching <standards/implementation.rst#implementation-external-systems>`__
   * - Documentation or example
     - Writing standard: `where documentation belongs <standards/writing.rst#writing-documentation>`__ and `example notebooks <standards/writing.rst#writing-notebooks>`__
   * - Public name, argument, mode, or default
     - `Deprecation standard <standards/deprecations.rst>`__

.. _development-installation:

Development installation
------------------------

For work on qLDPC itself, clone the repository and install it in editable mode with its development dependencies:

.. code-block:: bash

   git clone https://github.com/qLDPCOrg/qLDPC.git
   cd qLDPC
   python -m pip install -e '.[dev]'

.. _validation-commands:

Validation commands
-------------------

CI's exact environments and commands are in ``.github/workflows/``.

.. list-table::
   :header-rows: 1

   * - Command
     - Purpose
   * - ``python checks/pytest_.py [paths]``
     - The pytest suite, or the tests under the given paths; does not execute notebooks by default
   * - ``python -m pytest src/qldpc/codes/common_test.py::test_name -v``
     - One focused test
   * - ``python checks/pytest_.py --notebook examples/decoders.ipynb examples/basics.ipynb examples/noise_models.ipynb``
     - Execute the notebooks that CI executes, with their dependencies installed
   * - ``python checks/format_.py --check`` or ``--fix``
     - Check, or apply, Ruff and ``pyproject.toml`` formatting
   * - ``python checks/lint_.py``
     - Ruff lint
   * - ``python checks/mypy_.py``
     - mypy with the repository's typing settings, over source and tests
   * - ``python checks/coverage_.py``
     - Per-module tests and coverage, as in CI: the coverage gate that the `testing standard <standards/testing.rst>`__ describes
   * - ``python -m pytest src/qldpc --compiled-module-tests``
     - Compiled run, as in CI: the test files of the modules that define compiled functions, with the always-compiled functions compiled
   * - ``python -m pytest src/qldpc/codes/distance --compile-search-setup``
     - Compiled run, as in CI: the distance tests, with the compiled-on-request functions compiled too
   * - ``python checks/build_docs.py``
     - Strict Sphinx and notebook documentation build, from scratch
   * - ``python checks/all_.py``
     - Formatting, lint, mypy, ``coverage_.py``, and (on full runs) the docs build

Checks come in three tiers by cost.
The first two, the drafting checks, run while a change is in progress, including during a `review <reviewing.rst>`__ and in a draft pull request.

* **Anytime:** ``format_.py --check``, ``lint_.py``, and ``mypy_.py`` over the whole repository.
  To apply formatting to changed files, run ``python checks/format_.py --fix -i``.
  ``format_.py`` always checks ``pyproject.toml`` as well, and without ``--check`` it rewrites that file.
* **As needed:** targeted tests of the change, selected by function or by the test file of a changed module.
  Run ``pytest_.py`` only on selected paths, since over the whole repository it largely repeats the test run of ``coverage_.py``.
  When targeted tests do not settle whether a module's own tests cover it fully, or pass and run fast as plain Python, run ``coverage_.py`` on the module and its test file.
* **Extended:** the anytime checks, ``coverage_.py`` over the whole repository, the compiled runs, and ``build_docs.py``: the checks that CI runs on every pull request, other than the notebook runs.

CI runs on pull requests that are ready for review, not on drafts.
It also runs the checks that need extra dependencies or platforms, such as the notebook and GAP integration tests, so these need not run locally.
Make the compiled runs locally only in the extended checks, or as targeted tests of a change to compiled code.
To re-balance the coverage shards, run the "Store test durations" workflow from the Actions tab, then ``python checks/_fetch_test_durations.py``, and commit the updated ``.test_durations``.

Every check script except ``build_docs.py`` accepts explicit files, or ``-i/--incremental [REVISION ...]``.
The incremental mode checks only the files changed since the merge base with ``upstream/main``, ``origin/main``, or ``main`` (the first that exists), or with the given revisions.
Check scripts find files through Git, so stage new files with ``git add`` before checking them.

Refreshing the saved outputs of a changed notebook, as the `writing standard <standards/writing.rst>`__ requires, is part of writing the change, not a check; the docs build renders those outputs without running code.
If a notebook runner starts its kernel from ``examples/``, put the absolute path of this checkout's ``src`` directory in ``PYTHONPATH``.
The TQEC notebook (``examples/logical_error_rates/specialized/decoding_tqec_circuits.ipynb``) requires Python 3.11--3.13, since its pinned TQEC dependency does not support Python 3.14.

.. github display off

.. toctree::
   :hidden:

   standards/index

.. github display on
