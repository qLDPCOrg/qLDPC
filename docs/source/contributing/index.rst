Contributing
============

Contributing in brief
---------------------

1. Read the `project goals <../../../README.md#sec-goals>`__, and let them guide your change.
2. Install qLDPC as the `development installation <development-installation_>`__ describes.
3. Find your kind of change in the `kinds-of-change table <kinds-of-change_>`__, and read the standards that it lists before editing.
4. While you work, run the drafting checks of the `validation commands <validation-commands_>`__.
5. Open a pull request, with a description that follows the `pull request standard <standards/pull_requests.rst>`__.
6. Maintainers review each pull request against the `standards <standards/index.rst>`__, as `reviewing changes <reviewing.rst>`__ describes.
   You need not run that review yourself.
   AI-assisted changes meet the same standards as other changes, and AI agents, including contributors' own, follow `AGENTS.md <../../../AGENTS.md>`__.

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

Clone the repository and install it in editable mode with its development dependencies:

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
   * - ``python checks/format_.py --check`` or ``--fix``
     - Check, or apply, formatting; without ``--check``, this also rewrites ``pyproject.toml``
   * - ``python checks/lint_.py``
     - Ruff lint
   * - ``python checks/mypy_.py``
     - mypy, over source and tests
   * - ``python checks/pytest_.py [paths]``
     - The tests, or those under the given paths
   * - ``python checks/coverage_.py``
     - The coverage gate that the `testing standard <standards/testing.rst>`__ describes
   * - ``python -m pytest src/qldpc --compiled-module-tests``
     - Compiled run: the test files of the modules that define compiled functions
   * - ``python -m pytest src/qldpc/codes/distance --compile-search-setup``
     - Compiled run: the distance tests, with the set-up code of distance and count searches compiled
   * - ``python checks/build_docs.py``
     - Strict documentation build, from scratch

Every check script except ``build_docs.py`` accepts explicit files, or ``-i/--incremental [REVISION ...]`` to check the files changed since the merge base with the main branch or with the given revisions, as its ``--help`` describes.
Check scripts find files through Git, so stage new files with ``git add`` before checking them.

Checks come in three tiers by cost.
The first two, the drafting checks, run while a change is in progress, including during a `review <reviewing.rst>`__ and in a draft pull request.

* **Anytime:** ``format_.py --check``, ``lint_.py``, and ``mypy_.py`` over the whole repository.
* **As needed:** targeted tests of the change, such as the test files of changed modules.
  When it is unclear whether a module's test file covers it fully, or whether its tests pass and stay fast with compilation disabled, run ``coverage_.py`` on the module and its test file.
  Make the compiled runs locally only in the extended checks, or as targeted tests of a change to compiled code.
* **Extended:** the anytime checks, ``coverage_.py`` over the whole repository, the compiled runs, and ``build_docs.py``: the checks that CI runs on every pull request, other than the notebook runs.

CI runs on pull requests that are ready for review, not on drafts.
It also runs the checks that need extra dependencies or platforms, such as the notebook and GAP integration tests, so these need not run locally.
Refreshing a changed notebook's saved outputs, which the `writing standard <standards/writing.rst>`__ requires, is part of writing the change, not a check; the docs build renders those outputs without running code.
If a notebook runner starts its kernel from ``examples/``, put the absolute path of this checkout's ``src`` directory in ``PYTHONPATH``.

.. github display off

.. toctree::
   :hidden:

   standards/index

.. github display on
