Code standard
=============

This standard covers which names are public, how source files are organized, and how to keep code simple and clear.
The `writing standard <writing.rst>`__ covers the prose of comments and docstrings.

Public API and private code
---------------------------

* A name is public if it is broadly useful to researchers and engineers, and private if it is plumbing that makes qLDPC work.
  Where a name is used, such as in other modules or in notebooks, does not decide this.
* Plain names defined in public modules (no underscore anywhere in the import path) are public API.
* ``src/qldpc/__init__.py`` exports subpackages, and each subpackage's ``__all__`` lists the public names that it re-exports.
  Re-export only what typical users reach for, leave specialized public tools at their module path, give each public object one canonical public path, and put utilities that several packages share in a neutral top-level module such as ``qldpc.math``.
  Preserve public import paths when moving implementation code.
* Module-level underscore names, and a class's underscore attributes and methods, may be used anywhere in their top-level subpackage, such as ``qldpc.codes`` or ``qldpc.decoders``, but not outside it.
  Each top-level module, such as ``qldpc.math``, is its own scope.
* Private modules, with an underscore anywhere in their import path, exist only for plumbing shared across subpackages or for a substantial standalone topic.
  Name them by topic, never ``_common``, ``_util``, ``_helpers``, or ``_misc``, and use plain names for what other modules use.
  A private subpackage is imported only from within its parent package, even elsewhere in its top-level subpackage, apart from tests and ``conftest.py`` files.
* ``qldpc/_utils.py`` holds Python-level plumbing only: warning stack levels and docstring formatting.
* Public objects are defined in public modules; never re-export a private module's object as public API.
* Everything under ``src/qldpc/experimental/`` is unstable, can change without a deprecation period, and is exempt from these private-name rules, as are the research scripts in ``experiments/``.
  For a released experimental API, prefer a `deprecation <deprecations.rst>`__ to breaking callers when the old behavior is easy to preserve.

.. _code-organization:

Code style and organization
---------------------------

* Every source file starts with ``# SPDX-License-Identifier: Apache-2.0``, a blank line, and a module docstring whose first line summarizes the module.
* Keep Python source lines at most 100 columns long.
* Preserve a module's existing section headings and organization when adding code, and add a section when new functionality does not fit an existing one.
* Start each section with a line of 100 ``#`` characters followed by a one-line ``# title`` comment.
* Put important user-facing APIs first within modules and sections, and keep related public entry points together.
* Within each section, put plain names before underscore names, except where code that runs at import time (a base class, decorator, default argument, or module-level call) needs an underscore name first.
  Put a helper in the section of the code that mainly uses it, or in a final helper section if several sections share it, and do not move existing helpers merely because their usage changes.
  Private constants and types may sit near the imports.
* Within a class, put public methods first (for decoders, the decode methods) and private helper methods after them.
* Do not copy transient project history, machine-specific paths, or local-session instructions into any committed file, including code, tests, configuration, and documentation.
* An experiment in ``experiments/`` commits no data files, such as sampled codes, circuits, tables from the literature, or results, and no checksums of data generated for it in any file.
  Data files worth keeping live in a separate data repository, and the experiment uses them from a directory that Git ignores.
  Its Python code may still define what it runs.
  It may also hold small tables that others published, such as reference distances, but not data generated for it, such as sampled codes or results.
  An experiment that reproduces a published paper, such as an arXiv preprint, may also commit the paper's small, final data in one subdirectory, such as ``experiments/code_annealing/paper_data/``.
  Its configuration files hold only its settings, which may pin a public source that it fetches or draws from, other than the data repository.
* Numba code uses ``always_compiled`` or ``compiled_on_request`` from ``qldpc/_compilation.py``, never ``njit(cache=True)``; that module's docstring says which to use, and ``_compiled_code_rules_test.py`` enforces its rules.
* ``src/qldpc/_code_style_test.py`` checks license headers, section headers, and the order of plain and underscore names.
* Give each feature that users or other packages use one home.
  The home is a module or subpackage that is named for the feature and holds its entry points, such as ``qldpc.codes.distance`` for exact distances of binary codes.
  Code elsewhere that offers the feature, such as a method of a code class, calls into its home rather than reimplementing it.
* In each package that has a ``_layering_test.py``, such as ``qldpc.circuits``, ``qldpc.codes.distance``, and ``qldpc.decoders``, the top-level modules and subpackages import each other in layers, as ``check_import_layering`` in ``src/qldpc/conftest.py`` describes and enforces.
  Add each new top-level module or subpackage to a layer in the package's ``_LAYERS``, and layer another package by adding a ``_layering_test.py`` that calls ``check_import_layering``.
* In ``qldpc.codes.distance``, a value whose best choice depends materially on the user, the code, or the machine, and that changes no result that the API guarantees, is a field of ``SearchTuning`` in ``_tuning.py``, not an argument of a public function.
  If qLDPC fixes such a value at import, as it does the size of a cache, it is a constant of ``_tuning.py``.
  Each field and constant of ``_tuning.py`` has a comment saying what it controls.
  A search reads the active tuning once and passes down the values that it needs, and a cache that outlives a search is keyed by the fields on which its entries depend.
  Change a default only when its heuristic changes, or when a check shows that its assumption, such as the cost of a step, is off by more than a factor of about 3, never to gain a factor of two on particular codes.
* Code that the workers of ``qldpc.codes.distance._threads`` run takes tuning values from its search, never from ``_tuning.get_tuning``, and calls no numba code compiled with ``parallel=True``, such as some functions of galois.
  A change to that code, to the data that it reads, or to a decision made from its results meets the thread requirements in the guide to that code, such as those in ``src/qldpc/codes/distance/brouwer_zimmermann_code.md#sec-requirements`` for the Brouwer-Zimmermann method.
* Do not weaken a failure with ``noqa``, ``type: ignore``, or coverage exclusions unless the exceptional condition is real and documented.

.. _simplicity-and-clarity:

Simplicity and clarity
----------------------

* Make significant tradeoffs explicit, and keep the supported scope maintainable.
* Keep code only as complex as its uses require.
  Avoid storing data that can be derived from other stored data, accepting arguments that are unused or derivable from other arguments, and adding options, parameters, or code paths that nothing uses.
  Reuse existing implementations, such as ``qldpc._binary``, rather than duplicating them, and remove dead code and comments that describe removed designs.
  Deliberate exceptions are fine when a clear benefit, such as a performance gain at negligible cost, justifies them; explain the reason in a comment.
* Choose names that describe what they hold or do.
  Make a name as specific as the thing it names: a general name for a general tool, and a specific name for a special case.
* Do not let an option choose the type of a result, whether the option is a bool, a mode string, or an optional selector such as ``pauli=None``.
  Give each type its own entry point, or return one object that holds the results of every choice.
  For example, a decoder specification builds an error decoder with ``build`` and an observable decoder with ``build_observable_decoder``.
  A result's type may still follow the type of an input that the result is built from or added to, as ``to_circuit(append_to=circuit)`` returns a circuit of the type passed in.
* Split a long block of code into paragraphs separated by blank lines.
  Start each paragraph with a comment that says what it does.
  A reader should be able to follow the outline of the code from these comments alone.
