Testing standard
================

This standard covers what tests should guard and the conditions under which they run.

* Every module under ``src/``, other than an ``__init__.py`` or ``conftest.py`` file, needs its own co-located ``*_test.py``.
  In the coverage gate, ``checks/coverage_.py``, that file must cover the module and itself fully.
  The gate credits a module only with the lines that its own test file runs in the test process, not in subprocesses.
  Between test files on one pytest worker, it resets the shared fixtures and qLDPC's ``functools`` caches, but not other module-level state.
  Reach a hard-to-reach branch with a focused test rather than a broad scenario.
* The coverage gate runs qLDPC's compiled functions as plain Python, so that coverage can trace them.
  So every test must be fast as plain Python.
  CI also runs some test files with these functions compiled, in the compiled runs of the `validation commands <../index.rst#validation-commands>`__.
  A test of behavior that only compiled code has must also pass as plain Python, and must be in a test file that a compiled run selects, unless it compiles its own functions even in the coverage gate, as ``src/qldpc/_compilation_test.py`` does.
* Tests run with network sockets disabled.
  Mock only external boundaries such as web, subprocess, clipboard, prompt, random draws, and optional-package paths, or a module's own thin wrappers around them, never the logic under test, and do not add a live-service test.
* A test may wrap a function so that the wrapper records its arguments or results and passes them through unchanged, to observe behavior that no result of the code under test shows.
  Such a wrapper is not a mock, since the function still runs.
* Disk caches are bypassed while pytest is imported, so tests must not depend on cache persistence.
* Pytest turns every ``DeprecationWarning`` and ``FutureWarning`` into an error, so tests use the modern API, and test deprecated usage and future-change warnings with ``pytest.warns`` (see `Deprecation standard <deprecations.rst>`__).
  This applies to warnings from other packages too; avoid the call that triggers one, or add a narrow ``ignore`` entry to ``filterwarnings`` in ``pyproject.toml``.
* A test should guard behavior that matters: results, invariants, documented errors, and contracts between modules.
  Do not pin implementation choices such as internal call order, cache layouts, or incidental error-message wording.
  Some heuristics choose among routes that each give a correct result, such as search methods with different costs.
  For such a heuristic, test that each route gives correct results, and that cases far from its thresholds take the intended route.
  Its thresholds are implementation choices, even where documented.
  But test the nearest cases on each side of any threshold past which a route would fail or give a wrong result even with unlimited time and memory.
  A test may call a private helper of the module that it tests to check the helper's contract or reach coverage, and may set private state of objects to construct a case, but should not assert on private state.
* Keep tests minimal, both individually and in total.
  Use the smallest code, field, or circuit that exercises the behavior.
  Keep deterministic cases that guard distinct behavior.
  For randomized checks, use a small sample that exercises meaningful variation, and justify larger samples by the failures they help detect.
  A change that reuses tested code needs at most a small test of the new integration, and none if existing tests already cover it.
* Prefer independent oracles (rank, commutation, row-space identities, or brute force on small instances) over values that the code under test computed or cached.
  Checking a stored value against an independent expected value, such as one from the literature, is not tautological; deriving the expected value from the code under test is.
* Keep tests that reproduce results from the literature, and cite the source in the test.
* Tests run in random order with a per-run random seed (pytest-randomly), so they must not depend on order.
  Seed random inputs from ``pytestconfig.getoption("randomly_seed")`` for reproducibility, and make sure that the assertions hold for every seed; otherwise use a fixed seed.
  Coverage must not depend on random draws, the test's or the code's, even with a fixed seed; check this by reasoning, not by trying seeds.
  Reach a line that runs only for some draws with a test that runs it whatever is drawn, or else replace the draws with fixed values that they could take.
* Check that a new or rewritten test fails when the behavior it guards is broken.
