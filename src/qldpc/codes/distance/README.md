# Exact distances and logical-operator counts: a guide for contributors

This directory is the package `qldpc.codes.distance`.
It computes exact distances of binary codes, counts the logical operators of a given weight in binary CSS codes, and finds light Pauli errors with given syndromes on stabilizer states.
Users start from the docstring of [`__init__.py`](__init__.py), which names the public function or class for each task; this page helps contributors find their way around the code.

Four guides explain the code:

- [problems.md](problems.md): how the package reduces each of its problems to searches, chooses a method for each, and counts by the MacWilliams identity.
- [brouwer_zimmermann.md](brouwer_zimmermann.md): the Brouwer-Zimmermann (BZ) algorithm, the bounds that let qLDPC's BZ searches and counts stop and skip words, and how they recognize and count the words that they examine.
- [brouwer_zimmermann_code.md](brouwer_zimmermann_code.md): how the code runs BZ searches, including their work estimates, heuristics, threads, and coset searches, and what a change must preserve.
- [connected_cluster.md](connected_cluster.md): the connected-cluster search, including its pruning, symmetries, syndrome queries, and threads, and what a change must preserve.

To find the code that a section of a guide explains, grep for the section's label, such as `sec-coset-leader-search`.

<a name="sec-grid"></a>
## Problems and methods

The package solves a few problems, each by several methods, on one thread or several.
The `method` argument of its functions and classes names the method.
Each cell of the table below says whether a problem supports a method, and if so, how the method runs:

- **threads:** the costly work runs on the `num_threads` threads that `SearchTuning` in `_tuning.py` sets; for coset leaders, only batch queries use threads, and a single query runs on one thread;
- **one thread:** runs on one thread regardless of `num_threads`, except where the notes below say otherwise;
- **not yet:** not supported, but it could be;
- **not by design:** not supported, for the reason below the table.

| Problem | `brute_force` | `brouwer_zimmermann` | `connected_cluster` | `macwilliams` | `auto` |
| --- | --- | --- | --- | --- | --- |
| Distance | one thread | threads | threads | not by design | threads |
| Coset weight of a vector | one thread | threads | threads | not by design | threads |
| Coset leaders | not by design | threads | threads | not by design | threads |
| Logical counts | one thread | one thread | not by design | one thread | one thread |

- **Distance** is the minimum weight of a nontrivial word.
  It is computed by the functions of `distances.py` and by the public functions and methods elsewhere in qLDPC that take a `DistanceMethod`, such as `get_distance` and `get_distance_exact` of the code classes.
  `connected_cluster` needs parity checks, so `get_distance_from_generators` does not take it.
- **Coset weight of a vector** is the minimum distance between a vector and a word of a binary classical code, which `ClassicalCode.get_distance_exact(vector=...)` finds by a distance search of `distances.py`.
  [The distance of a vector from a classical code](problems.md#sec-vector-distance) in `problems.md` explains why that search finds it.
  For how `connected_cluster` runs it, see "The distance of a vector from a classical code" under [Vectors with a given syndrome](connected_cluster.md#sec-syndromes) in `connected_cluster.md`.
- **Coset leaders** are the lightest Pauli errors with a given syndrome on a stabilizer state; `CosetLeaderSearch` in `coset_leaders.py` finds them.
- **Logical counts** are the numbers of logical operators of a given weight in a CSS code; `CSSLogicalCounter` in `logical_counts.py` computes them.
  To find its default weight, the distance, a count by `brouwer_zimmermann` or `auto` runs a distance search, which can use threads.

Notes on the cells marked "not by design" or "one thread":

- Coset leaders by brute force: tests check the coset searches against minima that `conftest.py` finds by exhaustive search, and a library method would be practical only for states of about a dozen qubits.
- Counts by `connected_cluster`: for each weight limit, the search finds one word and prunes the rest, and a count above the distance would also need words whose supports are not connected through the checks.
- `macwilliams` for distances and coset problems: it needs a CSS stabilizer code whose X and Z checks have rank at most 63, and has no version for cosets; counts already give the distance that it would find.
- Brute force on one thread: it serves small codes and tests, and `auto` chooses it only when brute force would examine at most `auto_brute_force_max_words` packed 64-bit integers.
- Counts and single coset queries on threads: not yet.

`_grid_test.py` checks that the table lists exactly the methods that each problem supports, and tests every supported cell, in each of its modes, against brute force on small instances.

<a name="sec-terms"></a>
## Terms

These terms have specific meanings in the guides and the code:

- **Sector:** a space of words that a search or count examines separately for nontrivial words.
  For example, the X sector of a CSS stabilizer code holds the X-type operators that commute with the Z stabilizers, and the trivial words of this sector are the X stabilizers.
  [The problem](connected_cluster.md#sec-problem) in `connected_cluster.md` gives the sectors of a CSS subsystem code.
  A search of a classical code, of a qubit code that is not CSS, or of a circuit examines one sector.
- **Search basis** and **information set:** a search basis is a basis that a BZ search or count scans, row reduced on a block of its columns.
  It spans a sector, or, in a coset search, the binary code whose cosets the search examines ([Families for coset searches](brouwer_zimmermann.md#sec-coset-families) in `brouwer_zimmermann.md`).
  The block is an information set if its rank is the dimension of the basis, and rank-deficient otherwise ([Systematic bases and information sets](brouwer_zimmermann.md#sec-information-sets) and [Search bases and rank-deficient blocks](brouwer_zimmermann.md#sec-search-bases) in `brouwer_zimmermann.md`).
  - Code comments and `brouwer_zimmermann_code.md` call a search basis a **set** for short: a full set if its block is an information set, and a partial set otherwise.
  - Identifiers such as `_information_sets/` and `max_information_sets`, and the phrase "family of information sets", say "information sets" but mean the search bases row reduced on them.
- **Certificate:** a lower bound on the weight of the words that a BZ search has neither examined nor skipped ([The stopping certificate](brouwer_zimmermann.md#sec-stopping-certificate) and [Overlapping search bases](brouwer_zimmermann.md#sec-overlapping-bases) in `brouwer_zimmermann.md`; `_information_sets/certificates.py`).
  The search can stop once the certificate reaches `U`, the weight of the lightest word that it has found.
  With completion tables, or with the images of an information set under automorphisms, the certificate bounds only the words lighter than `U` ([The certificate of an automorphism family](brouwer_zimmermann.md#sec-automorphism-certificate) and [Certificates and contracts](brouwer_zimmermann.md#sec-completion-contracts) in `brouwer_zimmermann.md`).
- **Automorphism:** in this package, a permutation of a search's coordinates that maps the set of words searched, and the set of words excluded, each onto itself.
  The public functions take only permutation automorphisms of a code, which permute qudits and apply no single-qudit gates, and lift them to the coordinates of a Pauli problem ([Pauli weight as Hamming weight](brouwer_zimmermann.md#sec-pauli-weight) in `brouwer_zimmermann.md`).
  Elsewhere in qLDPC, an automorphism of a quantum code can also apply single-qudit Clifford gates (see `get_transversal_automorphism_group` in `qldpc.circuits`).

<a name="sec-layout"></a>
## Where to make a change

The names of most modules say what they hold, and the docstring of each module says more.
For the kinds of change below, the file to start in is less obvious:

| To change… | Start in |
| --- | --- |
| The methods that a problem supports, or how their names are checked | The method type of the problem in `distances.py`, `coset_leaders.py`, or `logical_counts.py`, and `_method_names.py`, which checks the names |
| The automatic choice of a method (`method="auto"`) | `distances.py` and `_auto.py`, and `coset_leaders.py` and `logical_counts.py` for coset searches and counts |
| Which sectors a distance search of a CSS code searches | `distances.py` and `_sector_maps.py` |
| The scans of the BZ distance and coset searches | `_brouwer_zimmermann/affine_search.py`, and `_brouwer_zimmermann/affine_instance.py` for the packed instances that they scan |
| Search bases: their families, certificates, and completion tables, and the step from one combination of rows of a search basis to the next | `_information_sets/` |
| The counts, the deformed counters, or `compile_search_setup` | `logical_counts.py`, and `_counting/local_cliffords.py` for the local Clifford gates of deformed counters |
| The input checks, the stabilizers of subsystem codes, and the map from Pauli weight to Hamming weight | `_code_matrices.py` |
| Bit-packed linear algebra over GF(2), which other subpackages share | `src/qldpc/_binary.py` |
| How numba code is compiled and cached | `src/qldpc/_compilation.py` |

Code elsewhere in qLDPC, such as `src/qldpc/codes/common.py`, branches on the names of methods and uses private names of this package.
So grep `src/qldpc` for a problem's method type and its method names before you add a method or change how names are checked, and for a private name before you rename or move it.

<a name="sec-layers"></a>
## Module layers

The main levels of the package, from the top:

1. `coset_leaders.py` and `logical_counts.py`.
2. `distances.py`.
3. `_auto.py`, the automatic choice of a method.
4. The methods `_brouwer_zimmermann/`, `_connected_cluster/`, `_counting/`, and `_brute_force.py`.
5. `_information_sets/`, `_cosets.py`, and `min_weight_bounds.py`, which the methods build on, and `_sector_maps.py`, which `distances.py` uses.
6. `_tuning.py`.
7. `_code_matrices.py`, `_method_names.py`, and `_threads.py`.

A top-level module or subpackage imports only from lower levels, as the [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) requires.
The `_layering_test.py` of the package, and that of each subpackage, lists the full order.
`src/qldpc/codes/common.py` imports this package, so `logical_counts.py` imports the code classes of `qldpc.codes` inside the functions that use them.

## Search settings

The settings of the searches live in `_tuning.py`, whose docstring says what tuning can and cannot change, and how defaults are retuned.
The [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) says when a value should become a setting.

<a name="sec-working-here"></a>
## Tests, threads, and debugging

- Tests sit beside their modules, as the [testing standard](../../../../docs/source/contributing/standards/testing.rst) requires, and `conftest.py` holds the fixtures and helpers that several test files share, such as a count of logical operators by enumeration.
- `python checks/pytest_.py src/qldpc/codes/distance` runs the tests, `python checks/coverage_.py src/qldpc/codes/distance/<module>.py` checks one module's coverage, and `python -m pytest src/qldpc/codes/distance --compile-search-setup` runs the tests with the searches' setup code compiled.
  The [validation commands](../../../../docs/source/contributing/index.rst#validation-commands) list the other checks.
  A test that replaces a function called by compiled-on-request code requests the `plain_search_setup` fixture of `conftest.py`; the fixture's docstring explains why.
- The [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) gives the rules for code that worker threads run, for the data that this code reads, and for decisions made from its results.
  Each method's guide states its own requirements on threads ([Correctness requirements](brouwer_zimmermann_code.md#sec-requirements) in `brouwer_zimmermann_code.md`, or [Correctness requirements](connected_cluster.md#sec-requirements) in `connected_cluster.md`).
  Such data include completion tables, the routes of coset searches, and the tables of a connected-cluster search, and such decisions include those made after each layer or weight limit.
- To debug, set `QLDPC_DISABLE_COMPILATION=1` before importing qLDPC to run its compiled code as plain Python; unlike `NUMBA_DISABLE_JIT=1`, it leaves other packages that use numba, such as galois, compiled.
