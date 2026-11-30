Library map
===========

This page shows what each package of qLDPC does, how the packages connect, and where to read about each topic.
The `qldpc` API reference documents the exact behavior, limitations, and literature of each public name.

Packages
--------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - What it does
   * - `qldpc.codes`
     - Classical, quantum, CSS, and subsystem codes; built-in families; distances; code-capacity logical error rates.
   * - `qldpc.decoders`
     - Decoder specifications, error and observable decoders, and Sinter and windowed decoding.
   * - `qldpc.circuits`
     - Qubit-only Stim circuits: memory experiments, noise models, encoders, fault-tolerance certificates, and transversal gates.
   * - `qldpc.abstract`, `qldpc.objects`, and `qldpc.math`
     - Groups, rings, and arrays over them; Pauli labels and Cayley and chain complexes; symplectic and finite-field helpers.
   * - `qldpc.external` and `qldpc.cache`
     - GAP (with GUAVA and QDistRnd), the optional ``sqetch`` tool for distance bounds, and persistent disk caches.
   * - `qldpc.experimental`
     - Unstable research code, which can change without notice.

Groups, rings, and complexes, and named codes from GAP, are inputs to code constructions.
Code methods call decoders on parity-check matrices for code-capacity estimates and distance bounds.
Qubit codes become Stim circuits, whose detector error models go to decoders directly or through Sinter.
Names that start with an underscore are internal.

Exact results, bounds, estimates, and trust
-------------------------------------------

* Exact: distances from ``get_distance_exact`` and from ``get_distance`` without ``bound=``, logical-operator counts, circuit fault distances, and bounded-propagation certificates, within the limits that their docstrings state, such as a ``cutoff``.
* Upper bounds: ``get_distance_bound`` with every backend.
* Estimates: sampled code-capacity and circuit-level logical error rates.
* Trusted, not verified: recorded parameters of built-in families and online lookups, and arguments that their docstrings call promises or trusted hints.

Where to read more
------------------

* **Data model:** the docstrings of `qldpc.codes.ClassicalCode`, `qldpc.codes.QuditCode`, and `qldpc.codes.CSSCode`, and the `basics notebook <examples/basics.ipynb>`__.
* **Families:** the docstring of each family in `qldpc.codes`, and `qldpc.abstract` for the rings of lifted products.
* **Distances:** the distance methods of each code class, `qldpc.codes.distance`, and `Exact-search performance and tuning <exact_search_tuning.rst>`__.
* **Logical error rates:** the `decoder guide <decoders/index.rst>`__ and the `code-capacity <examples/logical_error_rates/1_code_capacity.ipynb>`__ and `quantum-memory <examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ notebooks.
* **Fault tolerance:** `qldpc.circuits.certify_bounded_fault_propagation`, `qldpc.circuits.get_fault_distance`, and the `fault-tolerance certificates notebook <examples/logical_error_rates/5_fault_tolerance_certificates.ipynb>`__.
* **Support by field:** the methods themselves, which state the fields they accept, and the `decoder guide <decoders/index.rst>`__ for decoders.
* **External tools and caching:** the `installation guide <installation.rst>`__, `qldpc.external.gap`, and `qldpc.cache`.
* **Examples:** the `examples <examples/index.rst>`__ for complete workflows.
* **Contributing:** the `contributing guide <contributing/index.rst>`__.
