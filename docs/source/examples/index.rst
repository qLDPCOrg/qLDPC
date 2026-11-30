Examples
========

These notebooks, in the `examples/ directory <../../../examples>`__ of the repository, show how to use qLDPC, with code to copy and adapt.
Each runs on its own from a fresh kernel.
Their simulations use small sample budgets, so they illustrate workflows rather than benchmark codes.

Getting started
---------------

Start with `qLDPC basics <basics.ipynb>`__ to construct and inspect classical, quantum, subsystem, and nonbinary codes.
The others stand alone: `configuring and using decoders <decoders.ipynb>`__, `bivariate bicycle codes <bivariate_bicycle_codes.ipynb>`__, `quantum Tanner codes <quantum_tanner_codes.ipynb>`__, `adding noise to a Stim circuit <noise_models.ipynb>`__, and `finding transversal Clifford gates <transversal_gates.ipynb>`__.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   basics
   decoders
   bivariate_bicycle_codes
   quantum_tanner_codes
   noise_models
   transversal_gates

.. github display on

.. _examples-logical-error-rates:

Logical error rates
-------------------

Each notebook of this numbered series answers its own question, and none needs another's results:

* `Code capacity <logical_error_rates/1_code_capacity.ipynb>`__: a code and decoder with perfect checks.
* `Fixed-basis memory <logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__: noisy memory circuits, one logical basis at a time.
* `Combined-basis memory <logical_error_rates/3_quantum_memory_combined.ipynb>`__: both logical bases in one memory circuit.
* `State preparation <logical_error_rates/4_state_preparation.ipynb>`__: logical error and discard rates of a flagged preparation circuit.
* `Fault-tolerance certificates <logical_error_rates/5_fault_tolerance_certificates.ipynb>`__: exact fault distances, and bounded fault propagation in state preparation.
* `Steane-swap QEC <logical_error_rates/6_steane_qec.ipynb>`__: a complete error-correction cycle with fresh encoded blocks.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   logical_error_rates/1_code_capacity
   logical_error_rates/2_quantum_memory_x_or_z
   logical_error_rates/3_quantum_memory_combined
   logical_error_rates/4_state_preparation
   logical_error_rates/5_fault_tolerance_certificates
   logical_error_rates/6_steane_qec

.. github display on

Specialized topics
------------------

Self-contained examples on narrower topics:

* `Individual-observable rates <logical_error_rates/specialized/per_observable_error_rates.ipynb>`__: which logical observables fail, and whether together.
* `Sliding-window decoding <logical_error_rates/specialized/sliding_window_decoding.ipynb>`__: decoding long detector histories a window at a time.
* `AlphaSyndrome <logical_error_rates/specialized/alpha_syndrome.ipynb>`__: choosing a syndrome-extraction schedule.
* `Magic-state preparation proxy <logical_error_rates/specialized/magic_state_proxy.ipynb>`__: flag post-selection in a Clifford proxy of a magic-state preparation.
* `TQEC circuits <logical_error_rates/specialized/decoding_tqec_circuits.ipynb>`__: decoding lattice-surgery circuits that TQEC generates.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   logical_error_rates/specialized/alpha_syndrome
   logical_error_rates/specialized/decoding_tqec_circuits
   logical_error_rates/specialized/magic_state_proxy
   logical_error_rates/specialized/per_observable_error_rates
   logical_error_rates/specialized/sliding_window_decoding

.. github display on

Experimental
------------

These notebooks use ``qldpc.experimental``, whose API is unstable and may change without notice: `lattice surgery <lattice_surgery.ipynb>`__ and `scoring logical state preparation by its effect on later error correction <experimental/logical_state_preparation.ipynb>`__.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   lattice_surgery
   experimental/logical_state_preparation

.. github display on
