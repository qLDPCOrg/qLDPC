Examples
========

These notebooks live in the `examples/ directory <../../../examples>`__ of the repository.
They serve three purposes: an introduction to using ``qLDPC``, pedagogical material for learning about quantum error correction, and code you can copy and adapt for your own use case.

Each notebook runs independently from a fresh kernel.
Setup cells install qLDPC and any additional packages needed by that notebook into the active kernel.
Workflow cells use ordinary Python, but a script must place calls to ``sinter.collect`` or TQEC's Sinter runner under an ``if __name__ == "__main__":`` guard because Sinter starts worker processes with Python's spawn method.
The stored simulations use bounded sample budgets for documentation; they are not publication-quality benchmarks.

Getting started
---------------

Start with `qLDPC basics: classical and quantum codes <basics.ipynb>`__ for matrix-defined classical and CSS codes, logical operators, Tanner graphs, subsystem-code terminology, and codes over other finite fields.
The other notebooks in this group are standalone technical examples: `configuring and using decoders <decoders.ipynb>`__, `bivariate bicycle codes <bivariate_bicycle_codes.ipynb>`__, `quantum Tanner codes <quantum_tanner_codes.ipynb>`__, `adding noise to a Stim circuit <noise_models.ipynb>`__, and `finding transversal Clifford gates <transversal_gates.ipynb>`__.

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

The numbered route progresses from sampled logical error rates of codes and memory circuits to state preparation, exact fault-tolerance certificates, and a complete error-correction workflow.
Each notebook answers a different scientific question, and none relies on files or state produced by an earlier notebook.

* `Code capacity <logical_error_rates/1_code_capacity.ipynb>`__ isolates the code and decoder with perfect checks.
* `Fixed-basis memory <logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ includes circuit-level faults and tracks one logical basis at a time.
* `Combined-basis memory <logical_error_rates/3_quantum_memory_combined.ipynb>`__ uses ideal reference qubits to track both logical bases in one diagnostic experiment.
* `State preparation <logical_error_rates/4_state_preparation.ipynb>`__ samples logical error and discard rates of a flagged preparation circuit.
* `Fault-tolerance certificates <logical_error_rates/5_fault_tolerance_certificates.ipynb>`__ computes the fault distance of memory circuits, checks bounded fault propagation in state preparation, and lists the faults that a flag must catch.
* `Steane-swap QEC <logical_error_rates/6_steane_qec.ipynb>`__ uses fresh encoded blocks in a complete correction workflow.

For a memory study, follow the first three notebooks and then the fault-distance section of the certificates notebook.
For preparation protocols, start directly with state preparation, then continue to its certificate and to Steane-swap QEC; the ideal-reference construction of Steane-swap QEC is explained in the combined-basis memory notebook.
These are suggested reading routes, not execution prerequisites.
The Sinter examples on this route use one worker by default and keep collected statistics separate from plotting.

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

Self-contained logical-error-rate examples on narrower topics that fall outside the progressive series above:

* `Individual-observable rates <logical_error_rates/specialized/per_observable_error_rates.ipynb>`__ unpacks aggregate memory failures into the failures of each logical observable and logical qubit.
* `Sliding-window decoding <logical_error_rates/specialized/sliding_window_decoding.ipynb>`__ decodes longer detector histories a window at a time.
* `AlphaSyndrome <logical_error_rates/specialized/alpha_syndrome.ipynb>`__ explores syndrome-extraction schedules.
* `Magic-state preparation proxy <logical_error_rates/specialized/magic_state_proxy.ipynb>`__ applies preparation diagnostics to a circuit inspired by a non-Clifford protocol, without simulating that protocol.
* `TQEC circuits <logical_error_rates/specialized/decoding_tqec_circuits.ipynb>`__ connects externally generated lattice-surgery circuits to qLDPC decoders.
  It requires Python 3.11--3.13 because its pinned ``tqec==0.2.0`` dependency does not support Python 3.14.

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

Examples built on ``qldpc.experimental``, whose public API is unstable and may change without notice.
The `lattice-surgery notebook <lattice_surgery.ipynb>`__ is an advanced, bounded tutorial with separate scripts for publication-scale data collection.
The `notebook on comparing logical state-preparation circuits <experimental/logical_state_preparation.ipynb>`__ scores noisy preparation circuits by the change that they cause in the failure probability of a short run of Steane error-correction steps, from one calibration of that run.

.. github display off

.. toctree::
   :maxdepth: 1
   :hidden:

   lattice_surgery
   experimental/logical_state_preparation

.. github display on
