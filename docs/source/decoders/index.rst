Decoders
========

A decoder interprets syndromes or detection events to infer errors or predict their effect on logical observables.
A decoder specification, a `qldpc.decoders.DecoderSpec`, defines a decoding algorithm and its options.
Create one, such as ``spec = qldpc.decoders.bp_osd(...)``, to choose a decoder.
Any ``decoder=`` argument, such as that of `qldpc.codes.CSSCode.get_logical_error_rate_func`, accepts a decoder specification, or your own decoder class or factory.
The `decoders example notebook <../examples/decoders.ipynb>`__ walks through decoding, and `Workflows <decoder-workflows_>`__ below shows how to pass decoders to code-capacity estimates and to Sinter.

* `Using your own decoder <custom.rst>`__ covers the contract that a decoder of your own implements in each workflow.
* `Decoder reference <reference.rst>`__ documents every specification helper and detailed decoding results.

Built-in decoders
-----------------

qLDPC provides specification helpers, such as `qldpc.decoders.bp_osd`, for its built-in decoders, and the `decoder reference <reference.rst#specification-helpers>`__ documents each of them.
Some decoders need optional packages; `Additional decoders <../installation.rst#installation-decoders>`__ explains how to install them.

Inferring errors
~~~~~~~~~~~~~~~~

An error decoder, a `qldpc.decoders.ErrorDecoder`, infers errors from a syndrome with ``.decode_errors``.
You can compile an error decoder for a parity check matrix with ``.build(parity_check_matrix)``:

.. code-block:: python

   import numpy as np

   from qldpc import codes, decoders

   code = codes.RepetitionCode(5)
   syndrome = np.array([1, 0, 0, 0])

   decoder_spec = decoders.bp_lsd(max_iter=30, bp_method="minimum_sum")
   error_decoder = decoder_spec.build(code.matrix)
   correction = error_decoder.decode_errors(syndrome)

Predicting observable flips
~~~~~~~~~~~~~~~~~~~~~~~~~~~

An observable decoder, a `qldpc.decoders.ObservableDecoder`, predicts observable flips with ``.decode_observables``.
Use ``.build_observable_decoder(dem)`` to compile an observable decoder for a detector error model:

.. code-block:: python

   import numpy as np
   import stim

   from qldpc import decoders

   dem = stim.DetectorErrorModel("error(0.1) D0 D1 L0\n error(0.1) D1")
   observable_decoder = decoders.mwpm().build_observable_decoder(dem)
   events = np.array([1, 0])
   predicted_flips = observable_decoder.decode_observables(events)

``DecoderSpec.infers_errors`` reports whether a specification can build an error decoder, and ``DecoderSpec.predicts_observables_natively`` whether it predicts observable flips without inferring errors.

.. _decoder-workflows:

Workflows
---------

Code-capacity logical error rate estimates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a decoder specification as ``decoder=``, and see the `code-capacity notebook <../examples/logical_error_rates/1_code_capacity.ipynb>`__ for a complete example:

.. code-block:: python

   import numpy as np

   from qldpc import codes, decoders

   code = codes.SurfaceCode(3)
   estimator = code.get_logical_error_rate_func(
       num_samples=10_000,
       decoder=decoders.mwpm(),
       seed=0,
   )
   logical_error_rate, stderr = estimator(np.logspace(-4, -2, 5))

Using decoders with Sinter
~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a decoder specification to a `qldpc.decoders.SinterDecoder`, or to a subclass such as the `qldpc.decoders.SlidingWindowDecoder`:

.. code-block:: python

   sinter_decoder = decoders.SinterDecoder(
       decoder=decoders.mwpm(),
       decompose_errors=True,
   )

   sliding_decoder = decoders.SlidingWindowDecoder(
       window_size=5,
       stride=2,
       decoder=decoders.bp_lsd(max_iter=30),
   )

Pass the configured decoder to Sinter under the same name used by the task:

.. code-block:: python

   import sinter
   import stim

   circuit = stim.Circuit.generated(
       "repetition_code:memory", distance=3, rounds=3, after_clifford_depolarization=0.01
   )
   stats = sinter.collect(
       tasks=[sinter.Task(circuit=circuit, decoder="mwpm")],
       custom_decoders={"mwpm": sinter_decoder},
       num_workers=1,
       max_shots=100,
       print_progress=False,
   )

See the `quantum-memory notebook <../examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ for a circuit-level sampling example.
A ``SlidingWindowDecoder`` needs a specification that infers errors, or a custom error-decoder factory that accepts each window's DEM.

.. github display off

.. toctree::
   :hidden:

   custom
   reference

.. github display on
