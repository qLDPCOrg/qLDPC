Decoders
========

This page shows how to choose a decoder, build it, and pass it to code-capacity estimates and to Sinter.
`Using your own decoder <custom.rst>`__ covers decoders that you write, and the `decoders notebook <../examples/decoders.ipynb>`__ walks through decoding.

Choosing and building a decoder
-------------------------------

A decoder specification, a `qldpc.decoders.DecoderSpec`, chooses a decoding algorithm and its options, as in ``decoders.bp_osd(max_iterations=30)``.
The `decoder reference <reference.rst>`__ lists the specifications, and `Additional decoders <../installation.rst#installation-decoders>`__ explains how to install the optional ones.
Over fields other than GF(2), use `qldpc.decoders.guf` or `qldpc.decoders.lookup`, or, over a prime field, `qldpc.decoders.ilp`.
The other decoders support only binary matrices, and raise an error for a field array over another field.

``spec.build(matrix)`` builds an error decoder, a `qldpc.decoders.ErrorDecoder`, whose ``decode_errors`` infers an error from a syndrome:

.. code-block:: python

   import numpy as np

   from qldpc import codes, decoders

   code = codes.RepetitionCode(5)
   error_decoder = decoders.bp_osd(max_iterations=30).build(code.matrix)
   correction = error_decoder.decode_errors(np.array([1, 0, 0, 0]))

``spec.build_observable_decoder(dem)`` builds an observable decoder, a `qldpc.decoders.ObservableDecoder`, whose ``decode_observables`` predicts which observables of a detector error model flip:

.. code-block:: python

   import stim

   dem = stim.DetectorErrorModel("error(0.1) D0 D1 L0\n error(0.1) D1")
   observable_decoder = decoders.mwpm().build_observable_decoder(dem)
   events = np.array([1, 0])
   predicted_flips = observable_decoder.decode_observables(events)

.. _decoder-workflows:

Workflows
---------

Code-capacity estimates
~~~~~~~~~~~~~~~~~~~~~~~

Pass a specification as ``decoder=`` to a code-capacity estimate, such as `qldpc.codes.CSSCode.get_logical_error_rate_func`; the `code-capacity notebook <../examples/logical_error_rates/1_code_capacity.ipynb>`__ has a complete example:

.. code-block:: python

   code = codes.SurfaceCode(3)
   estimator = code.get_logical_error_rate_func(
       num_samples=10_000,
       decoder=decoders.mwpm(),
       seed=0,
   )
   logical_error_rate, stderr = estimator(np.logspace(-4, -2, 5))

Sinter
~~~~~~

Pass a specification to a `qldpc.decoders.SinterDecoder`, or to a `qldpc.decoders.SlidingWindowDecoder`, which needs a specification that infers errors:

.. code-block:: python

   sinter_decoder = decoders.SinterDecoder(decoder=decoders.mwpm())
   sliding_decoder = decoders.SlidingWindowDecoder(
       window_size=5, stride=2, decoder=decoders.bp_osd(max_iterations=30)
   )

Then pass the decoder to Sinter under the name that the task uses; the `quantum-memory notebook <../examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ has a complete example:

.. code-block:: python

   import sinter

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

.. github display off

.. toctree::
   :hidden:

   custom
   reference

.. github display on
