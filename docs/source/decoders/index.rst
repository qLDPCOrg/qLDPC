Decoders
========

A decoder interprets syndromes or detection events to infer errors or predict their effect on logical observables.
qLDPC uses decoders to estimate logical error rates and to bound code distances.
A decoder specification, a `qldpc.decoders.DecoderSpec`, defines a decoding algorithm and its options.
Create one, such as ``spec = qldpc.decoders.bp_osd(...)``, to choose a decoder.
Any method with a ``decoder=`` argument, such as `qldpc.codes.CSSCode.get_logical_error_rate_func` (see, for example, the `code-capacity notebook <../examples/logical_error_rates/1_code_capacity.ipynb>`__), accepts and uses a decoder specification to internally compile a decoder for a fixed parity check matrix or detector error model.
You can also pass your own decoder class or factory as ``decoder=``.
The `decoders example notebook <../examples/decoders.ipynb>`__ walks through these workflows, and `Workflows <decoder-workflows_>`__ below covers code-capacity estimates and Sinter, including sliding-window decoding.

* `Using your own decoder <custom.rst>`__ covers the contract that a decoder of your own implements in each workflow.
* `Decoder reference <reference.rst>`__ documents every specification helper, backend notes, detailed decoding results, and lookup-table outputs.

Built-in decoders
-----------------

qLDPC provides specification helpers, such as ``qldpc.decoders.bp_osd``, for its built-in decoders, and the `decoder reference <reference.rst#specification-helpers>`__ documents each of them.
See, for example, ``help(qldpc.decoders.bp_osd)`` for configuration options.
Specification helpers accept the options that they list, and the helpers for ldpc, PyMatching, and Relay-BP decoders accept other backend options in a ``backend_options`` mapping.
Some decoders need optional packages; `Additional decoders <../installation.rst#installation-decoders>`__ explains how to install them.

The default decoder in qLDPC (with an argument of ``decoder=None``, where applicable) is BP+OSD for binary codes, and generalized union-find for codes over nonbinary finite fields.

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

Specifications such as ``decoders.lookup(...)``, ``decoders.mwpm()``, ``decoders.relay_bp()``, and ``decoders.tesseract()`` can predict observable flips directly.
Other specifications infer errors under the hood, and return the induced observable flips.
Some decoders (such as Frontier) support observable predictions but not error inference.
``DecoderSpec.predicts_observables_natively`` identifies native observable prediction support; ``DecoderSpec.infers_errors`` identifies specifications that can build error decoders.

A detector error model supplies its own error probabilities, so passing ``error_channel`` together with a detector error model raises a ``ValueError``.
To override these probabilities, decode the detector-flip matrix of the model instead, as in ``decoders.bp_osd(error_channel=p).build(decoders.DetectorErrorModelArrays(dem).detector_flip_matrix)``.

.. _decoder-workflows:

Workflows
---------

qLDPC uses decoders in code-capacity estimates and in Sinter circuit sampling, which supports sliding-window decoding.

Code-capacity logical error rate estimates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A code-capacity estimate samples bit/qubit/qudit errors and counts a failure when a decoder mispredicts their logical effect.
To use a built-in decoder family, you can pass a specification such as ``decoders.mwpm()``:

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

An integer ``seed`` starts a repeatable local sampling stream; a supplied NumPy ``Generator`` is advanced.
With ``seed=None``, sampling uses NumPy's global RNG; decoder randomness is configured separately.

Using decoders with Sinter
~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a built-in specification to a `qldpc.decoders.SinterDecoder` or a subclass such as the `qldpc.decoders.SlidingWindowDecoder`:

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
   assert isinstance(sliding_decoder, decoders.SinterDecoder)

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

A ``SinterDecoder`` uses native observable prediction when its specification supports it, so the ``decoder`` attribute of the compiled decoder predicts observable flips for specifications such as ``decoders.mwpm()`` and ``decoders.lookup(...)``.
See the `quantum-memory notebook <../examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ for a circuit-level sampling example.

Note that the ``SlidingWindowDecoder`` must infer and commit physical corrections in each window, so an observable-only decoder such as Frontier will not work.
Use a built-in error-decoding specification or a custom error-decoder factory that accepts each window's DEM.

.. github display off

.. toctree::
   :hidden:

   custom
   reference

.. github display on
