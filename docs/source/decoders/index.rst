Decoders
========

This guide explains how to choose a decoder in qLDPC and how to use it.

A decoder specification, a `qldpc.decoders.DecoderSpec`, chooses a decoding algorithm and its options, as in ``spec = qldpc.decoders.bp_osd(max_iter=30)``.
Pass it as ``decoder=`` to a method such as `qldpc.codes.CSSCode.get_logical_error_rate_func`, which builds the decoders that it needs.
You can also pass your own decoder class or factory as ``decoder=``.
The `decoders example notebook <../examples/decoders.ipynb>`__ walks through these workflows.

* `Decoding workflows <workflows.rst>`__ covers code-capacity estimates and Sinter, including sliding-window decoding.
* `Using your own decoder <custom.rst>`__ covers what a decoder of your own must implement.
* `Decoder reference <reference.rst>`__ documents each specification helper and backend.

Built-in decoders
-----------------

The `installation guide <../installation.rst>`__ says how to install the optional decoders.
With ``decoder=None``, qLDPC uses BP+OSD for binary codes and generalized union-find for codes over other fields.
Over fields other than GF(2), only the generalized union-find, lookup, and ILP decoders work, and ILP needs a prime field.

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

A specification that cannot predict observable flips directly infers errors, and returns the observable flips that they cause.
`qldpc.decoders.DecoderSpec.predicts_observables_natively` and `qldpc.decoders.DecoderSpec.infers_errors` say what a specification can do.

.. github display off

.. toctree::
   :hidden:

   workflows
   custom
   reference

.. github display on
