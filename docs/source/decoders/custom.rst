Using your own decoder
======================

This page shows how to write a decoder that code-capacity estimates and Sinter decoders accept in place of a decoder specification.

Pass a decoder class, or another factory, as ``decoder=``.
Each workflow calls the factory with one input, and calls one method of the decoder that it returns:

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Workflow
     - Factory input
     - Decoder method
   * - Code capacity
     - Parity-check matrix
     - ``decode_errors``
   * - Binary code capacity, with ``decoders.from_dem(factory)``
     - Detector error model (DEM)
     - ``decode_observables``
   * - ``SinterDecoder``
     - DEM
     - ``decode_errors`` or ``decode_observables``
   * - ``SlidingWindowDecoder``
     - Each window's DEM
     - ``decode_errors``

An error decoder's ``decode_errors(syndrome)`` returns an error with one entry per column of its parity-check matrix, over the code's field.
An error decoder built from a DEM returns one binary entry per error mechanism of that DEM.
Subclassing `qldpc.decoders.ErrorDecoder` is optional:

.. code-block:: python

   import galois
   import numpy as np
   import numpy.typing as npt

   from qldpc import codes, decoders

   class IdentityDecoder(decoders.ErrorDecoder):
       """Decode an identity parity-check matrix, for which the syndrome is the error."""

       def __init__(self, matrix: galois.FieldArray) -> None:
           pass

       def decode_errors(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
           return np.asarray(syndrome, dtype=int)

   code = codes.ClassicalCode(galois.GF2.Identity(2))
   estimator = code.get_logical_error_rate_func(3, decoder=IdentityDecoder)

To pass options to the decoder, pass a factory such as ``functools.partial(MyDecoder, option=value)``.

An observable decoder's ``decode_observables(syndrome)`` returns one value per observable:

.. code-block:: python

   import numpy as np
   import numpy.typing as npt
   import stim

   from qldpc import decoders

   class NoFlipDecoder:
       def __init__(self, dem: stim.DetectorErrorModel) -> None:
           self.num_observables = dem.num_observables

       def decode_observables(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
           return np.zeros(self.num_observables, dtype=int)

   sinter_decoder = decoders.SinterDecoder(decoder=NoFlipDecoder)

Optional capabilities:

* **Batch decoding:** implement ``decode_errors_batch(syndromes)`` or ``decode_observables_batch(syndromes)``, taking one syndrome per row and returning one prediction per row.
* **Erasure signaling:** set ``has_erasure_bit = True``, and append one binary flag to each prediction.
* **Nonbinary codes:** return errors over the field of the parity-check matrix, and raise an error for fields that the decoder does not support.
* **Sinter with several workers:** define the decoder in an importable module.
