Decoder reference
=================

The example on this page reuses ``dem`` and ``events`` from the observable-decoding example in the `decoder guide <index.rst>`__.
The `qldpc.decoders` API reference documents concrete backend classes and low-level adapters.

.. _specification-helpers:
.. _backend-notes:

Specification helpers
---------------------

qLDPC provides the following methods to construct decoder specifications:

.. autofunction:: qldpc.decoders.bp_osd
.. autofunction:: qldpc.decoders.bp_lsd
.. autofunction:: qldpc.decoders.bf
.. autofunction:: qldpc.decoders.mwpm
.. autofunction:: qldpc.decoders.frontier
.. autofunction:: qldpc.decoders.relay_bp
.. autofunction:: qldpc.decoders.min_sum_bp
.. autofunction:: qldpc.decoders.tesseract
.. autofunction:: qldpc.decoders.tesseract_preset
.. autofunction:: qldpc.decoders.lookup
.. autofunction:: qldpc.decoders.ilp
.. autofunction:: qldpc.decoders.guf

Detailed decoding results
-------------------------

Decoders that expose per-shot diagnostics have ``decode_errors_detailed`` or ``decode_observables_detailed`` methods.
These methods return a `qldpc.decoders.ErrorDecodeResult` or `qldpc.decoders.ObservableDecodeResult` for one syndrome, while ``decode_errors`` and ``decode_observables`` return hard prediction arrays without building diagnostics:

.. code-block:: python

   decoder = decoders.mwpm().build_observable_decoder(dem)
   assert isinstance(decoder, decoders.DetailedObservableDecoder)
   result = decoder.decode_observables_detailed(events)
   print(result.observable_flips, result.erasure, result.diagnostics)

Decoders that implement `qldpc.decoders.BatchDetailedErrorDecoder` or `qldpc.decoders.BatchDetailedObservableDecoder` also have ``decode_errors_detailed_batch`` or ``decode_observables_detailed_batch`` methods, which return a tuple of detailed results in syndrome order.
The detailed method of each decoder documents its diagnostics.
