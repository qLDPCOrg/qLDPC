Decoder reference
=================

The example on this page reuses ``dem`` and ``events`` from the observable-decoding example in the `decoder guide <index.rst>`__.
The `qldpc.decoders` API reference documents concrete backend classes and low-level adapters.

.. _specification-helpers:

Specification helpers
---------------------

The specification helpers are the public functions of `qldpc.decoders`, such as `qldpc.decoders.bp_osd`; the site renders their documentation here.

.. github display off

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

.. github display on

Detailed decoding results
-------------------------

Decoders that expose per-shot diagnostics have ``decode_errors_detailed`` or ``decode_observables_detailed`` methods, which return a `qldpc.decoders.ErrorDecodeResult` or `qldpc.decoders.ObservableDecodeResult`:

.. code-block:: python

   decoder = decoders.mwpm().build_observable_decoder(dem)
   assert isinstance(decoder, decoders.DetailedObservableDecoder)
   result = decoder.decode_observables_detailed(events)
   print(result.observable_flips, result.erasure, result.diagnostics)

The detailed method of each decoder documents its diagnostics.
