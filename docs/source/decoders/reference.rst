Decoder reference
=================

This page lists the decoder specifications that qLDPC provides, and explains detailed decoding results.

.. _specification-helpers:

Specification helpers
---------------------

The specification helpers are the functions of `qldpc.decoders` (`source <../../../src/qldpc/decoders/__init__.py>`__) that return a `qldpc.decoders.DecoderSpec`, such as `qldpc.decoders.bp_osd`; the site renders their documentation here.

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

Decoders with per-shot diagnostics have a ``decode_errors_detailed`` or ``decode_observables_detailed`` method, which returns a `qldpc.decoders.ErrorDecodeResult` or `qldpc.decoders.ObservableDecodeResult`.
Each such method documents its diagnostics.
For ``dem`` and ``events`` from the observable-decoding example of the `decoder guide <index.rst>`__:

.. code-block:: python

   decoder = decoders.mwpm().build_observable_decoder(dem)
   result = decoder.decode_observables_detailed(events)
   print(result.observable_flips, result.erasure, result.diagnostics)
