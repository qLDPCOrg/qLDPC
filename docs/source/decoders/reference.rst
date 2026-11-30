Decoder reference
=================

The examples on this page reuse ``dem`` and ``events`` from the observable-decoding example in the `decoder guide <index.rst>`__.
The `qldpc.decoders` API reference documents concrete backend classes and low-level adapters.
Import backend classes from ``qldpc.decoders.custom`` or ``qldpc.decoders.external``, as in ``from qldpc.decoders.custom import ErrorLookupDecoder``.
Import compiled Sinter decoders from ``qldpc.decoders.sinter``.

.. _specification-helpers:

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

.. _backend-notes:

Backend notes
-------------

Frontier
~~~~~~~~

`Frontier <https://github.com/aleverrier/frontier>`_ predicts observable flips, but cannot infer errors.
Its specification builds an observable decoder with ``.build_observable_decoder(dem)``, and is accepted wherever observable flips are wanted, including Sinter and code-capacity estimators.
Its ``.build(...)`` method, and methods that require an error decoder, raise a ``TypeError``.
Frontier is not published on PyPI; `Additional decoders <../installation.rst#installation-decoders>`__ explains how to install it.

Detailed decoding results
-------------------------

Decoders that expose per-shot diagnostics have ``decode_errors_detailed`` or ``decode_observables_detailed`` methods.
These methods return a `qldpc.decoders.ErrorDecodeResult` or `qldpc.decoders.ObservableDecodeResult` for one syndrome, while ``decode_errors`` and ``decode_observables`` return hard prediction arrays without building diagnostics:

.. code-block:: python

   decoder = decoders.frontier(K=512).build_observable_decoder(dem)
   assert isinstance(decoder, decoders.DetailedObservableDecoder)
   result = decoder.decode_observables_detailed(events)
   print(result.observable_flips, result.erasure, result.diagnostics)

Decoders that implement `qldpc.decoders.BatchDetailedErrorDecoder` or `qldpc.decoders.BatchDetailedObservableDecoder` also have ``decode_errors_detailed_batch`` or ``decode_observables_detailed_batch`` methods, which return a tuple of detailed results in syndrome order.
The detailed method of each decoder documents its diagnostics.
These are deliberately not normalized into a common ``confidence`` field because posterior ratios, logical-class gaps, convergence flags, and optimization costs have different meanings and calibration.
An observable decoder built from an error decoder, for example by ``decoders.bp_osd().build_observable_decoder(dem)``, forwards the diagnostics of a detailed error decoder.
A custom decoder can implement the optional `qldpc.decoders.DetailedErrorDecoder` or `qldpc.decoders.DetailedObservableDecoder` protocol.
Sinter's compiled decoder interface returns observable arrays.

Lookup-table outputs
--------------------

Use a lookup specification to build an error decoder that returns a representative physical error, or an observable decoder that returns the most likely observable flip for each syndrome.
With observable information, an error decoder may group candidate errors by logical equivalence class before selecting a representative error.
For observable predictions from a detector error model:

.. code-block:: python

   observable_lookup = decoders.lookup(max_weight=2).build_observable_decoder(dem)
   predicted_flips = observable_lookup.decode_observables(events)

The observable builder of a lookup specification requires a detector error model.
For a parity-check matrix with an observable flip matrix, use ``qldpc.decoders.custom.ObservableLookupDecoder``, or ``qldpc.decoders.custom.WeightedObservableLookupDecoder`` to choose a penalty function at decode time.
To weight candidate errors otherwise, pass ``decoders.lookup(..., error_channel=log_probability)`` a callable that returns a normalized log probability.

Erasure-aware decoders append their erasure flag after the inferred error or observable vector.
Compiled Sinter decoders translate that flag into a discarded shot.
