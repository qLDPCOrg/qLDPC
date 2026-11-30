Decoder reference
=================

This page documents the functions that configure qLDPC's decoders.
Each one returns a `qldpc.decoders.DecoderSpec`, and its docstring lists its options, as ``help(qldpc.decoders.bp_osd)`` shows.

* `qldpc.decoders.bp_osd`: belief propagation with ordered-statistics decoding
* `qldpc.decoders.bp_lsd`: belief propagation with localized-statistics decoding
* `qldpc.decoders.bf`: belief-find decoding
* `qldpc.decoders.mwpm`: minimum-weight perfect matching
* `qldpc.decoders.frontier`: approximate maximum-likelihood observable decoding
* `qldpc.decoders.relay_bp`: Relay-BP decoding
* `qldpc.decoders.min_sum_bp`: min-sum belief propagation with Relay-BP
* `qldpc.decoders.tesseract`: Tesseract decoding of a binary code
* `qldpc.decoders.tesseract_preset`: one of Tesseract's named Sinter presets
* `qldpc.decoders.lookup`: a bounded-weight lookup table
* `qldpc.decoders.ilp`: integer-linear-program decoding
* `qldpc.decoders.guf`: generalized union-find decoding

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
