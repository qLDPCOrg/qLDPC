# SPDX-License-Identifier: Apache-2.0

"""Decoder protocols and detailed results, with helpers that coerce and batch error decoders."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from qldpc._deprecations.decoders import decode_returns_observables

####################################################################################################
# detailed decode results


@dataclass(frozen=True, eq=False)
class ErrorDecodeResult:
    """Detailed result of decoding a syndrome to an inferred error.

    ``error`` is the array that ``decode_errors`` returns, which ends with an erasure flag only if
    erasure signaling is enabled.  ``erasure`` reports whether the decoder signals erasure, whether
    or not erasure signaling is enabled.  ``diagnostics`` contains explicitly named decoder-specific
    results, not a cross-decoder confidence score.
    """

    error: npt.NDArray[np.int_]
    erasure: bool = False
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class ObservableDecodeResult:
    """Detailed result of decoding a syndrome to predicted observable flips.

    ``observable_flips`` is the array that ``decode_observables`` returns, which ends with an
    erasure flag only if erasure signaling is enabled.  ``erasure`` reports whether the decoder
    signals erasure, whether or not erasure signaling is enabled.  ``diagnostics`` contains
    explicitly named decoder-specific results, not a cross-decoder confidence score.
    """

    observable_flips: npt.NDArray[np.int_]
    erasure: bool = False
    diagnostics: dict[str, object] = field(default_factory=dict)


####################################################################################################
# decoder protocols


@runtime_checkable
class ErrorDecoder(Protocol):
    """Protocol for a decoder that maps a syndrome to an inferred error.

    An error decoder has a ``decode_errors`` method, and a ``decode`` method that is an alias for
    it.  A subclass of ErrorDecoder may implement either one, and inherits the other.

    Methods of qLDPC that accept an error decoder also accept an object that implements only one of
    these methods, such as a decoder from the ldpc package, whose ``decode`` method returns an
    inferred error, and wrap it to provide the other.

    If an error decoder signals erasure (``has_erasure_bit = True``), it appends an erasure flag to
    each inferred error.
    """

    def decode_errors(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode an error syndrome and return an inferred error."""
        if type(self).decode is not ErrorDecoder.decode:
            return self.decode(syndrome)
        raise NotImplementedError(f"{type(self).__name__} must implement decode_errors or decode")

    def decode(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode an error syndrome and return an inferred error (alias for decode_errors)."""
        return self.decode_errors(syndrome)


@runtime_checkable
class BatchErrorDecoder(ErrorDecoder, Protocol):
    """Protocol for an error decoder that can decode in batches.

    A batch error decoder has a ``decode_errors_batch`` method, and a ``decode_batch`` method that
    is an alias for it.  A subclass of BatchErrorDecoder may implement either one, and inherits the
    other.
    """

    def decode_errors_batch(self, syndromes: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode a batch of error syndromes, one per row, and return inferred errors."""
        if type(self).decode_batch is not BatchErrorDecoder.decode_batch:
            return self.decode_batch(syndromes)
        raise NotImplementedError(
            f"{type(self).__name__} must implement decode_errors_batch or decode_batch"
        )

    def decode_batch(self, syndromes: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode a batch of error syndromes, one per row (alias for decode_errors_batch)."""
        return self.decode_errors_batch(syndromes)


@runtime_checkable
class ObservableDecoder(Protocol):
    """Protocol for a decoder that maps a syndrome to predicted observable flips.

    An observable decoder is built for a specific set of observables, such as those of a detector
    error model, and predicts which of them an error with the given syndrome flips.  If an
    observable decoder signals erasure (``has_erasure_bit = True``), it appends an erasure flag to
    each prediction.
    """

    def decode_observables(self, syndrome: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode an error syndrome and return predicted observable flips."""


@runtime_checkable
class BatchObservableDecoder(ObservableDecoder, Protocol):
    """Protocol for an observable decoder that can decode in batches."""

    def decode_observables_batch(self, syndromes: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
        """Decode a batch of error syndromes, one per row, and return predicted observable flips."""


####################################################################################################
# detailed decoder protocols


@runtime_checkable
class DetailedErrorDecoder(ErrorDecoder, Protocol):
    """Optional protocol for an error decoder that returns per-shot diagnostics."""

    def decode_errors_detailed(self, syndrome: npt.NDArray[np.int_]) -> ErrorDecodeResult:
        """Decode one syndrome and return the error, erasure flag, and diagnostics."""


@runtime_checkable
class BatchDetailedErrorDecoder(DetailedErrorDecoder, Protocol):
    """Optional protocol for an error decoder that returns per-shot diagnostics in batches."""

    def decode_errors_detailed_batch(
        self, syndromes: npt.NDArray[np.int_]
    ) -> tuple[ErrorDecodeResult, ...]:
        """Decode a batch and return one detailed result per syndrome."""


@runtime_checkable
class DetailedObservableDecoder(ObservableDecoder, Protocol):
    """Optional protocol for an observable decoder that returns per-shot diagnostics."""

    def decode_observables_detailed(self, syndrome: npt.NDArray[np.int_]) -> ObservableDecodeResult:
        """Decode one syndrome and return observable flips, erasure, and diagnostics."""


@runtime_checkable
class BatchDetailedObservableDecoder(DetailedObservableDecoder, Protocol):
    """Optional protocol for an observable decoder that returns per-shot diagnostics in batches."""

    def decode_observables_detailed_batch(
        self, syndromes: npt.NDArray[np.int_]
    ) -> tuple[ObservableDecodeResult, ...]:
        """Decode a batch and return one detailed result per syndrome."""


@runtime_checkable
class SupportsDecode(Protocol):
    """Protocol for an object whose decode method returns an inferred error.

    Such an object, for example a decoder from the ldpc package, is accepted wherever an error
    decoder is, and is wrapped to provide the decode_errors method of an ErrorDecoder.
    """

    def decode(self, syndrome: Any, /) -> Any:
        """Decode an error syndrome and return an inferred error."""


####################################################################################################
# coercion into error decoders


def _as_error_decoder(decoder: object, source: str = "A decoder") -> ErrorDecoder:
    """Coerce an object into an error decoder, or raise an error if it is not one.

    An ErrorDecoder is returned as is.  Another object with a decode_errors or decode method is
    wrapped in a _WrappedErrorDecoder.  An object that predicts observable flips is rejected.

    Args:
        decoder: The object to coerce.
        source: A description of the object, which begins any error message.
    """
    predicts_observables = TypeError(
        f"{source} predicts observable flips rather than errors.  " + _OBSERVABLE_DECODER_ADVICE
    )
    if decode_returns_observables(decoder):  # DEPRECATED: see qldpc._deprecations
        raise predicts_observables
    if isinstance(decoder, ErrorDecoder):
        return decoder
    if isinstance(decoder, SupportsDecode) or callable(getattr(decoder, "decode_errors", None)):
        return _WrappedErrorDecoder(decoder)
    if callable(getattr(decoder, "compile_decoder_for_dem", None)):
        raise TypeError(f"{source} cannot decode until it is compiled for a detector error model")
    if isinstance(decoder, ObservableDecoder):
        raise predicts_observables
    raise TypeError(f"{source} must be an ErrorDecoder, or have a decode method")


class _WrappedErrorDecoder(ErrorDecoder):
    """Error decoder that wraps an object with only one of the decode and decode_errors methods.

    The wrapped object is the .decoder attribute.  Its decode or decode_errors method provides both
    decoding methods, its decode_batch or decode_errors_batch method (if any) provides both batch
    decoding methods, and its other attributes are readable from the wrapper.
    """

    def __init__(self, decoder: object) -> None:
        self.decoder = decoder

    def __getattr__(self, name: str) -> object:
        """Read an attribute of the wrapped object, reading both batch methods as its batch method.

        Special (dunder) attributes are not read from the wrapped object, which keeps copying and
        unpickling from recursing before the wrapped object is set.
        """
        if name == "decoder" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        if name in ("decode_batch", "decode_errors_batch"):
            name = "decode_batch" if hasattr(self.decoder, "decode") else "decode_errors_batch"
        return getattr(self.decoder, name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.decoder!r})"

    def decode_errors(self, syndrome: npt.NDArray[np.int_], *args: object, **kwargs: object) -> Any:
        """Decode an error syndrome and return an inferred error."""
        name = "decode" if hasattr(self.decoder, "decode") else "decode_errors"
        return getattr(self.decoder, name)(syndrome, *args, **kwargs)

    decode = decode_errors


_OBSERVABLE_DECODER_ADVICE = (
    "Pass an error-decoder specification such as decoders.bp_osd(...), or pass the observable"
    " decoder where one is accepted, such as to decoders.SinterDecoder"
)


####################################################################################################
# batch decoding


def _batch_decode_errors(
    decoder: ErrorDecoder, syndromes: npt.NDArray[np.int_]
) -> npt.NDArray[np.int_]:
    """Decode a batch of syndromes, one per row, and return inferred errors, one per row.

    The inferred errors form a two-dimensional array even if the batch is empty.
    """
    syndromes = np.asarray(syndromes)
    if (decode_errors_batch := _get_batch_decoding_method(decoder)) is not None:
        return np.asarray(decode_errors_batch(syndromes))
    if len(syndromes) == 0:
        # decode a trivial syndrome to identify the length of an inferred error
        test_error = decoder.decode_errors(np.zeros(syndromes.shape[1], dtype=syndromes.dtype))
        return np.zeros((0, len(test_error)), dtype=np.asarray(test_error).dtype)
    return np.array([decoder.decode_errors(syndrome) for syndrome in syndromes])


def _supports_batch_decoding(decoder: ErrorDecoder) -> bool:
    """Whether an error decoder has a decode_errors_batch method, or its alias decode_batch."""
    return _get_batch_decoding_method(decoder) is not None


def _get_batch_decoding_method(
    decoder: ErrorDecoder,
) -> Callable[[npt.NDArray[np.int_]], object] | None:
    """The decode_errors_batch method of an error decoder, its alias decode_batch, or None."""
    return getattr(decoder, "decode_errors_batch", None) or getattr(decoder, "decode_batch", None)
