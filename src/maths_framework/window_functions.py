"""Spectral windowing functions built from scratch to reduce spectral leakage."""

import math
from typing import Callable, Dict, List, Sequence

from src.maths_framework.complex_number import RealLike, _validate_real
from src.maths_framework.exceptions import InvalidSignalError


def _validate_length(n: object) -> int:
    """Validate that window length n is a positive integer."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise InvalidSignalError("Window length n must be a positive integer.")
    return n


def rectangular_window(n: int) -> List[float]:
    """Generate a rectangular (uniform) window of length n."""
    length = _validate_length(n)
    return [1.0] * length


def hann_window(n: int) -> List[float]:
    """Generate a Hann window of length n."""
    length = _validate_length(n)
    if length == 1:
        return [1.0]
    return [0.5 * (1.0 - math.cos((2.0 * math.pi * k) / (length - 1))) for k in range(length)]


def hamming_window(n: int) -> List[float]:
    """Generate a Hamming window of length n."""
    length = _validate_length(n)
    if length == 1:
        return [1.0]
    return [0.54 - 0.46 * math.cos((2.0 * math.pi * k) / (length - 1)) for k in range(length)]


def blackman_window(n: int) -> List[float]:
    """Generate a Blackman window of length n."""
    length = _validate_length(n)
    if length == 1:
        return [1.0]
    return [
        0.42
        - 0.5 * math.cos((2.0 * math.pi * k) / (length - 1))
        + 0.08 * math.cos((4.0 * math.pi * k) / (length - 1))
        for k in range(length)
    ]


_WINDOW_GENERATORS: Dict[str, Callable[[int], List[float]]] = {
    "rectangular": rectangular_window,
    "hann": hann_window,
    "hamming": hamming_window,
    "blackman": blackman_window,
}


def apply_window(samples: Sequence[RealLike], window_name: str = "hann") -> List[float]:
    """Multiply a real discrete signal by the named spectral window."""
    if not isinstance(samples, (list, tuple)) or len(samples) == 0:
        raise InvalidSignalError("samples must be a non-empty list or tuple.")
    if not isinstance(window_name, str):
        raise InvalidSignalError("window_name must be a string.")
    key = window_name.strip().lower()
    if key not in _WINDOW_GENERATORS:
        raise InvalidSignalError(
            f"Unsupported window '{window_name}'. Choose from {sorted(_WINDOW_GENERATORS)}."
        )
    clean = [_validate_real(val, f"samples[{i}]") for i, val in enumerate(samples)]
    weights = _WINDOW_GENERATORS[key](len(clean))
    return [val * w for val, w in zip(clean, weights)]
