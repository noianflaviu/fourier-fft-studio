"""Exact DFT/IDFT and Cooley-Tukey Radix-2 FFT/IFFT implemented from scratch."""

import math
from typing import List, Sequence, Union

from src.maths_framework.complex_number import ComplexNumber, RealLike, _validate_real
from src.maths_framework.exceptions import InvalidSignalError

SignalSample = Union[RealLike, ComplexNumber]


def _coerce_signal(samples: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Validate a non-empty sequence of real or complex samples into ComplexNumbers."""
    if not isinstance(samples, (list, tuple)) or len(samples) == 0:
        raise InvalidSignalError("samples must be a non-empty list or tuple.")
    result: List[ComplexNumber] = []
    for i, item in enumerate(samples):
        if isinstance(item, ComplexNumber):
            result.append(item)
        else:
            result.append(ComplexNumber(_validate_real(item, f"samples[{i}]"), 0.0))
    return result


def is_power_of_two(n: int) -> bool:
    """Return True if positive integer n is an exact power of 2."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise InvalidSignalError("n must be a positive integer.")
    return (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    """Return the smallest power of 2 greater than or equal to positive integer n."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise InvalidSignalError("n must be a positive integer.")
    power = 1
    while power < n:
        power *= 2
    return power


def zero_pad_to_power_of_two(samples: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Pad a validated signal with complex zeros up to the next power-of-2 length."""
    sig = _coerce_signal(samples)
    target = next_power_of_two(len(sig))
    return sig + [ComplexNumber(0.0, 0.0)] * (target - len(sig))


def dft(samples: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Compute the exact O(N^2) Discrete Fourier Transform for any length N >= 1."""
    sig = _coerce_signal(samples)
    n = len(sig)
    output: List[ComplexNumber] = []
    for k in range(n):
        acc = ComplexNumber(0.0, 0.0)
        for m in range(n):
            angle = (-2.0 * math.pi * k * m) / n
            acc = acc + sig[m] * ComplexNumber.unit_phasor(angle)
        output.append(acc)
    return output


def idft(spectrum: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Compute the exact O(N^2) Inverse Discrete Fourier Transform for any length N >= 1."""
    spec = _coerce_signal(spectrum)
    n = len(spec)
    output: List[ComplexNumber] = []
    for m in range(n):
        acc = ComplexNumber(0.0, 0.0)
        for k in range(n):
            angle = (2.0 * math.pi * k * m) / n
            acc = acc + spec[k] * ComplexNumber.unit_phasor(angle)
        output.append(acc / n)
    return output


def _fft_recursive(x: List[ComplexNumber], inverse: bool) -> List[ComplexNumber]:
    """Internal Cooley-Tukey Radix-2 divide-and-conquer FFT/IFFT kernel."""
    n = len(x)
    if n == 1:
        return [x[0]]
    even = _fft_recursive(x[0::2], inverse)
    odd = _fft_recursive(x[1::2], inverse)
    sign = 1.0 if inverse else -1.0
    half = n // 2
    out = [ComplexNumber(0.0, 0.0)] * n
    for k in range(half):
        twiddle = ComplexNumber.unit_phasor((sign * 2.0 * math.pi * k) / n) * odd[k]
        out[k] = even[k] + twiddle
        out[k + half] = even[k] - twiddle
    return out


def fft(samples: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Compute the O(N log N) Cooley-Tukey Radix-2 Fast Fourier Transform."""
    sig = _coerce_signal(samples)
    if not is_power_of_two(len(sig)):
        raise InvalidSignalError("Radix-2 FFT requires signal length to be a power of 2.")
    return _fft_recursive(sig, inverse=False)


def ifft(spectrum: Sequence[SignalSample]) -> List[ComplexNumber]:
    """Compute the O(N log N) Cooley-Tukey Radix-2 Inverse Fast Fourier Transform."""
    spec = _coerce_signal(spectrum)
    n = len(spec)
    if not is_power_of_two(n):
        raise InvalidSignalError("Radix-2 IFFT requires spectrum length to be a power of 2.")
    raw = _fft_recursive(spec, inverse=True)
    return [val / n for val in raw]


def magnitude_spectrum(spectrum: Sequence[SignalSample]) -> List[float]:
    """Compute the amplitude magnitude |X[k]| for each frequency bin."""
    return [c.magnitude() for c in _coerce_signal(spectrum)]


def phase_spectrum(spectrum: Sequence[SignalSample]) -> List[float]:
    """Compute the phase angle arg(X[k]) in radians for each frequency bin."""
    return [c.phase() for c in _coerce_signal(spectrum)]


def power_spectrum(spectrum: Sequence[SignalSample]) -> List[float]:
    """Compute the power |X[k]|^2 for each frequency bin."""
    return [c.magnitude_squared() for c in _coerce_signal(spectrum)]
