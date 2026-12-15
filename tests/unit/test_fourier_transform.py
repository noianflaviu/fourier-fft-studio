"""Unit tests for custom DFT, IDFT, Radix-2 FFT, IFFT, and spectrum helpers."""

import math
import pytest

from src.maths_framework.complex_number import ComplexNumber
from src.maths_framework.exceptions import InvalidSignalError
from src.maths_framework.fourier_transform import (
    dft,
    fft,
    idft,
    ifft,
    is_power_of_two,
    magnitude_spectrum,
    next_power_of_two,
    phase_spectrum,
    power_spectrum,
    zero_pad_to_power_of_two,
)


def test_power_of_two_helpers_and_padding():
    assert is_power_of_two(1) is True
    assert is_power_of_two(16) is True
    assert is_power_of_two(6) is False
    assert next_power_of_two(1) == 1
    assert next_power_of_two(5) == 8
    assert next_power_of_two(8) == 8

    padded = zero_pad_to_power_of_two([1.0, 2.0, 3.0, 4.0, 5.0])
    assert len(padded) == 8
    assert padded[5:] == [ComplexNumber(0.0, 0.0)] * 3

    for bad in (True, 0, -2, "8"):
        with pytest.raises(InvalidSignalError):
            is_power_of_two(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidSignalError):
            next_power_of_two(bad)  # type: ignore[arg-type]


def test_dft_idft_arbitrary_length_and_fft_equivalence():
    # Non-power-of-2 round-trip via exact DFT/IDFT
    odd_sig = [1.0, -2.0, 3.5, 0.0, 4.0]
    spec_odd = dft(odd_sig)
    rec_odd = idft(spec_odd)
    for orig, rec in zip(odd_sig, rec_odd):
        assert rec.is_close(orig, tol=1e-7)

    # Power-of-2 pure cosine at bin k=2 (N=16) -> FFT must match DFT exactly
    n = 16
    cosine = [math.cos((2.0 * math.pi * 2 * m) / n) for m in range(n)]
    spec_dft = dft(cosine)
    spec_fft = fft(cosine)
    for c_dft, c_fft in zip(spec_dft, spec_fft):
        assert c_fft.is_close(c_dft, tol=1e-7)

    mags = magnitude_spectrum(spec_fft)
    powers = power_spectrum(spec_fft)
    phases = phase_spectrum(spec_fft)
    assert math.isclose(mags[2], 8.0, abs_tol=1e-6)
    assert math.isclose(mags[14], 8.0, abs_tol=1e-6)
    assert math.isclose(powers[2], 64.0, abs_tol=1e-5)
    assert len(phases) == n

    rec_fft = ifft(spec_fft)
    for orig, rec in zip(cosine, rec_fft):
        assert rec.is_close(orig, tol=1e-7)


def test_fft_base_case_and_error_handling():
    single = [ComplexNumber(3.0, -1.0)]
    assert fft(single) == single
    assert ifft(single) == single

    with pytest.raises(InvalidSignalError):
        dft([])
    with pytest.raises(InvalidSignalError):
        dft("bad")  # type: ignore[arg-type]
    with pytest.raises(InvalidSignalError):
        fft([1.0, 2.0, 3.0])
    with pytest.raises(InvalidSignalError):
        ifft([1.0, 2.0, 3.0])
