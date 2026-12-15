"""Unit tests for custom spectral windowing functions."""

import math
import pytest

from src.maths_framework.exceptions import InvalidSignalError
from src.maths_framework.window_functions import (
    apply_window,
    blackman_window,
    hamming_window,
    hann_window,
    rectangular_window,
)


def test_all_windows_lengths_and_endpoints():
    assert rectangular_window(4) == [1.0, 1.0, 1.0, 1.0]
    assert hann_window(1) == [1.0]
    assert hamming_window(1) == [1.0]
    assert blackman_window(1) == [1.0]

    h = hann_window(5)
    assert math.isclose(h[0], 0.0, abs_tol=1e-9)
    assert math.isclose(h[2], 1.0, abs_tol=1e-9)
    assert math.isclose(h[-1], 0.0, abs_tol=1e-9)

    hm = hamming_window(5)
    assert math.isclose(hm[0], 0.08, abs_tol=1e-9)
    assert math.isclose(hm[2], 1.0, abs_tol=1e-9)

    bm = blackman_window(5)
    assert math.isclose(bm[0], 0.0, abs_tol=1e-9)
    assert math.isclose(bm[2], 1.0, abs_tol=1e-9)

    for bad_n in (True, 0, -4, "8"):
        with pytest.raises(InvalidSignalError):
            hann_window(bad_n)  # type: ignore[arg-type]


def test_apply_window_and_validation():
    signal = [1.0, 2.0, 3.0, 2.0, 1.0]
    assert apply_window(signal, "rectangular") == signal
    assert len(apply_window(signal, "HANN")) == 5
    assert len(apply_window(signal, "hamming")) == 5
    assert len(apply_window(signal, "blackman")) == 5

    with pytest.raises(InvalidSignalError):
        apply_window([], "hann")
    with pytest.raises(InvalidSignalError):
        apply_window("1234", "hann")  # type: ignore[arg-type]
    with pytest.raises(InvalidSignalError):
        apply_window(signal, 123)  # type: ignore[arg-type]
    with pytest.raises(InvalidSignalError):
        apply_window(signal, "kaiser")
