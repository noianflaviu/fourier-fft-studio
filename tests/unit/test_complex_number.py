"""Unit tests for the custom ComplexNumber class."""

import math
import pytest

from src.maths_framework.complex_number import ComplexNumber
from src.maths_framework.exceptions import InvalidNumberError, MathDivisionByZeroError


def test_init_polar_phasor_and_validation():
    z = ComplexNumber(3, 4)
    assert (z.real, z.imag) == (3.0, 4.0)
    assert math.isclose(z.magnitude(), 5.0)
    assert math.isclose(z.magnitude_squared(), 25.0)
    assert math.isclose(ComplexNumber(0, 1).phase(), math.pi / 2.0)
    assert ComplexNumber.from_polar(2.0, math.pi / 2.0) == ComplexNumber(0.0, 2.0)
    assert ComplexNumber.unit_phasor(math.pi) == ComplexNumber(-1.0, 0.0)
    assert repr(z) == "ComplexNumber(real=3.0, imag=4.0)"
    assert (z == "3+4i") is False

    for bad in (True, "3", float("nan"), float("inf")):
        with pytest.raises(InvalidNumberError):
            ComplexNumber(bad, 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidNumberError):
        ComplexNumber.from_polar(-1.0, 0.0)
    with pytest.raises(InvalidNumberError):
        z.is_close(z, tol=0.0)


def test_arithmetic_conjugate_and_division_by_zero():
    a = ComplexNumber(2, 3)
    b = ComplexNumber(1, -1)
    assert (a + b) == ComplexNumber(3, 2)
    assert (a + 5) == ComplexNumber(7, 3)
    assert (a - b) == ComplexNumber(1, 4)
    assert (a * b) == ComplexNumber(5, 1)
    assert (a / b) == ComplexNumber(-0.5, 2.5)
    assert (-a) == ComplexNumber(-2, -3)
    assert a.conjugate() == ComplexNumber(2, -3)

    with pytest.raises(MathDivisionByZeroError):
        _ = a / ComplexNumber(0, 0)
    with pytest.raises(InvalidNumberError):
        _ = a + "bad"  # type: ignore[operator]
