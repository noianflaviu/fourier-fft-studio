"""Custom exceptions for the Fourier & FFT mathematics framework."""


class FourierFrameworkError(Exception):
    """Base exception for all Fourier mathematics framework errors."""


class InvalidNumberError(FourierFrameworkError, TypeError):
    """Raised when a non-numeric, boolean, NaN, or infinite value is supplied."""


class MathDivisionByZeroError(FourierFrameworkError, ZeroDivisionError):
    """Raised when attempting to divide by zero in the mathematics framework."""


class InvalidSignalError(FourierFrameworkError, ValueError):
    """Raised when a signal, window length, or transform length is invalid."""
