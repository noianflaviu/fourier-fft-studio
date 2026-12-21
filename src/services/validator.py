"""Strict validation and safe parsing for Fourier signal and filter parameters."""

import math
from typing import Tuple

from src.services.models import (
    FilterConfig,
    SignalConfig,
    SignalValidationError,
    ToneComponent,
)

VALID_WAVEFORMS: Tuple[str, ...] = ("sine", "cosine", "square", "sawtooth")
VALID_WINDOWS: Tuple[str, ...] = ("rectangular", "hann", "hamming", "blackman")
VALID_FILTERS: Tuple[str, ...] = ("none", "lowpass", "highpass", "bandpass", "bandstop")
VALID_SIZES: Tuple[int, ...] = (64, 128, 256, 512, 1024)


class SignalValidator:
    """Validates raw GUI inputs, waveform components, spectral windows, and filters."""

    @staticmethod
    def parse_float(raw_value: object, name: str) -> float:
        """Safely parse a string or real number into a finite float."""
        if isinstance(raw_value, bool):
            raise SignalValidationError(f"{name} must be a real number, not a boolean.")
        if isinstance(raw_value, (int, float)):
            val = float(raw_value)
        elif isinstance(raw_value, str):
            text = raw_value.strip()
            if not text:
                raise SignalValidationError(f"{name} cannot be empty.")
            try:
                val = float(text)
            except ValueError as exc:
                raise SignalValidationError(f"{name} must be a valid number.") from exc
        else:
            raise SignalValidationError(f"{name} must be a valid number.")
        if not math.isfinite(val):
            raise SignalValidationError(f"{name} must be finite.")
        return val

    @staticmethod
    def parse_int(raw_value: object, name: str) -> int:
        """Safely parse a string or integer into a validated int."""
        if isinstance(raw_value, bool):
            raise SignalValidationError(f"{name} must be an integer, not a boolean.")
        if isinstance(raw_value, int):
            return raw_value
        if isinstance(raw_value, str):
            text = raw_value.strip()
            if not text:
                raise SignalValidationError(f"{name} cannot be empty.")
            try:
                return int(text)
            except ValueError as exc:
                raise SignalValidationError(f"{name} must be a valid integer.") from exc
        raise SignalValidationError(f"{name} must be a valid integer.")

    @classmethod
    def validate_component(cls, comp: object, nyquist_hz: float) -> ToneComponent:
        """Validate one periodic waveform component against Nyquist and amplitude bounds."""
        if not isinstance(comp, ToneComponent):
            raise SignalValidationError("Each component must be a ToneComponent instance.")
        if not isinstance(comp.waveform, str):
            raise SignalValidationError("Waveform must be a string.")
        wf = comp.waveform.strip().lower()
        if wf not in VALID_WAVEFORMS:
            raise SignalValidationError(f"Unsupported waveform '{comp.waveform}'.")
        freq = cls.parse_float(comp.frequency_hz, "frequency_hz")
        if not (0.5 <= freq < nyquist_hz):
            raise SignalValidationError(
                f"Frequency must be in [0.5, {nyquist_hz:.1f}) Hz (strictly below Nyquist)."
            )
        amp = cls.parse_float(comp.amplitude, "amplitude")
        if not (0.0 <= amp <= 10.0):
            raise SignalValidationError("Amplitude must be between 0.0 and 10.0.")
        phase = cls.parse_float(comp.phase_deg, "phase_deg")
        if not (-360.0 <= phase <= 360.0):
            raise SignalValidationError("Phase must be between -360 and 360 degrees.")
        return ToneComponent(waveform=wf, frequency_hz=freq, amplitude=amp, phase_deg=phase)

    @classmethod
    def validate_filter(cls, fcfg: object, nyquist_hz: float) -> FilterConfig:
        """Validate frequency-domain filter type and cutoff bounds."""
        if not isinstance(fcfg, FilterConfig):
            raise SignalValidationError("filter_config must be a FilterConfig instance.")
        if not isinstance(fcfg.filter_type, str):
            raise SignalValidationError("filter_type must be a string.")
        ftype = fcfg.filter_type.strip().lower()
        if ftype not in VALID_FILTERS:
            raise SignalValidationError(f"Unsupported filter type '{fcfg.filter_type}'.")
        low = cls.parse_float(fcfg.low_cutoff_hz, "low_cutoff_hz")
        high = cls.parse_float(fcfg.high_cutoff_hz, "high_cutoff_hz")
        if ftype == "none":
            return FilterConfig("none", 0.0, 0.0)
        if ftype == "lowpass":
            if not (0.5 <= high < nyquist_hz):
                raise SignalValidationError(
                    f"Low-pass cutoff must be in [0.5, {nyquist_hz:.1f}) Hz."
                )
            return FilterConfig("lowpass", 0.0, high)
        if ftype == "highpass":
            if not (0.5 <= low < nyquist_hz):
                raise SignalValidationError(
                    f"High-pass cutoff must be in [0.5, {nyquist_hz:.1f}) Hz."
                )
            return FilterConfig("highpass", low, nyquist_hz)
        if not (0.5 <= low < high < nyquist_hz):
            raise SignalValidationError(
                f"{ftype.title()} cutoffs must satisfy 0.5 <= low < high < {nyquist_hz:.1f} Hz."
            )
        return FilterConfig(ftype, low, high)

    @classmethod
    def validate_config(cls, config: object) -> SignalConfig:
        """Validate a complete SignalConfig and return its normalized copy."""
        if not isinstance(config, SignalConfig):
            raise SignalValidationError("config must be a SignalConfig instance.")
        sr = cls.parse_float(config.sample_rate_hz, "sample_rate_hz")
        if not (32.0 <= sr <= 4096.0):
            raise SignalValidationError("Sample rate must be between 32 and 4096 Hz.")
        n = cls.parse_int(config.num_samples, "num_samples")
        if n not in VALID_SIZES:
            raise SignalValidationError(f"num_samples must be one of {VALID_SIZES}.")
        nyquist = sr / 2.0
        if not isinstance(config.components, (list, tuple)) or len(config.components) == 0:
            raise SignalValidationError("At least one ToneComponent is required.")
        clean_comps = tuple(cls.validate_component(c, nyquist) for c in config.components)
        noise = cls.parse_float(config.noise_level, "noise_level")
        if not (0.0 <= noise <= 5.0):
            raise SignalValidationError("Noise level must be between 0.0 and 5.0.")
        seed = cls.parse_int(config.noise_seed, "noise_seed")
        if not isinstance(config.window_name, str):
            raise SignalValidationError("window_name must be a string.")
        win = config.window_name.strip().lower()
        if win not in VALID_WINDOWS:
            raise SignalValidationError(f"Unsupported window '{config.window_name}'.")
        clean_filter = cls.validate_filter(config.filter_config, nyquist)
        return SignalConfig(
            sample_rate_hz=sr,
            num_samples=n,
            components=clean_comps,
            noise_level=noise,
            noise_seed=seed,
            window_name=win,
            filter_config=clean_filter,
        )
