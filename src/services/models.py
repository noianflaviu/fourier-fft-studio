"""Domain models and service exceptions for Fourier & FFT Signal Studio."""

from dataclasses import dataclass
from typing import Optional, Tuple


class FourierServiceError(Exception):
    """Base exception for Fourier studio service-layer errors."""


class SignalValidationError(FourierServiceError, ValueError):
    """Raised when signal, window, filter, or runtime GUI parameters are invalid."""


@dataclass(frozen=True)
class ToneComponent:
    """Single periodic waveform component inside a composite discrete signal."""

    waveform: str
    frequency_hz: float
    amplitude: float
    phase_deg: float = 0.0


@dataclass(frozen=True)
class FilterConfig:
    """Ideal frequency-domain filter specification."""

    filter_type: str = "none"
    low_cutoff_hz: float = 0.0
    high_cutoff_hz: float = 0.0


@dataclass(frozen=True)
class SignalConfig:
    """Complete configuration for signal synthesis, windowing, and spectral filtering."""

    sample_rate_hz: float
    num_samples: int
    components: Tuple[ToneComponent, ...]
    noise_level: float = 0.0
    noise_seed: int = 42
    window_name: str = "hann"
    filter_config: FilterConfig = FilterConfig()


@dataclass(frozen=True)
class PeakInfo:
    """Dominant frequency component detected in the single-sided amplitude spectrum."""

    frequency_hz: float
    magnitude: float
    phase_rad: float


@dataclass(frozen=True)
class AnalysisResult:
    """Immutable payload holding time-domain, frequency-domain, and benchmark outputs."""

    config: SignalConfig
    time_axis: Tuple[float, ...]
    raw_signal: Tuple[float, ...]
    windowed_signal: Tuple[float, ...]
    filtered_signal: Tuple[float, ...]
    freq_axis: Tuple[float, ...]
    raw_magnitudes: Tuple[float, ...]
    filtered_magnitudes: Tuple[float, ...]
    raw_phases: Tuple[float, ...]
    dominant_peaks: Tuple[PeakInfo, ...]
    fft_time_ms: float
    dft_time_ms: Optional[float]
    signal_rms: float
    filtered_rms: float
    parseval_time_energy: float
    parseval_freq_energy: float
