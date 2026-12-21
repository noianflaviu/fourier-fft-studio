"""Spectral analysis, frequency-domain filtering, and DFT-vs-FFT benchmark service."""

import math
import time
from typing import List, Optional, Sequence, Tuple

from src.maths_framework.complex_number import ComplexNumber
from src.maths_framework.fourier_transform import (
    dft,
    fft,
    ifft,
    magnitude_spectrum,
    phase_spectrum,
    power_spectrum,
)
from src.maths_framework.window_functions import apply_window
from src.services.models import (
    AnalysisResult,
    FilterConfig,
    PeakInfo,
    SignalConfig,
    SignalValidationError,
)
from src.services.signal_generator import SignalGenerator
from src.services.validator import SignalValidator


class SpectralStudioService:
    """Orchestrates signal generation, windowing, FFT/DFT, ideal filtering, and IFFT."""

    @staticmethod
    def _bin_frequency_hz(bin_index: int, n: int, sample_rate_hz: float) -> float:
        """Map a two-sided FFT bin index (0..N-1) to its physical frequency in [0, Nyquist]."""
        effective_k = bin_index if bin_index <= n // 2 else n - bin_index
        return (effective_k * sample_rate_hz) / n

    @staticmethod
    def _keep_bin(freq_hz: float, fcfg: FilterConfig) -> bool:
        """Return True if a frequency bin passes through the configured ideal filter."""
        ftype = fcfg.filter_type
        if ftype == "none":
            return True
        if ftype == "lowpass":
            return freq_hz <= fcfg.high_cutoff_hz
        if ftype == "highpass":
            return freq_hz >= fcfg.low_cutoff_hz
        if ftype == "bandpass":
            return fcfg.low_cutoff_hz <= freq_hz <= fcfg.high_cutoff_hz
        return not (fcfg.low_cutoff_hz <= freq_hz <= fcfg.high_cutoff_hz)

    @classmethod
    def _apply_frequency_filter(
        cls, spectrum: Sequence[ComplexNumber], sample_rate_hz: float, fcfg: FilterConfig
    ) -> List[ComplexNumber]:
        """Apply a symmetric frequency-domain mask preserving Hermitian symmetry."""
        n = len(spectrum)
        zero = ComplexNumber(0.0, 0.0)
        return [
            val
            if cls._keep_bin(cls._bin_frequency_hz(k, n, sample_rate_hz), fcfg)
            else zero
            for k, val in enumerate(spectrum)
        ]

    @staticmethod
    def _single_sided_amplitudes(spectrum: Sequence[ComplexNumber]) -> List[float]:
        """Compute single-sided normalized amplitude spectrum for bins 0..N/2."""
        n = len(spectrum)
        half = n // 2
        mags = magnitude_spectrum(list(spectrum))
        amps: List[float] = []
        for k in range(half + 1):
            scale = (1.0 / n) if k in (0, half) else (2.0 / n)
            amps.append(mags[k] * scale)
        return amps

    @staticmethod
    def _find_dominant_peaks(
        freq_axis: Sequence[float],
        magnitudes: Sequence[float],
        phases: Sequence[float],
        max_peaks: int = 5,
    ) -> Tuple[PeakInfo, ...]:
        """Identify local spectral maxima sorted by descending amplitude."""
        peaks: List[PeakInfo] = []
        last = len(magnitudes) - 1
        for k, mag in enumerate(magnitudes):
            if mag < 1e-6:
                continue
            left_ok = (k == 0) or (mag >= magnitudes[k - 1])
            right_ok = (k == last) or (mag >= magnitudes[k + 1])
            if left_ok and right_ok:
                peaks.append(PeakInfo(freq_axis[k], mag, phases[k]))
        peaks.sort(key=lambda p: p.magnitude, reverse=True)
        return tuple(peaks[:max_peaks])

    @staticmethod
    def _compute_rms(samples: Sequence[float]) -> float:
        """Compute Root-Mean-Square amplitude of a discrete real signal."""
        return math.sqrt(sum(x * x for x in samples) / len(samples))

    @classmethod
    def analyze(
        cls, config: SignalConfig, include_dft_benchmark: bool = False
    ) -> AnalysisResult:
        """Run the full Signal -> Window -> FFT -> Filter -> IFFT spectral pipeline."""
        if not isinstance(include_dft_benchmark, bool):
            raise SignalValidationError("include_dft_benchmark must be a boolean.")
        valid = SignalValidator.validate_config(config)
        time_axis, raw_signal = SignalGenerator.generate_signal(valid)
        windowed = apply_window(raw_signal, valid.window_name)

        t0 = time.perf_counter()
        raw_spec = fft(windowed)
        fft_ms = (time.perf_counter() - t0) * 1000.0

        dft_ms: Optional[float] = None
        if include_dft_benchmark:
            t1 = time.perf_counter()
            _ = dft(windowed)
            dft_ms = (time.perf_counter() - t1) * 1000.0

        filtered_spec = cls._apply_frequency_filter(
            raw_spec, valid.sample_rate_hz, valid.filter_config
        )
        filtered_signal = [c.real for c in ifft(filtered_spec)]

        n = valid.num_samples
        half = n // 2
        freq_axis = [(k * valid.sample_rate_hz) / n for k in range(half + 1)]
        raw_amps = cls._single_sided_amplitudes(raw_spec)
        filt_amps = cls._single_sided_amplitudes(filtered_spec)
        raw_phases = phase_spectrum(raw_spec)[: half + 1]
        peaks = cls._find_dominant_peaks(freq_axis, raw_amps, raw_phases)

        time_energy = sum(x * x for x in windowed)
        freq_energy = sum(power_spectrum(raw_spec)) / n

        return AnalysisResult(
            config=valid,
            time_axis=tuple(time_axis),
            raw_signal=tuple(raw_signal),
            windowed_signal=tuple(windowed),
            filtered_signal=tuple(filtered_signal),
            freq_axis=tuple(freq_axis),
            raw_magnitudes=tuple(raw_amps),
            filtered_magnitudes=tuple(filt_amps),
            raw_phases=tuple(raw_phases),
            dominant_peaks=peaks,
            fft_time_ms=fft_ms,
            dft_time_ms=dft_ms,
            signal_rms=cls._compute_rms(windowed),
            filtered_rms=cls._compute_rms(filtered_signal),
            parseval_time_energy=time_energy,
            parseval_freq_energy=freq_energy,
        )

    @staticmethod
    def export_report(result: AnalysisResult) -> str:
        """Format spectral metrics, Parseval energy check, and peaks as a text report."""
        if not isinstance(result, AnalysisResult):
            raise SignalValidationError("result must be an AnalysisResult instance.")
        cfg = result.config
        fcfg = cfg.filter_config
        lines = [
            "Fourier & FFT Signal Studio — Spectral Analysis Report",
            f"Sample Rate: {cfg.sample_rate_hz:.1f} Hz  |  Samples (N): {cfg.num_samples}  |  Window: {cfg.window_name}",
            f"Filter: {fcfg.filter_type.upper()} (low={fcfg.low_cutoff_hz:.1f} Hz, high={fcfg.high_cutoff_hz:.1f} Hz)",
            f"Windowed RMS: {result.signal_rms:.4f}  |  Filtered RMS: {result.filtered_rms:.4f}",
            f"Parseval Energy Check: Time={result.parseval_time_energy:.6f} vs Freq={result.parseval_freq_energy:.6f}",
            f"Radix-2 FFT Runtime: {result.fft_time_ms:.3f} ms",
        ]
        if result.dft_time_ms is not None:
            speedup = result.dft_time_ms / max(result.fft_time_ms, 1e-6)
            lines.append(
                f"Exact DFT Runtime:   {result.dft_time_ms:.3f} ms  (FFT Speedup: {speedup:.2f}x)"
            )
        lines.append("")
        lines.append("Dominant Spectral Peaks:")
        if not result.dominant_peaks:
            lines.append("  None (zero-amplitude signal)")
        else:
            for idx, peak in enumerate(result.dominant_peaks, start=1):
                lines.append(
                    f"  {idx}. {peak.frequency_hz:6.2f} Hz  |  Amp={peak.magnitude:.4f}  |  Phase={math.degrees(peak.phase_rad):+7.2f} deg"
                )
        return "\n".join(lines)
