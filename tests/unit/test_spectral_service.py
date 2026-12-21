"""Unit tests for SpectralStudioService filtering, peaks, Parseval check, and reports."""

import math
import pytest

from src.services.models import FilterConfig, SignalConfig, SignalValidationError, ToneComponent
from src.services.spectral_service import SpectralStudioService


def test_exact_roundtrip_all_filters_and_parseval_theorem():
    base_comps = (
        ToneComponent("sine", 5.0, 1.0, 0.0),
        ToneComponent("sine", 20.0, 0.8, 0.0),
    )

    cfg_none = SignalConfig(128.0, 128, base_comps, window_name="rectangular", filter_config=FilterConfig("none"))
    res_none = SpectralStudioService.analyze(cfg_none, include_dft_benchmark=True)
    assert res_none.dft_time_ms is not None and res_none.fft_time_ms >= 0.0
    assert math.isclose(res_none.parseval_time_energy, res_none.parseval_freq_energy, rel_tol=1e-6)
    for raw, rec in zip(res_none.raw_signal, res_none.filtered_signal):
        assert math.isclose(raw, rec, abs_tol=1e-6)
    peak_freqs = [p.frequency_hz for p in res_none.dominant_peaks[:2]]
    assert peak_freqs == [5.0, 20.0]

    res_lp = SpectralStudioService.analyze(
        SignalConfig(128.0, 128, base_comps, window_name="rectangular", filter_config=FilterConfig("lowpass", 0.0, 10.0))
    )
    assert math.isclose(res_lp.filtered_magnitudes[5], 1.0, abs_tol=1e-5)
    assert math.isclose(res_lp.filtered_magnitudes[20], 0.0, abs_tol=1e-9)

    res_hp = SpectralStudioService.analyze(
        SignalConfig(128.0, 128, base_comps, window_name="rectangular", filter_config=FilterConfig("highpass", 12.0, 0.0))
    )
    assert math.isclose(res_hp.filtered_magnitudes[5], 0.0, abs_tol=1e-9)
    assert math.isclose(res_hp.filtered_magnitudes[20], 0.8, abs_tol=1e-5)

    res_bp = SpectralStudioService.analyze(
        SignalConfig(128.0, 128, base_comps, window_name="rectangular", filter_config=FilterConfig("bandpass", 15.0, 25.0))
    )
    assert math.isclose(res_bp.filtered_magnitudes[5], 0.0, abs_tol=1e-9)
    assert math.isclose(res_bp.filtered_magnitudes[20], 0.8, abs_tol=1e-5)

    res_bs = SpectralStudioService.analyze(
        SignalConfig(128.0, 128, base_comps, window_name="rectangular", filter_config=FilterConfig("bandstop", 15.0, 25.0))
    )
    assert math.isclose(res_bs.filtered_magnitudes[5], 1.0, abs_tol=1e-5)
    assert math.isclose(res_bs.filtered_magnitudes[20], 0.0, abs_tol=1e-9)


def test_reports_zero_signal_and_service_errors():
    zero_cfg = SignalConfig(64.0, 64, (ToneComponent("sine", 4.0, 0.0),), window_name="rectangular")
    res_zero = SpectralStudioService.analyze(zero_cfg, include_dft_benchmark=False)
    assert res_zero.dominant_peaks == ()
    rep_zero = SpectralStudioService.export_report(res_zero)
    assert "None (zero-amplitude signal)" in rep_zero

    tone_cfg = SignalConfig(64.0, 64, (ToneComponent("cosine", 6.0, 2.0),), window_name="hann")
    res_tone = SpectralStudioService.analyze(tone_cfg, include_dft_benchmark=True)
    rep_tone = SpectralStudioService.export_report(res_tone)
    assert "Exact DFT Runtime:" in rep_tone
    assert "Dominant Spectral Peaks:" in rep_tone

    with pytest.raises(SignalValidationError):
        SpectralStudioService.analyze(tone_cfg, include_dft_benchmark="yes")  # type: ignore[arg-type]
    with pytest.raises(SignalValidationError):
        SpectralStudioService.export_report("bad")  # type: ignore[arg-type]
