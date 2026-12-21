"""Integration test verifying SignalGenerator -> Windows -> Radix-2 FFT -> Filter -> IFFT."""

import math

from src.services.signal_generator import SIGNAL_PRESETS
from src.services.spectral_service import SpectralStudioService


def test_end_to_end_noisy_sensor_denoising_pipeline():
    cfg = SIGNAL_PRESETS["Noisy Sensor (6 Hz + 32 Hz Interference)"]
    res = SpectralStudioService.analyze(cfg, include_dft_benchmark=True)

    assert len(res.time_axis) == 128
    assert len(res.filtered_signal) == 128
    assert res.filtered_rms < res.signal_rms
    assert math.isclose(res.parseval_time_energy, res.parseval_freq_energy, rel_tol=1e-6)
    assert math.isclose(res.filtered_magnitudes[32], 0.0, abs_tol=1e-9)
    assert res.filtered_magnitudes[6] > 0.4
    assert "FFT Speedup:" in SpectralStudioService.export_report(res)
