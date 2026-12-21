"""Unit tests for the discrete composite SignalGenerator and built-in presets."""

import math

from src.services.models import SignalConfig, ToneComponent
from src.services.signal_generator import SIGNAL_PRESETS, SignalGenerator


def test_all_waveforms_noise_and_presets():
    cfg = SignalConfig(
        sample_rate_hz=64.0,
        num_samples=64,
        components=(
            ToneComponent("sine", 4.0, 1.0, 0.0),
            ToneComponent("cosine", 8.0, 0.5, 0.0),
            ToneComponent("square", 2.0, 0.25, 0.0),
            ToneComponent("sawtooth", 2.0, 0.25, 0.0),
        ),
        noise_level=0.1,
        noise_seed=99,
        window_name="hann",
    )
    t1, s1 = SignalGenerator.generate_signal(cfg)
    t2, s2 = SignalGenerator.generate_signal(cfg)
    assert len(t1) == 64 and len(s1) == 64
    assert math.isclose(t1[1], 1.0 / 64.0)
    assert s1 == s2

    for name, preset in SIGNAL_PRESETS.items():
        t_axis, samples = SignalGenerator.generate_signal(preset)
        assert len(t_axis) == preset.num_samples and len(samples) == preset.num_samples, name
