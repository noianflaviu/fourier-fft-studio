"""Discrete composite signal synthesizer and built-in spectral presets."""

import math
import random
from typing import Dict, List, Tuple

from src.services.models import FilterConfig, SignalConfig, ToneComponent
from src.services.validator import SignalValidator

SIGNAL_PRESETS: Dict[str, SignalConfig] = {
    "Clean Dual-Tone (5 Hz + 18 Hz)": SignalConfig(
        sample_rate_hz=128.0,
        num_samples=128,
        components=(
            ToneComponent("sine", 5.0, 1.0, 0.0),
            ToneComponent("cosine", 18.0, 0.6, 0.0),
        ),
        noise_level=0.0,
        window_name="rectangular",
        filter_config=FilterConfig("none", 0.0, 0.0),
    ),
    "Noisy Sensor (6 Hz + 32 Hz Interference)": SignalConfig(
        sample_rate_hz=128.0,
        num_samples=128,
        components=(
            ToneComponent("sine", 6.0, 1.2, 0.0),
            ToneComponent("sine", 32.0, 0.7, 0.0),
        ),
        noise_level=0.25,
        window_name="hann",
        filter_config=FilterConfig("lowpass", 0.0, 15.0),
    ),
    "Square Wave Harmonics (4 Hz)": SignalConfig(
        sample_rate_hz=128.0,
        num_samples=128,
        components=(ToneComponent("square", 4.0, 1.0, 0.0),),
        noise_level=0.0,
        window_name="rectangular",
        filter_config=FilterConfig("lowpass", 0.0, 14.0),
    ),
    "Three-Band Chord (6 + 18 + 36 Hz)": SignalConfig(
        sample_rate_hz=128.0,
        num_samples=128,
        components=(
            ToneComponent("sine", 6.0, 0.9, 0.0),
            ToneComponent("sine", 18.0, 1.0, 30.0),
            ToneComponent("sawtooth", 36.0, 0.6, 0.0),
        ),
        noise_level=0.05,
        window_name="hamming",
        filter_config=FilterConfig("bandpass", 12.0, 26.0),
    ),
}


class SignalGenerator:
    """Generates validated discrete time-domain signals from periodic components and noise."""

    @staticmethod
    def generate_component(
        component: ToneComponent, sample_rate_hz: float, num_samples: int
    ) -> List[float]:
        """Synthesize one periodic waveform (sine, cosine, square, or sawtooth)."""
        phase_rad = math.radians(component.phase_deg)
        output: List[float] = []
        for idx in range(num_samples):
            t = idx / sample_rate_hz
            angle = 2.0 * math.pi * component.frequency_hz * t + phase_rad
            if component.waveform == "sine":
                val = math.sin(angle)
            elif component.waveform == "cosine":
                val = math.cos(angle)
            elif component.waveform == "square":
                val = 1.0 if math.sin(angle) >= 0.0 else -1.0
            else:
                frac = (component.frequency_hz * t + component.phase_deg / 360.0) % 1.0
                val = 2.0 * frac - 1.0
            output.append(component.amplitude * val)
        return output

    @classmethod
    def generate_signal(cls, config: SignalConfig) -> Tuple[List[float], List[float]]:
        """Validate config and return (time_axis_seconds, composite_samples)."""
        valid = SignalValidator.validate_config(config)
        n = valid.num_samples
        time_axis = [i / valid.sample_rate_hz for i in range(n)]
        total = [0.0] * n
        for comp in valid.components:
            wave = cls.generate_component(comp, valid.sample_rate_hz, n)
            total = [a + b for a, b in zip(total, wave)]
        if valid.noise_level > 0.0:
            rng = random.Random(valid.noise_seed)
            total = [val + rng.gauss(0.0, valid.noise_level) for val in total]
        return time_axis, total
