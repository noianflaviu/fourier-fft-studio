"""Unit tests for strict Fourier signal, window, and filter validation."""

import pytest

from src.services.models import FilterConfig, SignalConfig, SignalValidationError, ToneComponent
from src.services.validator import SignalValidator


def test_parse_float_and_int():
    assert SignalValidator.parse_float(" 12.5 ", "f") == 12.5
    assert SignalValidator.parse_float(4, "f") == 4.0
    assert SignalValidator.parse_int(" 128 ", "n") == 128
    assert SignalValidator.parse_int(64, "n") == 64

    for bad_f in (True, "  ", "abc", None, float("nan"), float("inf")):
        with pytest.raises(SignalValidationError):
            SignalValidator.parse_float(bad_f, "f")

    for bad_i in (False, "  ", "xyz", 12.5):
        with pytest.raises(SignalValidationError):
            SignalValidator.parse_int(bad_i, "n")


def test_component_filter_and_config_validation():
    good_cfg = SignalConfig(
        sample_rate_hz=128.0,
        num_samples=128,
        components=(ToneComponent("SINE", 5.0, 1.0, 45.0),),
        noise_level=0.1,
        noise_seed=7,
        window_name="HANN",
        filter_config=FilterConfig("BANDPASS", 4.0, 20.0),
    )
    clean = SignalValidator.validate_config(good_cfg)
    assert clean.window_name == "hann"
    assert clean.components[0].waveform == "sine"
    assert clean.filter_config.filter_type == "bandpass"

    assert SignalValidator.validate_filter(FilterConfig("none", 0, 0), 64.0).filter_type == "none"
    assert SignalValidator.validate_filter(FilterConfig("lowpass", 0, 20), 64.0).high_cutoff_hz == 20.0
    assert SignalValidator.validate_filter(FilterConfig("highpass", 10, 0), 64.0).low_cutoff_hz == 10.0
    assert SignalValidator.validate_filter(FilterConfig("bandstop", 10, 25), 64.0).filter_type == "bandstop"

    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component("bad", 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component(ToneComponent(123, 5.0, 1.0), 64.0)  # type: ignore[arg-type]
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component(ToneComponent("triangle", 5.0, 1.0), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component(ToneComponent("sine", 64.0, 1.0), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component(ToneComponent("sine", 5.0, 11.0), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_component(ToneComponent("sine", 5.0, 1.0, 400.0), 64.0)

    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter("bad", 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter(FilterConfig(123, 0, 0), 64.0)  # type: ignore[arg-type]
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter(FilterConfig("notch", 5, 10), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter(FilterConfig("lowpass", 0, 0.0), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter(FilterConfig("highpass", 64.0, 0), 64.0)
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_filter(FilterConfig("bandpass", 30.0, 10.0), 64.0)

    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config("bad")
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(16.0, 128, (ToneComponent("sine", 5, 1),)))
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(128.0, 100, (ToneComponent("sine", 5, 1),)))
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(128.0, 128, ()))
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(128.0, 128, (ToneComponent("sine", 5, 1),), noise_level=-0.1))
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(128.0, 128, (ToneComponent("sine", 5, 1),), window_name=123))  # type: ignore[arg-type]
    with pytest.raises(SignalValidationError):
        SignalValidator.validate_config(SignalConfig(128.0, 128, (ToneComponent("sine", 5, 1),), window_name="kaiser"))
