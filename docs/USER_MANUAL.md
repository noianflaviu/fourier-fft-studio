# Fourier & FFT Signal Studio — Step-by-Step User Manual

## 1. Launching the Studio & Clean Dual-Tone Analysis
Activate the virtual environment and run `python main.py` (or `python3 main.py`). The default preset **Clean Dual-Tone (5 Hz + 18 Hz)** displays the composite waveform in the Time Domain (top) and its exact single-sided Radix-2 FFT peaks at `5.0 Hz` and `18.0 Hz` (bottom).

![Clean Dual-Tone Main View](screenshots/01_dual_tone_main.png)

## 2. Denoising a Signal with a Low-Pass Frequency Filter
1. Select **Noisy Sensor (6 Hz + 32 Hz Interference)** from **Signal Presets**.
2. Observe how the `LOWPASS` mask (`15.0 Hz` yellow cutoff) eliminates the `32 Hz` interference peak and high-frequency noise, reconstructing a clean `6 Hz` green waveform via IFFT.

![Noisy Sensor Low-Pass Filtering](screenshots/02_noisy_lowpass.png)

## 3. Exploring Square Wave Harmonics
1. Select **Square Wave Harmonics (4 Hz)** to inspect the odd harmonic series (`4 Hz`, `12 Hz`, `20 Hz`, `28 Hz`...) produced by a square wave.
2. Notice how keeping only frequencies below `14 Hz` smooths the sharp square edges into a sum of the first two harmonics.

![Square Wave Harmonics](screenshots/03_square_harmonics.png)

## 4. Band-Pass Filtering & DFT vs. FFT Speed Benchmark
1. Select **Three-Band Chord (6 + 18 + 36 Hz)** with `BANDPASS` (`12–26 Hz`) and click **Benchmark DFT vs FFT**.
2. Inspect the highlighted passband isolating `18.0 Hz`, the **Parseval Energy** equality check, and the measured speedup of the $O(N \log N)$ Radix-2 FFT over the $O(N^2)$ exact DFT in the bottom telemetry bar.

![Band-Pass Filter and DFT vs FFT Benchmark](screenshots/04_bandpass_benchmark.png)

## 5. Crash-Proof Nyquist & Input Validation
Entering non-numeric text (e.g., `abc`) or a frequency at or above the Nyquist limit ($f_s / 2$) and clicking **Analyze & Apply Filter** raises a clear **Signal Validation Error** dialog without crashing the studio.

![Signal Validation Error](screenshots/05_validation_error.png)
