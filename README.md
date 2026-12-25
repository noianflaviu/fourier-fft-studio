# Fourier & FFT Signal Studio (Radix-2 FFT & Spectral Filtering)

Interactive **signal synthesis, spectral analysis, and frequency-domain filtering studio** built from scratch in Python 3 using a **3-tier layered architecture**, featuring a custom Complex Number & Cooley–Tukey Radix-2 FFT framework, spectral windows, ideal frequency masks, and a live Tkinter oscilloscope/spectrum visualizer.

## Key Features
- **Custom Maths & Spectral Framework (`src/maths_framework/`):** implemented from scratch with strict validation and **100% unit test coverage**:
  - Immutable `ComplexNumber` arithmetic (algebraic operations, conjugate, magnitude, phase, Euler's formula `from_polar`).
  - Exact $O(N^2)$ `dft` and Cooley–Tukey $O(N \log N)$ Radix-2 `fft` / `ifft`, plus `magnitude_spectrum`, `phase_spectrum`, and `power_spectrum`.
  - Spectral windowing functions (`rectangular`, `hann`, `hamming`, `blackman`) to control spectral leakage.
- **Signal Synthesis, Validation & Spectral Services (`src/services/`):** multi-tone composite generator (`sine`, `cosine`, `square`, `sawtooth` + deterministic Gaussian noise), strict Nyquist & cutoff validator, symmetric ideal frequency-domain filters (`none`, `lowpass`, `highpass`, `bandpass`, `bandstop`), automatic peak detection, Parseval energy verification, DFT-vs-FFT benchmarking, and report export (**100% coverage**).
- **Interactive Desktop Studio (`src/gui/`):** 4 built-in presets, live Time-Domain oscilloscope (raw/windowed vs. IFFT-reconstructed signal), single-sided FFT Spectrum Analyzer with passband shading and peak markers, DFT-vs-FFT speedup telemetry, and crash-proof validation dialogs.

## Architecture (3-Tier Layered)
~~~text
src/
├── maths_framework/   # Tier 1: ComplexNumber, DFT/Radix-2 FFT/IFFT, Window Functions
├── services/          # Tier 2: SignalGenerator, SignalValidator, SpectralStudioService
└── gui/               # Tier 3: Tkinter Studio Controls & SpectralPlotRenderer
~~~

## Installation & Quick Start
1. Clone the repository:
~~~bash
git clone https://github.com/noianflaviu/fourier-fft-studio.git
cd fourier-fft-studio
~~~
2. Create a virtual environment and install dependencies (macOS / Linux):
~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~
   Or on Windows (PowerShell):
~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
~~~
3. Launch the studio:
~~~bash
python main.py
~~~

## Tests & Coverage (100%)
~~~bash
pytest --cov=src/maths_framework --cov=src/services --cov-report=term-missing --cov-report=html:docs/coverage_report
~~~
- Summary table: [`docs/coverage_summary.txt`](docs/coverage_summary.txt)
- Full HTML coverage report: `docs/coverage_report/index.html`

## Documentation & User Manual
- Auto-generated API docs: `docs/api/index.html` (generated with `pdoc src -o docs/api`)
- Step-by-step User Manual: [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)
