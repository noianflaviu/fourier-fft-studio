"""Interactive desktop GUI for Fourier & FFT Signal Studio."""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import List, Optional, Tuple

from src.gui.plot_renderer import SpectralPlotRenderer
from src.services.models import (
    AnalysisResult,
    FilterConfig,
    SignalConfig,
    SignalValidationError,
    ToneComponent,
)
from src.services.signal_generator import SIGNAL_PRESETS
from src.services.spectral_service import SpectralStudioService
from src.services.validator import (
    VALID_FILTERS,
    VALID_SIZES,
    VALID_WAVEFORMS,
    VALID_WINDOWS,
    SignalValidator,
)


class FourierStudioApp:
    """Presentation layer (Tier 3) for signal synthesis, FFT analysis, and spectral filtering."""

    BG_DARK = "#0f172a"
    BG_PANEL = "#1e293b"
    FG_TEXT = "#f8fafc"
    FG_MUTED = "#94a3b8"
    ACCENT = "#38bdf8"
    SUCCESS = "#4ade80"
    DANGER = "#f87171"

    def __init__(self, root: tk.Tk) -> None:
        """Initialize the Fourier Studio window, control variables, and default preset."""
        self._root = root
        self._root.title("Fourier & FFT Signal Studio (Radix-2 FFT & Spectral Filtering)")
        self._root.geometry("1300x820")
        self._root.minsize(1100, 700)
        self._root.configure(bg=self.BG_DARK)

        preset_names = list(SIGNAL_PRESETS.keys())
        self._preset_var = tk.StringVar(value=preset_names[0])
        self._sr_var = tk.StringVar(value="128")
        self._n_var = tk.StringVar(value="128")
        self._window_var = tk.StringVar(value="rectangular")
        self._noise_var = tk.StringVar(value="0.0")
        self._filter_var = tk.StringVar(value="none")
        self._low_cut_var = tk.StringVar(value="0.0")
        self._high_cut_var = tk.StringVar(value="15.0")
        self._show_windowed_var = tk.BooleanVar(value=False)

        # Up to 3 editable tone rows: (enabled, waveform, freq, amp, phase_deg)
        self._tone_rows: List[Tuple[tk.BooleanVar, tk.StringVar, tk.StringVar, tk.StringVar, float]] = [
            (tk.BooleanVar(value=True), tk.StringVar(value="sine"), tk.StringVar(value="5.0"), tk.StringVar(value="1.0"), 0.0),
            (tk.BooleanVar(value=True), tk.StringVar(value="cosine"), tk.StringVar(value="18.0"), tk.StringVar(value="0.6"), 0.0),
            (tk.BooleanVar(value=False), tk.StringVar(value="sawtooth"), tk.StringVar(value="36.0"), tk.StringVar(value="0.5"), 0.0),
        ]

        self._peaks_var = tk.StringVar(value="Dominant Peaks: ---")
        self._metrics_var = tk.StringVar(value="Parseval Check & Timing: ---")
        self._status_var = tk.StringVar(value="Ready.")
        self._last_result: Optional[AnalysisResult] = None

        self._configure_styles()
        self._build_layout(preset_names)
        self._apply_preset()

    def _configure_styles(self) -> None:
        """Apply cohesive dark ttk styling matching the MARPI desktop suite."""
        style = ttk.Style(self._root)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG_DARK)
        style.configure("Panel.TFrame", background=self.BG_PANEL)
        style.configure("TLabelframe", background=self.BG_PANEL, foreground=self.ACCENT, bordercolor="#334155")
        style.configure("TLabelframe.Label", background=self.BG_PANEL, foreground=self.ACCENT, font=("Helvetica", 10, "bold"))
        style.configure("TLabel", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.configure("TButton", background="#334155", foreground=self.FG_TEXT, padding=5, borderwidth=0)
        style.map("TButton", background=[("active", "#475569")])
        style.configure("Accent.TButton", background="#0284c7", foreground="#ffffff", padding=6, font=("Helvetica", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#0369a1")])
        style.configure("TCheckbutton", background=self.BG_PANEL, foreground=self.FG_TEXT)
        style.map("TCheckbutton", background=[("active", self.BG_PANEL)])

    def _build_layout(self, preset_names: List[str]) -> None:
        """Construct left control sidebar and right time/frequency visualization panes."""
        main = ttk.Frame(self._root)
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # LEFT SIDEBAR
        left = ttk.Frame(main, style="Panel.TFrame", width=375)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(left, text="FOURIER & FFT STUDIO", bg=self.BG_PANEL, fg=self.ACCENT, font=("Helvetica", 13, "bold")).pack(anchor="w", padx=12, pady=(10, 0))
        tk.Label(left, text="Custom Radix-2 FFT, Windows & Spectral Filters", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Helvetica", 9)).pack(anchor="w", padx=12, pady=(0, 8))

        # Presets
        p_box = ttk.LabelFrame(left, text="Signal Presets")
        p_box.pack(fill=tk.X, padx=10, pady=4)
        p_cb = ttk.Combobox(p_box, textvariable=self._preset_var, values=preset_names, state="readonly")
        p_cb.pack(fill=tk.X, padx=8, pady=6)
        p_cb.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset())

        # Sampling & Window
        s_box = ttk.LabelFrame(left, text="Sampling & Windowing")
        s_box.pack(fill=tk.X, padx=10, pady=4)
        grid1 = ttk.Frame(s_box, style="Panel.TFrame")
        grid1.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(grid1, text="Sample Rate (Hz):").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(grid1, textvariable=self._sr_var, width=10).grid(row=0, column=1, sticky="e", padx=(6, 0), pady=2)
        ttk.Label(grid1, text="Samples (N = 2^k):").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Combobox(grid1, textvariable=self._n_var, values=[str(n) for n in VALID_SIZES], state="readonly", width=8).grid(row=1, column=1, sticky="e", padx=(6, 0), pady=2)
        ttk.Label(grid1, text="Spectral Window:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Combobox(grid1, textvariable=self._window_var, values=list(VALID_WINDOWS), state="readonly", width=12).grid(row=2, column=1, sticky="e", padx=(6, 0), pady=2)
        ttk.Label(grid1, text="Gaussian Noise (σ):").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(grid1, textvariable=self._noise_var, width=10).grid(row=3, column=1, sticky="e", padx=(6, 0), pady=2)
        grid1.columnconfigure(0, weight=1)

        # Signal Components
        c_box = ttk.LabelFrame(left, text="Signal Components (Up to 3 Tones)")
        c_box.pack(fill=tk.X, padx=10, pady=4)
        hdr = ttk.Frame(c_box, style="Panel.TFrame")
        hdr.pack(fill=tk.X, padx=8, pady=(4, 0))
        tk.Label(hdr, text="On   Waveform        Freq(Hz)   Amp", bg=self.BG_PANEL, fg=self.FG_MUTED, font=("Courier", 8, "bold")).pack(anchor="w")

        for enabled_v, wf_v, freq_v, amp_v, _ph in self._tone_rows:
            row = ttk.Frame(c_box, style="Panel.TFrame")
            row.pack(fill=tk.X, padx=8, pady=3)
            ttk.Checkbutton(row, variable=enabled_v).pack(side=tk.LEFT, padx=(0, 4))
            ttk.Combobox(row, textvariable=wf_v, values=list(VALID_WAVEFORMS), state="readonly", width=9).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Entry(row, textvariable=freq_v, width=7).pack(side=tk.LEFT, padx=(0, 6))
            ttk.Entry(row, textvariable=amp_v, width=6).pack(side=tk.LEFT)

        # Frequency-Domain Filter
        f_box = ttk.LabelFrame(left, text="Frequency-Domain Filter (Ideal Mask)")
        f_box.pack(fill=tk.X, padx=10, pady=4)
        grid2 = ttk.Frame(f_box, style="Panel.TFrame")
        grid2.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(grid2, text="Filter Mode:").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(grid2, textvariable=self._filter_var, values=list(VALID_FILTERS), state="readonly", width=12).grid(row=0, column=1, sticky="e", pady=2)
        ttk.Label(grid2, text="Low Cutoff (Hz):").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(grid2, textvariable=self._low_cut_var, width=10).grid(row=1, column=1, sticky="e", pady=2)
        ttk.Label(grid2, text="High Cutoff (Hz):").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(grid2, textvariable=self._high_cut_var, width=10).grid(row=2, column=1, sticky="e", pady=2)
        grid2.columnconfigure(0, weight=1)

        # View option + Action buttons
        ttk.Checkbutton(left, text="Overlay windowed input on Time Plot", variable=self._show_windowed_var, command=self._redraw_plots).pack(anchor="w", padx=12, pady=(4, 6))

        ttk.Button(left, text="Analyze & Apply Filter", style="Accent.TButton", command=lambda: self._run_analysis(include_dft=False)).pack(fill=tk.X, padx=10, pady=3)
        btn_row = ttk.Frame(left, style="Panel.TFrame")
        btn_row.pack(fill=tk.X, padx=10, pady=(2, 10))
        ttk.Button(btn_row, text="Benchmark DFT vs FFT", command=lambda: self._run_analysis(include_dft=True)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(btn_row, text="Export Report", command=self._export_report).pack(side=tk.LEFT)

        # RIGHT VISUALIZATION PANE
        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._time_canvas = tk.Canvas(right, bg="#020617", highlightthickness=1, highlightbackground="#334155")
        self._time_canvas.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self._time_canvas.bind("<Configure>", lambda _e: self._redraw_plots())

        self._freq_canvas = tk.Canvas(right, bg="#020617", highlightthickness=1, highlightbackground="#334155")
        self._freq_canvas.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self._freq_canvas.bind("<Configure>", lambda _e: self._redraw_plots())

        telemetry = ttk.Frame(right, style="Panel.TFrame")
        telemetry.pack(fill=tk.X)
        tk.Label(telemetry, textvariable=self._peaks_var, bg=self.BG_PANEL, fg="#facc15", anchor="w", font=("Courier", 9, "bold")).pack(fill=tk.X, padx=12, pady=(6, 1))
        tk.Label(telemetry, textvariable=self._metrics_var, bg=self.BG_PANEL, fg=self.ACCENT, anchor="w", font=("Courier", 9)).pack(fill=tk.X, padx=12, pady=1)
        self._status_lbl = tk.Label(telemetry, textvariable=self._status_var, bg=self.BG_PANEL, fg=self.SUCCESS, anchor="w", font=("Helvetica", 9))
        self._status_lbl.pack(fill=tk.X, padx=12, pady=(2, 7))

    def _set_status(self, message: str, is_error: bool = False) -> None:
        """Display status text with green (ok) or red (error) emphasis."""
        self._status_var.set(message)
        self._status_lbl.configure(fg=self.DANGER if is_error else self.SUCCESS)

    def _apply_preset(self) -> None:
        """Load the selected preset into all UI fields and run spectral analysis."""
        preset = SIGNAL_PRESETS[self._preset_var.get()]
        self._sr_var.set(f"{preset.sample_rate_hz:g}")
        self._n_var.set(str(preset.num_samples))
        self._window_var.set(preset.window_name)
        self._noise_var.set(f"{preset.noise_level:g}")
        self._filter_var.set(preset.filter_config.filter_type)
        self._low_cut_var.set(f"{preset.filter_config.low_cutoff_hz:g}")
        self._high_cut_var.set(f"{preset.filter_config.high_cutoff_hz:g}")

        new_rows = []
        for idx, (en_v, wf_v, f_v, a_v, _ph) in enumerate(self._tone_rows):
            if idx < len(preset.components):
                comp = preset.components[idx]
                en_v.set(True)
                wf_v.set(comp.waveform)
                f_v.set(f"{comp.frequency_hz:g}")
                a_v.set(f"{comp.amplitude:g}")
                new_rows.append((en_v, wf_v, f_v, a_v, comp.phase_deg))
            else:
                en_v.set(False)
                new_rows.append((en_v, wf_v, f_v, a_v, 0.0))
        self._tone_rows = new_rows
        self._run_analysis(include_dft=False)

    def _build_config_from_ui(self) -> SignalConfig:
        """Parse and validate every UI entry into an immutable SignalConfig."""
        sr = SignalValidator.parse_float(self._sr_var.get(), "Sample Rate (Hz)")
        n = SignalValidator.parse_int(self._n_var.get(), "Samples (N)")
        noise = SignalValidator.parse_float(self._noise_var.get(), "Gaussian Noise")
        low_c = SignalValidator.parse_float(self._low_cut_var.get(), "Low Cutoff (Hz)")
        high_c = SignalValidator.parse_float(self._high_cut_var.get(), "High Cutoff (Hz)")

        components: List[ToneComponent] = []
        for idx, (en_v, wf_v, f_v, a_v, phase_deg) in enumerate(self._tone_rows, start=1):
            if not en_v.get():
                continue
            freq = SignalValidator.parse_float(f_v.get(), f"Tone {idx} Frequency (Hz)")
            amp = SignalValidator.parse_float(a_v.get(), f"Tone {idx} Amplitude")
            components.append(ToneComponent(wf_v.get(), freq, amp, phase_deg))

        if not components:
            raise SignalValidationError("Enable at least one signal component.")

        cfg = SignalConfig(
            sample_rate_hz=sr,
            num_samples=n,
            components=tuple(components),
            noise_level=noise,
            window_name=self._window_var.get(),
            filter_config=FilterConfig(self._filter_var.get(), low_c, high_c),
        )
        return SignalValidator.validate_config(cfg)

    def _run_analysis(self, include_dft: bool = False) -> None:
        """Run the service pipeline and refresh plots and telemetry readouts."""
        try:
            cfg = self._build_config_from_ui()
            res = SpectralStudioService.analyze(cfg, include_dft_benchmark=include_dft)
        except SignalValidationError as exc:
            self._set_status(f"Validation error: {exc}", is_error=True)
            messagebox.showerror("Signal Validation Error", str(exc))
            return

        self._last_result = res
        if res.dominant_peaks:
            peak_str = "  |  ".join(
                f"{p.frequency_hz:.1f} Hz ({p.magnitude:.2f})" for p in res.dominant_peaks[:4]
            )
        else:
            peak_str = "None"
        self._peaks_var.set(f"Dominant Peaks: {peak_str}")

        timing = f"FFT: {res.fft_time_ms:.2f} ms"
        if res.dft_time_ms is not None:
            speedup = res.dft_time_ms / max(res.fft_time_ms, 1e-6)
            timing += f"  |  DFT: {res.dft_time_ms:.2f} ms  ({speedup:.1f}x faster)"
        self._metrics_var.set(
            f"Parseval Energy: Time={res.parseval_time_energy:.3f} vs Freq={res.parseval_freq_energy:.3f}   |   {timing}"
        )
        mode_msg = "DFT vs. FFT benchmark completed." if include_dft else "Spectral analysis updated."
        self._set_status(f"{mode_msg} Nyquist limit = {cfg.sample_rate_hz / 2.0:.1f} Hz.")
        self._redraw_plots()

    def _redraw_plots(self) -> None:
        """Render both time-domain and frequency-domain canvases from the latest result."""
        if self._last_result is None:
            return
        SpectralPlotRenderer.draw_time_domain(
            self._time_canvas, self._last_result, show_windowed=self._show_windowed_var.get()
        )
        SpectralPlotRenderer.draw_frequency_domain(self._freq_canvas, self._last_result)

    def _export_report(self) -> None:
        """Save the current spectral analysis report to a text file."""
        if self._last_result is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(SpectralStudioService.export_report(self._last_result))
            self._set_status(f"Exported spectral report to {path}")
        except OSError as exc:
            self._set_status(f"Export failed: {exc}", is_error=True)
            messagebox.showerror("Export Error", str(exc))


def launch_app() -> None:
    """Create the root Tkinter window and run Fourier & FFT Signal Studio."""
    root = tk.Tk()
    FourierStudioApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_app()
