"""Oscilloscope and spectrum analyzer canvas renderer for Fourier & FFT Studio."""

import tkinter as tk
from typing import List

from src.services.models import AnalysisResult


class SpectralPlotRenderer:
    """Renders time-domain waveforms and single-sided FFT spectra on Tkinter canvases."""

    BG_PLOT = "#020617"
    GRID_COLOR = "#1e293b"
    AXIS_COLOR = "#475569"
    TEXT_MUTED = "#94a3b8"
    RAW_COLOR = "#38bdf8"
    FILTERED_COLOR = "#4ade80"
    CUTOFF_COLOR = "#facc15"
    PASSBAND_FILL = "#0b253a"

    @classmethod
    def draw_time_domain(
        cls, canvas: tk.Canvas, res: AnalysisResult, show_windowed: bool = False
    ) -> None:
        """Draw input (raw or windowed) vs. IFFT-reconstructed filtered time-domain waveforms."""
        canvas.delete("all")
        w = max(520, canvas.winfo_width())
        h = max(210, canvas.winfo_height())

        left, right, top, bottom = 56, 20, 30, 32
        pw = max(10, w - left - right)
        ph = max(10, h - top - bottom)

        input_sig = res.windowed_signal if show_windowed else res.raw_signal
        filt_sig = res.filtered_signal
        t_axis = res.time_axis
        n = len(t_axis)

        all_vals = list(input_sig) + list(filt_sig)
        y_abs = max((abs(v) for v in all_vals), default=1.0)
        y_max = max(0.5, y_abs * 1.15)
        y_min = -y_max

        def to_xy(idx: int, val: float) -> tuple[float, float]:
            x = left + (idx / max(1, n - 1)) * pw
            y = top + (1.0 - (val - y_min) / (y_max - y_min)) * ph
            return x, y

        # Title & legend
        in_label = "Windowed Input" if show_windowed else "Raw Input"
        canvas.create_text(
            left,
            14,
            anchor="w",
            text=f"TIME DOMAIN  |  N={res.config.num_samples} @ {res.config.sample_rate_hz:.0f} Hz  |  RMS: {res.signal_rms:.3f} -> {res.filtered_rms:.3f}",
            fill="#f8fafc",
            font=("Helvetica", 9, "bold"),
        )
        canvas.create_line(w - 255, 14, w - 235, 14, fill=cls.RAW_COLOR, width=2)
        canvas.create_text(w - 230, 14, anchor="w", text=in_label, fill=cls.RAW_COLOR, font=("Helvetica", 8, "bold"))
        canvas.create_line(w - 125, 14, w - 105, 14, fill=cls.FILTERED_COLOR, width=2)
        canvas.create_text(w - 100, 14, anchor="w", text="IFFT Filtered", fill=cls.FILTERED_COLOR, font=("Helvetica", 8, "bold"))

        # Plot border and grid
        canvas.create_rectangle(left, top, left + pw, top + ph, fill=cls.BG_PLOT, outline=cls.AXIS_COLOR)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = top + frac * ph
            val = y_max - frac * (y_max - y_min)
            col = cls.AXIS_COLOR if frac == 0.5 else cls.GRID_COLOR
            canvas.create_line(left, y, left + pw, y, fill=col, dash=() if frac == 0.5 else (2, 4))
            canvas.create_text(left - 6, y, anchor="e", text=f"{val:+.1f}", fill=cls.TEXT_MUTED, font=("Courier", 8))

        t_end = t_axis[-1] if n > 0 else 1.0
        for step in range(5):
            frac = step / 4.0
            x = left + frac * pw
            canvas.create_line(x, top, x, top + ph, fill=cls.GRID_COLOR, dash=(2, 4))
            canvas.create_text(x, top + ph + 14, text=f"{frac * t_end:.2f}s", fill=cls.TEXT_MUTED, font=("Courier", 8))

        if n < 2:
            return

        # Draw raw/windowed curve then filtered IFFT curve
        raw_pts: List[float] = []
        filt_pts: List[float] = []
        for i in range(n):
            rx, ry = to_xy(i, input_sig[i])
            fx, fy = to_xy(i, filt_sig[i])
            raw_pts.extend((rx, ry))
            filt_pts.extend((fx, fy))

        canvas.create_line(*raw_pts, fill=cls.RAW_COLOR, width=1.6, smooth=False)
        canvas.create_line(*filt_pts, fill=cls.FILTERED_COLOR, width=2.0, smooth=False)

    @classmethod
    def draw_frequency_domain(cls, canvas: tk.Canvas, res: AnalysisResult) -> None:
        """Draw single-sided FFT amplitude spectrum, filter passband shading, and peak labels."""
        canvas.delete("all")
        w = max(520, canvas.winfo_width())
        h = max(210, canvas.winfo_height())

        left, right, top, bottom = 56, 20, 30, 32
        pw = max(10, w - left - right)
        ph = max(10, h - top - bottom)

        freqs = res.freq_axis
        raw_mags = res.raw_magnitudes
        filt_mags = res.filtered_magnitudes
        nyquist = max(1.0, res.config.sample_rate_hz / 2.0)
        max_mag = max(max(raw_mags, default=0.0), max(filt_mags, default=0.0), 0.1) * 1.18

        def fx(freq_hz: float) -> float:
            return left + (min(max(freq_hz, 0.0), nyquist) / nyquist) * pw

        def fy(mag: float) -> float:
            return top + (1.0 - min(max(mag, 0.0), max_mag) / max_mag) * ph

        fcfg = res.config.filter_config
        canvas.create_text(
            left,
            14,
            anchor="w",
            text=f"FREQUENCY DOMAIN (RADIX-2 FFT)  |  Window: {res.config.window_name.title()}  |  Filter: {fcfg.filter_type.upper()}",
            fill="#f8fafc",
            font=("Helvetica", 9, "bold"),
        )
        canvas.create_rectangle(w - 235, 9, w - 223, 19, fill="#0369a1", outline=cls.RAW_COLOR)
        canvas.create_text(w - 218, 14, anchor="w", text="Raw FFT", fill=cls.RAW_COLOR, font=("Helvetica", 8, "bold"))
        canvas.create_rectangle(w - 140, 9, w - 128, 19, fill="#15803d", outline=cls.FILTERED_COLOR)
        canvas.create_text(w - 123, 14, anchor="w", text="Filtered FFT", fill=cls.FILTERED_COLOR, font=("Helvetica", 8, "bold"))

        # Base box
        canvas.create_rectangle(left, top, left + pw, top + ph, fill=cls.BG_PLOT, outline=cls.AXIS_COLOR)

        # Shade passband region when a filter is active
        if fcfg.filter_type == "lowpass":
            canvas.create_rectangle(fx(0.0), top + 1, fx(fcfg.high_cutoff_hz), top + ph - 1, fill=cls.PASSBAND_FILL, outline="")
        elif fcfg.filter_type == "highpass":
            canvas.create_rectangle(fx(fcfg.low_cutoff_hz), top + 1, fx(nyquist), top + ph - 1, fill=cls.PASSBAND_FILL, outline="")
        elif fcfg.filter_type == "bandpass":
            canvas.create_rectangle(fx(fcfg.low_cutoff_hz), top + 1, fx(fcfg.high_cutoff_hz), top + ph - 1, fill=cls.PASSBAND_FILL, outline="")
        elif fcfg.filter_type == "bandstop":
            canvas.create_rectangle(fx(0.0), top + 1, fx(fcfg.low_cutoff_hz), top + ph - 1, fill=cls.PASSBAND_FILL, outline="")
            canvas.create_rectangle(fx(fcfg.high_cutoff_hz), top + 1, fx(nyquist), top + ph - 1, fill=cls.PASSBAND_FILL, outline="")

        # Grid lines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = top + frac * ph
            val = max_mag * (1.0 - frac)
            canvas.create_line(left, y, left + pw, y, fill=cls.GRID_COLOR, dash=(2, 4))
            canvas.create_text(left - 6, y, anchor="e", text=f"{val:.2f}", fill=cls.TEXT_MUTED, font=("Courier", 8))

        for step in range(5):
            freq_tick = (step / 4.0) * nyquist
            x = fx(freq_tick)
            canvas.create_line(x, top, x, top + ph, fill=cls.GRID_COLOR, dash=(2, 4))
            canvas.create_text(x, top + ph + 14, text=f"{freq_tick:.0f} Hz", fill=cls.TEXT_MUTED, font=("Courier", 8))

        # Spectrum stems / bars
        n_bins = len(freqs)
        bar_half = max(1.0, min(4.0, (pw / max(1, n_bins)) * 0.36))
        base_y = top + ph
        for f_hz, r_mag, f_mag in zip(freqs, raw_mags, filt_mags):
            x = fx(f_hz)
            if r_mag > 1e-5:
                canvas.create_rectangle(
                    x - bar_half, fy(r_mag), x + bar_half, base_y, fill="#0369a1", outline=cls.RAW_COLOR
                )
            if f_mag > 1e-5:
                inner = max(0.8, bar_half * 0.6)
                canvas.create_rectangle(
                    x - inner, fy(f_mag), x + inner, base_y, fill="#16a34a", outline=cls.FILTERED_COLOR
                )

        # Draw filter cutoff markers
        cutoffs = []
        if fcfg.filter_type in ("lowpass", "bandpass", "bandstop"):
            cutoffs.append(fcfg.high_cutoff_hz)
        if fcfg.filter_type in ("highpass", "bandpass", "bandstop"):
            cutoffs.append(fcfg.low_cutoff_hz)
        for cf in cutoffs:
            cx = fx(cf)
            canvas.create_line(cx, top, cx, base_y, fill=cls.CUTOFF_COLOR, width=1.8, dash=(4, 3))
            canvas.create_text(
                cx + 4,
                top + 10,
                anchor="nw",
                text=f"{cf:.1f}Hz",
                fill=cls.CUTOFF_COLOR,
                font=("Courier", 8, "bold"),
            )

        # Annotate top 3 dominant peaks
        for idx, peak in enumerate(res.dominant_peaks[:3]):
            px = fx(peak.frequency_hz)
            py = fy(peak.magnitude)
            canvas.create_oval(px - 3, py - 3, px + 3, py + 3, fill=cls.CUTOFF_COLOR, outline="#020617")
            label_y = max(top + 12, py - 11 - (idx % 2) * 10)
            canvas.create_text(
                px,
                label_y,
                text=f"{peak.frequency_hz:.1f}Hz",
                fill=cls.CUTOFF_COLOR,
                font=("Courier", 8, "bold"),
            )
