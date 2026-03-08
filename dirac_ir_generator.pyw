import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import soundfile as sf
import os
import sys

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LENGTHS = {
    "256": 256,     "512": 512,     "1k": 1024,    "2k": 2048,
    "4k":  4096,    "8k": 8192,     "16k": 16384,  "32k": 32768,
    "64k": 65536,   "128k": 131072, "256k": 262144, "512k": 524288,
}

SAMPLE_RATES = {
    "44,1k": 44100, "48k": 48000,   "88,2k": 88200, "96k":   96000,
    "176,4k": 176400, "192k": 192000, "352,8k": 352800, "384k": 384000,
}

SUBTYPES = {
    "16-bit PCM": "PCM_16", "24-bit PCM": "PCM_24",
    "32-bit PCM": "PCM_32", "32-bit Float": "FLOAT",
}

CHANNELS = {"Mono": 1, "Stereo": 2}

# ---------------------------------------------------------------------------
# Layout / theme
# ---------------------------------------------------------------------------

PAD_OUTER = 14
PAD_INNER = 8
PAD_ROW   = 6
PAD_RADIO = 10

BG        = "#16161d"
BG2       = "#1e1e27"
BG3       = "#272733"
BORDER    = "#36364a"
FG        = "#e0e0f0"
FG_DIM    = "#8080a8"
ACCENT    = "#5a8ef5"
ACCENT2   = "#3a6cd0"
ACCENT_LT = "#7aaeff"

FONT     = ("Consolas", 10)
FONT_SM  = ("Consolas", 9)
FONT_HDR = ("Consolas", 8, "bold")

# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------

def generate_ir_data(length, channels, start, gain_db):
    ir = np.zeros((length, channels), dtype=np.float32)
    ir[start, :] = 10 ** (gain_db / 20)
    return ir

def samples_to_ms(samples, sr):
    return samples / sr * 1000

def tool_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Custom spinbox
# ---------------------------------------------------------------------------

class DarkSpinbox(tk.Frame):
    """Entry + stacked ▲/▼ buttons on the right."""

    def __init__(self, parent, from_, to, increment=0.1, initial=0.0,
                 integer=False, show_sign=False, on_change=None, width=10, **kw):
        super().__init__(parent, bg=BG2,
                         highlightbackground=BORDER, highlightthickness=1, **kw)
        self._integer   = integer
        self._show_sign = show_sign
        self._from      = float(from_)
        self._to        = float(to)
        self._increment = float(increment)
        self._value     = float(initial)
        self._on_change = on_change

        self._entry = tk.Entry(
            self, width=width, bg=BG2, fg=FG, insertbackground=FG,
            relief="flat", bd=0, font=FONT, justify="center")
        self._entry.insert(0, self._fmt(self._value))
        self._entry.pack(side="left", padx=(4, 0), pady=2)

        for event, handler in (
            ("<FocusIn>",  self._on_focus_in),
            ("<FocusOut>", self._on_commit),
            ("<Return>",   self._on_commit),
            ("<Up>",       lambda _: self._step(+1)),
            ("<Down>",     lambda _: self._step(-1)),
        ):
            self._entry.bind(event, handler)

        btn_col = tk.Frame(self, bg=BG2)
        btn_col.pack(side="left", padx=(2, 2))
        btn_kw = dict(bg=BG3, fg=FG_DIM, relief="flat", bd=0,
                      activebackground=BORDER, activeforeground=FG,
                      font=("Consolas", 6), width=2, height=1, cursor="hand2")
        tk.Button(btn_col, text="▲", command=lambda: self._step(+1), **btn_kw).pack(side="top",    pady=(2, 0))
        tk.Button(btn_col, text="▼", command=lambda: self._step(-1), **btn_kw).pack(side="bottom", pady=(0, 2))

    def _fmt(self, v):
        if self._integer:
            return str(int(round(v)))
        if self._show_sign:
            return f"+ {v:.1f}" if v > 0 else (f"- {abs(v):.1f}" if v < 0 else f"  {v:.1f}")
        return f"{v:.1f}"

    def _plain(self, v):
        """Plain editable string — no decorative sign spacing."""
        return str(int(round(v))) if self._integer else f"{v:.1f}"

    def _parse_entry(self):
        try:
            raw = self._entry.get().strip().replace("+ ", "").replace("- ", "-")
            return float(raw)
        except (ValueError, AttributeError):
            return self._value

    def _set_value(self, v):
        self._value = max(self._from, min(self._to, v))
        self._entry.delete(0, "end")
        self._entry.insert(0, self._fmt(self._value))
        if self._on_change:
            self._on_change()

    def _on_focus_in(self, _=None):
        # Show a plain, sign-free value for easy editing
        self._entry.delete(0, "end")
        self._entry.insert(0, self._plain(self._value))
        self._entry.select_range(0, "end")

    def _on_commit(self, _=None):
        self._set_value(self._parse_entry())

    def _step(self, direction):
        self._set_value(self._value + direction * self._increment)

    def get(self):
        self._on_commit()
        return int(round(self._value)) if self._integer else self._value

# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

class IRGeneratorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Dirac IR Generator")
        self.resizable(False, False)
        self.configure(bg=BG)
        self._apply_theme()
        self._init_vars()
        self._build_ui()

    def _apply_theme(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".",
            background=BG, foreground=FG, font=FONT,
            bordercolor=BORDER, darkcolor=BG, lightcolor=BG2,
            fieldbackground=BG2, selectbackground=ACCENT, selectforeground=FG)
        s.configure("TLabelframe",
            background=BG, bordercolor=BORDER, relief="flat", padding=6)
        s.configure("TLabelframe.Label",
            background=BG, foreground=ACCENT, font=FONT_HDR, padding=(6, 0))
        s.configure("TCombobox",
            fieldbackground=BG2, background=BG2, foreground=FG,
            arrowcolor=FG_DIM, bordercolor=BORDER, relief="flat", padding=4,
            justify="center")
        s.map("TCombobox",
            fieldbackground=[("readonly", BG2)],
            foreground=[("readonly", FG)],
            selectbackground=[("readonly", BG2)],
            selectforeground=[("readonly", FG)])
        self.option_add("*TCombobox*Listbox.justify",         "center")
        self.option_add("*TCombobox*Listbox.background",      BG2)
        self.option_add("*TCombobox*Listbox.foreground",      FG)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.selectForeground", FG)

    def _init_vars(self):
        self.sr_var      = tk.StringVar(value="48k")
        self.ch_var      = tk.StringVar(value="Stereo")
        self.bit_var     = tk.StringVar(value="32-bit Float")
        self.length_var  = tk.StringVar(value="64k")
        self.summary_var = tk.StringVar()
        self._last_dir   = tool_dir()

        for var in (self.sr_var, self.ch_var, self.bit_var, self.length_var):
            var.trace_add("write", self._refresh_summary)

    def _build_ui(self):
        tk.Label(self, text="Dirac IR Generator", bg=BG, fg=FG,
                 font=("Consolas", 12, "bold"), anchor="center"
                 ).pack(fill="x", padx=PAD_OUTER, pady=10)
        self._separator()

        body = tk.Frame(self, bg=BG)
        body.pack(fill="x", padx=PAD_OUTER, pady=PAD_ROW)

        self._combo_row(body, "Sample Rate (Hz) :", SAMPLE_RATES, self.sr_var)
        self._radio_row(body, "Channels :",         list(CHANNELS.keys()), self.ch_var)
        self._combo_row(body, "Bit Depth :",        SUBTYPES,              self.bit_var)
        self._combo_row(body, "Sample Count :",     LENGTHS,               self.length_var)

        tk.Label(body, textvariable=self.summary_var, bg=BG, fg=ACCENT_LT,
                 font=("Consolas", 8), anchor="e", justify="right"
                 ).pack(fill="x", padx=PAD_INNER, pady=(0, PAD_ROW))

        self.start_spin = self._spin_row(body, "Sample Index :",
                                         from_=0, to=524288, increment=1, initial=0, integer=True)
        self.gain_spin  = self._spin_row(body, "Gain (dB) :",
                                         from_=-24.0, to=24.0, increment=0.1, initial=0.0, show_sign=True)

        self._separator()

        self._gen_btn = tk.Button(self, text="Save IR", command=self._generate,
                  bg=ACCENT, fg="#ffffff", activebackground=ACCENT2,
                  activeforeground="#ffffff", relief="flat", bd=0,
                  font=("Consolas", 11, "bold"), pady=11,
                  cursor="hand2")
        self._gen_btn.pack(fill="x", padx=PAD_OUTER, pady=10)

        self._refresh_summary()

    # ── widget helpers ────────────────────────────────────────────────────────

    def _separator(self):
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=PAD_OUTER)

    def _labeled_row(self, parent, label):
        row = tk.Frame(parent, bg=BG)
        row.pack(fill="x", padx=PAD_INNER, pady=PAD_ROW)
        tk.Label(row, text=label, bg=BG, fg=FG_DIM, font=FONT_SM, anchor="w").pack(side="left")
        return row

    def _combo_row(self, parent, label, options, var):
        row = self._labeled_row(parent, label)
        ttk.Combobox(row, textvariable=var, values=list(options.keys()),
                     state="readonly", width=16, justify="center",
                     height=len(options)).pack(side="right")

    def _radio_row(self, parent, label, values, var):
        row   = self._labeled_row(parent, label)
        frame = tk.Frame(row, bg=BG)
        frame.pack(side="right")
        for val in values:
            tk.Radiobutton(
                frame, text=val, variable=var, value=val,
                bg=BG, fg=FG, font=FONT_SM, selectcolor=BG2,
                activebackground=BG, activeforeground=FG,
                indicatoron=True, relief="flat", bd=0,
                cursor="hand2", highlightthickness=0,
            ).pack(side="left", padx=(0, PAD_RADIO))

    def _spin_row(self, parent, label, **spin_kw):
        row  = self._labeled_row(parent, label)
        spin = DarkSpinbox(row, on_change=self._refresh_summary, **spin_kw)
        spin.pack(side="right")
        return spin

    # ── actions ───────────────────────────────────────────────────────────────

    def _refresh_summary(self, *_):
        sr = SAMPLE_RATES[self.sr_var.get()]
        n  = LENGTHS[self.length_var.get()]
        self.summary_var.set(f"{n} samples ({samples_to_ms(n, sr):.1f} ms) @ {sr:,} Hz")

    def _confirm_generate(self):
        # Disable button and fade from green → accent over ~0.9s
        self._gen_btn.config(text="✓ Saved", state="disabled")

        start_rgb = (0x2e, 0xa8, 0x5c)
        end_rgb   = (0x5a, 0x8e, 0xf5)  # ACCENT
        steps, delay = 30, 30

        def step(i):
            t = i / steps
            r, g, b = (int(s + (e - s) * t) for s, e in zip(start_rgb, end_rgb))
            col = f"#{r:02x}{g:02x}{b:02x}"
            self._gen_btn.config(bg=col, activebackground=col)
            if i < steps:
                self.after(delay, lambda: step(i + 1))
            else:
                self._gen_btn.config(text="Save IR", activebackground=ACCENT2, state="normal")

        step(0)

    def _generate(self):
        try:
            sr       = SAMPLE_RATES[self.sr_var.get()]
            length   = LENGTHS[self.length_var.get()]
            channels = CHANNELS[self.ch_var.get()]
            subtype  = SUBTYPES[self.bit_var.get()]
            start    = self.start_spin.get()
            gain_db  = self.gain_spin.get()

            if not (0 <= start < length):
                raise ValueError(f"Impulse start must be 0 – {length - 1}.")

            filename = filedialog.asksaveasfilename(
                initialfile="dirac_ir.wav",
                initialdir=self._last_dir,
                defaultextension=".wav", filetypes=[("WAV files", "*.wav")])
            if not filename:
                return  # user cancelled

            self._last_dir = os.path.dirname(filename)
            sf.write(filename, generate_ir_data(length, channels, start, gain_db), sr, subtype)
            self._confirm_generate()
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

# ---------------------------------------------------------------------------

if __name__ == "__main__":
    IRGeneratorApp().mainloop()
