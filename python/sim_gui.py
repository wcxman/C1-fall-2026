"""
Simple GUI for the SIM workflow: device checks, pattern generation, capture,
reconstruction, calibration, and an end-to-end run.

    python python/sim_gui.py

Every step runs the existing command-line scripts in a separate process, so a
hardware or driver failure cannot freeze or crash the window. Only one step
runs at a time. Output appears in the log pane and is also appended to
captures/gui_log.txt. Settings are remembered in gui_settings.json.
"""
import glob
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(FILE_DIR, ".."))
PATTERN_ROOT = os.path.join(REPO_DIR, "patterns")
CAPTURE_ROOT = os.path.join(REPO_DIR, "captures")
SETTINGS_FILE = os.path.join(REPO_DIR, "gui_settings.json")
LOG_FILE = os.path.join(CAPTURE_ROOT, "gui_log.txt")
STOP_FILE = os.path.join(tempfile.gettempdir(), f"sim_gui_stop_{os.getpid()}")
STOP_GRACE_MS = 8000          # how long a hardware step gets to stop cleanly before it is killed

DEFAULTS = {
    "patterns": os.path.join("patterns", "period_6dmd_3ph"), "capture": "",
    "exposure": "16667", "led": "70", "settle": "500",
    "period": "6", "units": "DMD mirrors", "angles": "30 150 270", "phases": "3",
    "fixed_angles": True, "dark": False, "rgb24": False,
    "index": "0", "single_led_off": False, "cycle_delay": "1.0", "contrast_angle": "1", "contrast_repeat": True,
    "no_dark": False, "show_window": False,
    "cutoff": "", "wiener": "", "upsample": "auto", "no_refine": False,
    "method": "original (default)", "attenuation": "0.99", "attenuation_width": "0.15",
    "normalize": True,
    "e2e_capture": True, "e2e_recon": True, "e2e_fit": False,
}


METHODS = ["original (default)", "standard (less honeycomb)"]


class StepError(Exception):
    """A step could not be started (bad input); shown to the user, nothing is run."""


class Cancelled(StepError):
    """The user declined a confirmation; nothing is run and no error is shown."""


def script(name):
    return os.path.join(FILE_DIR, name)


class App:
    def __init__(self, root):
        self.root = root
        root.title("SIM control")
        root.minsize(980, 680)
        self.q = queue.Queue()
        self.proc = None
        self.steps = []
        self.step_is_hw = False
        self.buttons = []
        self.preview_img = None
        self.v = {}
        saved = self._load_settings()
        if saved.get("method") not in METHODS:   # older settings files: back to the default method
            saved.pop("method", None)
        for k, d in DEFAULTS.items():
            val = saved.get(k, d)
            self.v[k] = tk.BooleanVar(value=bool(val)) if isinstance(d, bool) else tk.StringVar(value=str(val))
        if not self.v["capture"].get():
            self.v["capture"].set(self._latest_capture())
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        top = ttk.LabelFrame(self.root, text="Shared settings", padding=8)
        top.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Label(top, text="Pattern set (flashed on DMD)").grid(row=0, column=0, sticky="w")
        self.cb_pat = ttk.Combobox(top, textvariable=self.v["patterns"], width=60,
                                   postcommand=lambda: self.cb_pat.configure(values=self._pattern_dirs()))
        self.cb_pat.grid(row=0, column=1, columnspan=5, sticky="we", padx=4)
        ttk.Button(top, text="Browse...", command=lambda: self._browse("patterns", PATTERN_ROOT)).grid(row=0, column=6)
        ttk.Label(top, text="Capture folder").grid(row=1, column=0, sticky="w")
        self.cb_cap = ttk.Combobox(top, textvariable=self.v["capture"], width=60,
                                   postcommand=lambda: self.cb_cap.configure(values=self._capture_dirs()))
        self.cb_cap.grid(row=1, column=1, columnspan=5, sticky="we", padx=4, pady=3)
        ttk.Button(top, text="Browse...", command=lambda: self._browse("capture", CAPTURE_ROOT)).grid(row=1, column=6)
        ttk.Button(top, text="Open", command=self.open_capture).grid(row=1, column=7, padx=(4, 0))
        for i, (key, label) in enumerate((("exposure", "Exposure (us)"), ("led", "Green LED (0-255)"),
                                          ("settle", "Settle (ms)"))):
            ttk.Label(top, text=label).grid(row=2, column=2 * i, sticky="w", pady=(4, 0))
            ttk.Entry(top, textvariable=self.v[key], width=10).grid(row=2, column=2 * i + 1, sticky="w", padx=4, pady=(4, 0))
        ttk.Label(top, text="16667 us = one DMD frame (least flicker)", foreground="gray30").grid(
            row=2, column=6, columnspan=2, sticky="w")
        top.columnconfigure(1, weight=1)

        mid = ttk.Frame(self.root)
        mid.pack(fill="both", expand=True, padx=8)
        nb = ttk.Notebook(mid)
        nb.pack(side="left", fill="both", expand=True)
        self._tab_full(nb)
        self._tab_devices(nb)
        self._tab_patterns(nb)
        self._tab_capture(nb)
        self._tab_reconstruct(nb)
        self._tab_calibrate(nb)

        pv = ttk.LabelFrame(mid, text="Preview", padding=6)
        pv.pack(side="left", fill="both", padx=(8, 0))
        row = ttk.Frame(pv)
        row.pack(fill="x")
        self.cb_prev = ttk.Combobox(row, state="readonly", width=42, postcommand=self._fill_preview_list)
        self.cb_prev.pack(side="left", fill="x", expand=True)
        self.cb_prev.bind("<<ComboboxSelected>>", lambda e: self.show_preview(self.cb_prev.get()))
        self.preview = ttk.Label(pv, text="No image yet", anchor="center", width=60)
        self.preview.pack(fill="both", expand=True, pady=(6, 0))

        bottom = ttk.Frame(self.root)
        bottom.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        bar = ttk.Frame(bottom)
        bar.pack(fill="x")
        self.status = ttk.Label(bar, text="Idle", font=("Segoe UI", 10, "bold"))
        self.status.pack(side="left")
        self.stop_btn = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right")
        ttk.Button(bar, text="Clear log", command=lambda: self.log.delete("1.0", "end")).pack(side="right", padx=4)
        self.log = tk.Text(bottom, height=14, wrap="word", font=("Consolas", 9))
        sb = ttk.Scrollbar(bottom, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        self.log.tag_configure("head", foreground="#0b5d63", font=("Consolas", 9, "bold"))
        self.log.tag_configure("bad", foreground="#b0402c")

    def _tab(self, nb, title, intro):
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text=title)
        ttk.Label(f, text=intro, wraplength=560, justify="left").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))
        return f

    def _btn(self, parent, text, cmd, row, col=0, colspan=1):
        b = ttk.Button(parent, text=text, command=cmd)
        b.grid(row=row, column=col, columnspan=colspan, sticky="we", pady=3, padx=(0, 6))
        self.buttons.append(b)
        return b

    def _field(self, parent, row, label, key, width=12, hint=""):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=self.v[key], width=width).grid(row=row, column=1, sticky="w", padx=4)
        if hint:
            ttk.Label(parent, text=hint, foreground="gray30").grid(row=row, column=2, sticky="w")

    def _tab_full(self, nb):
        f = self._tab(nb, "End to end", "Runs the selected steps in order, using the shared settings above. "
                      "The pattern set must be the one flashed on the DMD (flash image i = file i).")
        ttk.Checkbutton(f, text="1. Capture the SIM pattern set", variable=self.v["e2e_capture"]).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(f, text="2. Reconstruct (settings from the Reconstruct tab)", variable=self.v["e2e_recon"]).grid(row=2, column=0, sticky="w")
        ttk.Checkbutton(f, text="3. Check calibration (report only; recalibrate in the Calibrate tab)",
                        variable=self.v["e2e_fit"]).grid(row=3, column=0, sticky="w")
        self._btn(f, "Run end to end", self.run_full, 4).grid(pady=(12, 3))

    def _tab_devices(self, nb):
        f = self._tab(nb, "Devices", "Close ThorCam and the TI LightCrafter GUI first; only one program can use each device.")
        self._btn(f, "Check camera and DMD", lambda: self.run([self.step_check()]), 1, 0, 2)
        self._field(f, 2, "Flash image index", "index", 6)
        self._btn(f, "Show this image on the DMD", lambda: self.run([self.step_show()]), 3, 0, 2)
        self._btn(f, "Capture one frame of this image", lambda: self.run([self.step_single()]), 4, 0, 2)
        ttk.Checkbutton(f, text="with the LEDs switched off (dark frame)",
                        variable=self.v["single_led_off"]).grid(row=4, column=2, sticky="w")
        self._field(f, 5, "Seconds per image", "cycle_delay", 6)
        self._btn(f, "Step through every image in the pattern set", lambda: self.run([self.step_cycle()]), 6, 0, 2)
        ttk.Separator(f).grid(row=7, column=0, columnspan=3, sticky="we", pady=10)
        ttk.Label(f, text="Focusing: shows the fringe contrast at one angle. Adjust the focus of the DMD image "
                          "for the highest modulation. Compare readings with each other; the absolute value "
                          "depends on the sample.", wraplength=560, justify="left").grid(row=8, column=0, columnspan=3, sticky="w")
        self._field(f, 9, "Angle (1 = first)", "contrast_angle", 6)
        ttk.Checkbutton(f, text="Keep measuring until Stop", variable=self.v["contrast_repeat"]).grid(row=10, column=0, columnspan=2, sticky="w")
        self._btn(f, "Measure fringe contrast", lambda: self.run([self.step_contrast()]), 11, 0, 2)

    def _tab_patterns(self, nb):
        f = self._tab(nb, "Patterns", "Generates BMPs and manifest.json in patterns/. After generating, flash the BMPs "
                      "in filename order with the TI GUI (unless the bitmaps are unchanged).")
        self._field(f, 1, "Period", "period", 8, "bar width = period / 2")
        ttk.Label(f, text="Period units").grid(row=2, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.v["units"], state="readonly", width=14,
                     values=["DMD mirrors", "camera pixels"]).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(f, text="DMD mirrors: bitmaps don't change on recalibration", foreground="gray30").grid(row=2, column=2, sticky="w")
        self._field(f, 3, "Angles (deg)", "angles", 16)
        self._field(f, 4, "Phases", "phases", 6)
        ttk.Checkbutton(f, text="Keep angles exactly as given (--fixed-angles)", variable=self.v["fixed_angles"]).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(f, text="Add an all-mirrors-off image (not needed: dark frames are taken with the LED off)",
                        variable=self.v["dark"]).grid(row=6, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(f, text="24-bit BMPs (if the TI tool rejects 8-bit)", variable=self.v["rgb24"]).grid(row=7, column=0, columnspan=3, sticky="w")
        self._btn(f, "Generate pattern set", lambda: self.run([self.step_patterns()]), 8, 0, 2)

    def _tab_capture(self, nb):
        f = self._tab(nb, "Capture", "Shows each pattern of the set on the DMD and captures one frame per pattern "
                      "into a new captures/sim_<timestamp> folder. No reconstruction.")
        ttk.Checkbutton(f, text="Skip the dark frame (taken with the LED off)", variable=self.v["no_dark"]).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(f, text="Show each frame in a window while capturing", variable=self.v["show_window"]).grid(row=2, column=0, sticky="w")
        self._btn(f, "Capture SIM pattern set", lambda: self.run([self.step_capture()]), 3)

    def _tab_reconstruct(self, nb):
        f = self._tab(nb, "Reconstruct", "Reconstructs the selected capture folder (no hardware needed). "
                      "Results go to <capture folder>/reconstruction.")
        ttk.Label(f, text="Method").grid(row=1, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.v["method"], state="readonly", width=26,
                     values=METHODS).grid(row=1, column=1, columnspan=2, sticky="w", padx=4)
        ttk.Label(f, text="Original is the default method. Standard (optional) weights each angle by its "
                          "fringe contrast and suppresses honeycomb artifacts, using the three settings below.",
                  foreground="gray30", wraplength=560, justify="left").grid(row=2, column=0, columnspan=3, sticky="w")
        self._field(f, 3, "OTF cutoff (cycles/px)", "cutoff", 8, "blank = fit from the data")
        self._field(f, 4, "Wiener parameter", "wiener", 8, "blank = default (0.1 original, 0.01 standard); raise if noisy")
        self._field(f, 5, "Honeycomb suppression", "attenuation", 8, "0-1, 0 = off (standard method only)")
        self._field(f, 6, "Suppression width", "attenuation_width", 8, "fraction of the cutoff")
        ttk.Checkbutton(f, text="Equalise frame brightness within each angle (standard method only)",
                        variable=self.v["normalize"]).grid(row=7, column=0, columnspan=3, sticky="w")
        ttk.Label(f, text="Upsample").grid(row=8, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.v["upsample"], state="readonly", width=6,
                     values=["auto", "1", "2"]).grid(row=8, column=1, sticky="w", padx=4)
        ttk.Checkbutton(f, text="Use manifest fringe vectors as-is (don't refine k)", variable=self.v["no_refine"]).grid(row=9, column=0, columnspan=3, sticky="w")
        self._btn(f, "Reconstruct capture folder", lambda: self.run([self.step_recon()]), 10)

    def _tab_calibrate(self, nb):
        f = self._tab(nb, "Calibrate", "Recalibrate after moving or refocusing any optics. It captures the "
                      "selected pattern set, finds the fringes (no matter how much the magnification changed), "
                      "fits the calibration, checks it, and writes it into python/sim_patterns.py and the "
                      "pattern set's manifest, keeping backups. The bitmaps are not changed, so the DMD does "
                      "not need to be flashed again. If a check fails, nothing is changed and the log says why. "
                      "Each camera frame appears in the preview pane as it is captured (saturated pixels in red).")
        self._btn(f, "Recalibrate now (capture, fit, apply)", lambda: self.recalibrate(capture=True), 1)
        self._btn(f, "Recalibrate from the selected capture folder", lambda: self.recalibrate(capture=False), 2)
        self._btn(f, "Check calibration only (changes nothing)", lambda: self.run([self.step_recal(False, True)]), 3)

    # ------------------------------------------------------------------ inputs
    def _num(self, key, label, kind=int, lo=None, hi=None, blank_ok=False):
        s = self.v[key].get().strip()
        if blank_ok and not s:
            return None
        try:
            x = kind(s)
        except ValueError:
            raise StepError(f"{label} must be a {'whole number' if kind is int else 'number'} (got '{s}').")
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            raise StepError(f"{label} must be between {lo} and {hi} (got {s}).")
        return x

    def _hw_args(self):
        return ["--exposure-us", str(self._num("exposure", "Exposure", int, 10, 2_000_000)),
                "--led-green", str(self._num("led", "Green LED", int, 0, 255)),
                "--settle-ms", str(self._num("settle", "Settle time", int, 0, 10_000))]

    def _path(self, key):
        p = self.v[key].get().strip()
        return p if os.path.isabs(p) else os.path.join(REPO_DIR, p)

    def _pattern_dir(self):
        d = self._path("patterns")
        if not os.path.isfile(os.path.join(d, "manifest.json")):
            raise StepError(f"No manifest.json in the pattern set folder:\n{d}\nGenerate or select a pattern set.")
        return d

    def _capture_dir(self, need_recon=False):
        d = self._path("capture")
        if not self.v["capture"].get().strip() or not os.path.isfile(os.path.join(d, "manifest.json")):
            raise StepError(f"Not a capture folder (no manifest.json):\n{d}\nCapture first or select a folder.")
        if need_recon and not os.path.isfile(os.path.join(d, "reconstruction", "reconstruction_params.json")):
            raise StepError("This capture has not been reconstructed yet. Reconstruct it first.")
        return d

    # ------------------------------------------------------------------ steps
    # A step is (title, argv_builder, uses_hardware). The builder runs just before
    # the step starts, so later steps see results (e.g. the new capture folder).
    def step_check(self):
        return ("Device check", lambda: [script("hw_tools.py"), "check"], True)

    def step_show(self):
        return ("Show image", lambda: [script("hw_tools.py"), "show", str(self._num("index", "Image index", int, 0, 400)),
                                       "--led-green", str(self._num("led", "Green LED", int, 0, 255))], True)

    def step_single(self):
        return ("Single capture", lambda: [script("hw_tools.py"), "capture",
                                           "--index", str(self._num("index", "Image index", int, 0, 400))]
                + self._hw_args() + (["--led-off"] if self.v["single_led_off"].get() else []), True)

    def step_cycle(self):
        def argv():
            with open(os.path.join(self._pattern_dir(), "manifest.json")) as f:
                n = len(json.load(f)["patterns"])
            return [script("hw_tools.py"), "cycle", "--count", str(n),
                    "--delay", str(self._num("cycle_delay", "Seconds per image", float, 0.05, 30)),
                    "--led-green", str(self._num("led", "Green LED", int, 0, 255))]
        return ("Step through patterns", argv, True)

    def step_patterns(self):
        def argv():
            period = self._num("period", "Period", float, 2, 500)
            phases = self._num("phases", "Phases", int, 3, 12)
            try:
                angles = [str(float(a)) for a in self.v["angles"].get().replace(",", " ").split()]
            except ValueError:
                raise StepError("Angles must be numbers separated by spaces, e.g. 30 150 270.")
            if not angles:
                raise StepError("Enter at least one angle.")
            dmd = self.v["units"].get() == "DMD mirrors"
            out = os.path.join(PATTERN_ROOT, f"period_{period:g}{'dmd' if dmd else 'cam'}_{phases}ph")
            if os.path.isdir(out) and not messagebox.askyesno(
                    "Overwrite pattern set?",
                    f"{os.path.relpath(out, REPO_DIR)} already exists and will be overwritten.\n\n"
                    "If it is flashed on the DMD and the bitmaps change, you will need to flash it "
                    "again. (Sets in DMD mirrors with fixed angles keep the same bitmaps.)\n\nContinue?"):
                raise Cancelled
            a = [script("sim_patterns.py"), "--period", f"{period:g}", "--phases", str(phases), "--angles", *angles]
            a += ["--dmd-units"] if dmd else []
            a += ["--fixed-angles"] if self.v["fixed_angles"].get() else []
            a += ["--dark"] if self.v["dark"].get() else []
            a += ["--rgb24"] if self.v["rgb24"].get() else []
            return a
        return ("Generate patterns", argv, False)

    def step_capture(self):
        def argv():
            a = [script("sim_run.py"), "--patterns", self._pattern_dir(), "--no-reconstruct"] + self._hw_args()
            a += ["--no-dark"] if self.v["no_dark"].get() else []
            a += [] if self.v["show_window"].get() else ["--no-show"]
            return a
        return ("Capture SIM set", argv, True)

    def step_recon(self):
        def argv():
            a = [script("sim_reconstruct.py"), self._capture_dir()]
            cutoff = self._num("cutoff", "OTF cutoff", float, 0.01, 0.5, blank_ok=True)
            a += ["--cutoff", str(cutoff)] if cutoff is not None else []
            wiener = self._num("wiener", "Wiener parameter", float, 0.0001, 10, blank_ok=True)
            a += ["--wiener", str(wiener)] if wiener is not None else []
            a += ["--upsample", self.v["upsample"].get() or "auto"]
            a += ["--no-refine-k"] if self.v["no_refine"].get() else []
            if self.v["method"].get().startswith("standard"):
                a += ["--weighting", "modulation",
                      "--attenuation", str(self._num("attenuation", "Honeycomb suppression", float, 0, 1)),
                      "--attenuation-width", str(self._num("attenuation_width", "Suppression width", float, 0.01, 1))]
                a += ["--normalize"] if self.v["normalize"].get() else []
            return a
        return ("Reconstruct", argv, False)

    def step_contrast(self):
        def argv():
            a = [script("hw_tools.py"), "contrast", "--patterns", self._pattern_dir(),
                 "--angle", str(self._num("contrast_angle", "Angle", int, 1, 12))] + self._hw_args()
            return a + (["--repeat"] if self.v["contrast_repeat"].get() else [])
        return ("Fringe contrast", argv, True)

    def step_recal(self, capture, dry_run):
        def argv():
            a = [script("recalibrate.py"), "--patterns", self._pattern_dir()] + self._hw_args()
            a += [] if capture else ["--capture-dir", self._capture_dir()]
            return a + (["--dry-run"] if dry_run else [])
        return ("Recalibrate" + (" (check only)" if dry_run else ""), argv, capture)

    def run_full(self):
        steps = []
        if self.v["e2e_capture"].get():
            steps.append(self.step_capture())
        if self.v["e2e_recon"].get():
            steps.append(self.step_recon())
        if self.v["e2e_fit"].get():
            steps.append(self.step_recal(False, True))
        if not steps:
            messagebox.showinfo("Nothing to run", "Tick at least one step.")
            return
        self.run(steps)

    def recalibrate(self, capture):
        src = "capture the selected pattern set now" if capture else "use the selected capture folder"
        if messagebox.askyesno("Recalibrate?",
                               f"This will {src}, fit a new calibration and, if every check passes, write it "
                               "into python/sim_patterns.py and the pattern set's manifest.json.\n\n"
                               "Backups are kept (sim_patterns.py.bak and a dated manifest copy). "
                               "The bitmaps are not changed.\n\nContinue?"):
            self.run([self.step_recal(capture, False)])

    # ------------------------------------------------------------------ running
    def run(self, steps):
        if self.proc is not None:
            messagebox.showwarning("Busy", "A step is already running. Wait for it or press Stop.")
            return
        self._save_settings()
        self.steps = list(steps)
        self._start_next()

    def _start_next(self):
        if not self.steps:
            self._set_busy(False, "Idle")
            return
        title, build, hw = self.steps.pop(0)
        try:
            argv = [sys.executable, "-u"] + build()
        except Cancelled:
            self.steps = []
            self._set_busy(False, "Idle")
            return
        except StepError as e:
            self.steps = []
            self._set_busy(False, "Idle")
            messagebox.showerror(title, str(e))
            return
        except Exception as e:
            self.steps = []
            self._set_busy(False, "Idle")
            messagebox.showerror(title, f"Could not start: {e}")
            return
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)
        self.step_is_hw = hw
        self._write(f"\n=== {title}  ({datetime.now().strftime('%H:%M:%S')})\n", "head")
        self._write("$ " + " ".join(f'"{a}"' if " " in a else a for a in argv[2:]) + "\n", "head")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", SIM_STOP_FILE=STOP_FILE)
        try:
            self.proc = subprocess.Popen(
                argv, cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            self.proc = None
            self.steps = []
            self._write(f"Could not start: {e}\n", "bad")
            self._set_busy(False, "Failed")
            return
        self._set_busy(True, f"Running: {title}")
        threading.Thread(target=self._reader, args=(self.proc, title), daemon=True).start()

    def _reader(self, proc, title):
        for line in proc.stdout:
            self.q.put(("line", line))
        self.q.put(("done", (proc, title, proc.wait())))

    def _poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == "line":
                    self._handle_line(data)
                else:
                    self._finished(*data)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle_line(self, line):
        bad = any(w in line for w in ("WARNING", "FAIL", "Error", "Traceback", "NOT applied"))
        self._write(line, "bad" if bad else None)
        m = re.match(r"Saved captures to (.+)$", line.strip())
        if m:
            self.v["capture"].set(os.path.relpath(m.group(1), REPO_DIR))
        m = re.search(r"manifest\.json to (.+)$", line.strip())
        if m:
            self.v["patterns"].set(os.path.relpath(m.group(1), REPO_DIR))
        m = re.match(r"PREVIEW: (.+)$", line.strip())
        if m:
            self.show_preview(m.group(1))
        m = re.match(r"Saved reconstruction to (.+)$", line.strip())
        if m:
            self.show_preview(os.path.join(m.group(1), "comparison_widefield_vs_sim.png"))

    def _finished(self, proc, title, rc):
        if proc is not self.proc:
            return
        self.proc = None
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)
        if rc == 0:
            self._write(f"--- {title}: done\n", "head")
            self._start_next()
        else:
            msg = "stopped" if rc == 2 else f"FAILED (exit code {rc})"
            self._write(f"--- {title}: {msg}\n", "bad")
            if self.steps:
                self._write(f"Skipped the remaining {len(self.steps)} step(s).\n", "bad")
            self.steps = []
            self._set_busy(False, "Stopped" if rc == 2 else f"Failed: {title}")

    def stop(self):
        proc = self.proc
        if proc is None:
            return
        self.steps = []
        if self.step_is_hw:
            open(STOP_FILE, "w").close()
            self._write("Stop requested; finishing the current frame and releasing the devices...\n", "bad")
            self.root.after(STOP_GRACE_MS, lambda: self._kill_if_running(proc))
        else:
            self._kill_if_running(proc)

    def _kill_if_running(self, proc):
        if proc.poll() is None:
            proc.kill()
            self._write("Process killed. If a device stops responding, unplug and replug it.\n", "bad")

    def _set_busy(self, busy, text):
        self.status.configure(text=text)
        for b in self.buttons:
            b.configure(state="disabled" if busy else "normal")
        self.stop_btn.configure(state="normal" if busy else "disabled")

    def _write(self, text, tag=None):
        self.log.insert("end", text, tag)
        self.log.see("end")
        try:
            os.makedirs(CAPTURE_ROOT, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass

    # ------------------------------------------------------------------ preview
    def _fill_preview_list(self):
        files = []
        try:
            d = self._path("capture")
            files += sorted(glob.glob(os.path.join(d, "reconstruction", "*.png")))
        except Exception:
            pass
        files += sorted(glob.glob(os.path.join(CAPTURE_ROOT, "single", "*.png")), reverse=True)[:10]
        self.cb_prev.configure(values=files)

    def show_preview(self, path):
        if not os.path.isfile(path):
            return
        try:
            img = tk.PhotoImage(file=path)
            f = max(1, -(-img.width() // 560), -(-img.height() // 420))
            self.preview_img = img.subsample(f, f) if f > 1 else img
            self.preview.configure(image=self.preview_img, text="")
            self.cb_prev.set(path)
        except tk.TclError as e:
            self.preview.configure(image="", text=f"Cannot show {os.path.basename(path)}: {e}")

    # ------------------------------------------------------------------ helpers
    def _pattern_dirs(self):
        return sorted(os.path.relpath(os.path.dirname(p), REPO_DIR)
                      for p in glob.glob(os.path.join(PATTERN_ROOT, "*", "manifest.json")))

    def _capture_dirs(self):
        return sorted((os.path.relpath(os.path.dirname(p), REPO_DIR)
                       for p in glob.glob(os.path.join(CAPTURE_ROOT, "sim_*", "manifest.json"))), reverse=True)

    def _latest_capture(self):
        c = self._capture_dirs()
        return c[0] if c else ""

    def _browse(self, key, start):
        d = filedialog.askdirectory(initialdir=start if os.path.isdir(start) else REPO_DIR)
        if d:
            self.v[key].set(os.path.relpath(d, REPO_DIR) if d.lower().startswith(REPO_DIR.lower()) else d)

    def open_capture(self):
        d = self._path("capture") if self.v["capture"].get().strip() else CAPTURE_ROOT
        if os.path.isdir(d) and hasattr(os, "startfile"):
            os.startfile(d)

    def _load_settings(self):
        try:
            with open(SETTINGS_FILE) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save_settings(self):
        try:
            with open(SETTINGS_FILE, "w") as f:
                json.dump({k: v.get() for k, v in self.v.items()}, f, indent=2)
        except OSError:
            pass

    def on_close(self):
        if self.proc is not None:
            if not messagebox.askyesno("Step running", "A step is still running. Stop it and quit?"):
                return
            open(STOP_FILE, "w").close()
            try:
                self.proc.wait(timeout=STOP_GRACE_MS / 1000)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._save_settings()
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista" if sys.platform == "win32" else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
