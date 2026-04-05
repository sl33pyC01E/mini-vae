#!/usr/bin/env python3
"""Mini VAE GUI — Download, Preprocess, Encode, Train.

Tkinter GUI for the full pipeline:
  1. Download YouTube videos
  2. Preprocess with ffmpeg (scale, fps, segment)
  3. Encode with C-RADIOv4-H (semantic labels) + TAEHV (latents)
  4. Train causal 6ch VAE with FSQ

Usage:
    python gui.py
"""

import os
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path

try:
    from PIL import Image, ImageTk
except ImportError:
    print("pip install Pillow")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(PROJECT_ROOT, "venv", "Scripts", "python.exe")
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable

DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# -- Theme ---------------------------------------------------------------------
BG       = "#0e0e16"
BG_PANEL = "#161622"
BG_INPUT = "#1c1c2e"
BG_LOG   = "#0a0a12"
FG       = "#c8c8d0"
FG_DIM   = "#55556a"
RED      = "#e05555"
GREEN    = "#44cc77"
BLUE     = "#5588dd"
ACCENT   = "#44aacc"

FONT       = ("Consolas", 10)
FONT_BOLD  = ("Consolas", 10, "bold")
FONT_TITLE = ("Consolas", 14, "bold")
FONT_SMALL = ("Consolas", 9)


# -- Process runner ------------------------------------------------------------
class ProcRunner:
    def __init__(self, log_widget):
        self.log = log_widget
        self.proc = None
        self._thread = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def run(self, cmd, cwd=None):
        if self.running:
            self._append("[Already running]\n")
            return
        self.log.delete("1.0", tk.END)
        self._append(f"$ {' '.join(cmd)}\n\n")
        self._thread = threading.Thread(
            target=self._run, args=(cmd, cwd), daemon=True)
        self._thread.start()

    def _run(self, cmd, cwd):
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                cwd=cwd or PROJECT_ROOT, text=True, bufsize=1,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
                if sys.platform == "win32" else 0)
            for line in self.proc.stdout:
                self._append(line)
            self.proc.wait()
            self._append(f"\n[exit {self.proc.returncode}]\n")
        except Exception as e:
            self._append(f"\nERROR: {e}\n")
        finally:
            self.proc = None

    def stop(self):
        """Graceful stop — sends signal that training loop catches to save."""
        if self.proc:
            try:
                if sys.platform == "win32":
                    os.kill(self.proc.pid, signal.CTRL_BREAK_EVENT)
                else:
                    self.proc.terminate()
                self._append("\n[Stopping...]\n")
            except ProcessLookupError:
                pass

    def kill(self):
        """Hard kill — no save, immediate termination."""
        if self.proc:
            try:
                self.proc.kill()
                self._append("\n[Killed]\n")
            except ProcessLookupError:
                pass

    def _append(self, text):
        self.log.after(0, self._append_ui, text)

    def _append_ui(self, text):
        self.log.insert(tk.END, text)
        self.log.see(tk.END)


# -- Helpers -------------------------------------------------------------------
def make_log(parent):
    log = tk.Text(parent, bg=BG_LOG, fg=FG, font=FONT_SMALL,
                  insertbackground=FG, height=15, wrap=tk.WORD,
                  borderwidth=0, highlightthickness=0)
    return log


def make_entry(parent, label, default="", width=50):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.StringVar(value=default)
    entry = tk.Entry(frame, textvariable=var, bg=BG_INPUT, fg=FG,
                     font=FONT, insertbackground=FG, width=width,
                     borderwidth=0, highlightthickness=1,
                     highlightcolor=ACCENT, highlightbackground=BG_INPUT)
    entry.pack(fill="x")
    return frame, var


def make_combo(parent, label, values, default=None):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.StringVar(value=default or values[0])
    combo = ttk.Combobox(frame, textvariable=var, values=values,
                         state="readonly", width=15)
    combo.pack(fill="x")
    return frame, var


def make_spin(parent, label, from_=0, to=99999, default=0):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.IntVar(value=default)
    spin = tk.Spinbox(frame, textvariable=var, from_=from_, to=to,
                      bg=BG_INPUT, fg=FG, font=FONT, width=10,
                      buttonbackground=BG_PANEL, borderwidth=0)
    spin.pack(fill="x")
    return frame, var


def make_float(parent, label, default=0.0):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.StringVar(value=str(default))
    entry = tk.Entry(frame, textvariable=var, bg=BG_INPUT, fg=FG,
                     font=FONT, insertbackground=FG, width=10,
                     borderwidth=0, highlightthickness=1,
                     highlightcolor=ACCENT, highlightbackground=BG_INPUT)
    entry.pack(fill="x")
    return frame, var


def make_btn(parent, text, command, color=ACCENT, width=12):
    btn = tk.Button(parent, text=text, command=command,
                    bg=color, fg="#ffffff", font=FONT_BOLD,
                    activebackground=color, activeforeground="#ffffff",
                    borderwidth=0, padx=10, pady=4, width=width)
    return btn


# -- Video player widget -------------------------------------------------------

class VideoPlayer(tk.Label):
    """Inline video player — decodes mp4 via ffmpeg and displays frames."""

    def __init__(self, parent, max_width=640, **kwargs):
        super().__init__(parent, bg=BG, **kwargs)
        self.max_width = max_width
        self._frames = []
        self._frame_idx = 0
        self._playing = False
        self._path = None
        self._mtime = 0

    def load(self, path):
        """Load an mp4 and start playing. Reloads if file changed."""
        if not path or not os.path.exists(path):
            return
        mtime = os.path.getmtime(path)
        if path == self._path and mtime == self._mtime:
            return  # same file, no reload
        self._path = path
        self._mtime = mtime
        self._frames = []
        self._frame_idx = 0

        # Decode via ffmpeg
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-show_entries",
                 "stream=width,height", "-of", "csv=p=0", path],
                capture_output=True, text=True)
            w, h = map(int, probe.stdout.strip().split(","))

            # Scale to fit
            scale = min(self.max_width / w, 1.0)
            dw, dh = int(w * scale), int(h * scale)
            # Ensure even
            dw -= dw % 2
            dh -= dh % 2

            cmd = ["ffmpeg", "-v", "quiet", "-i", path,
                   "-vf", f"scale={dw}:{dh}",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
            raw = subprocess.run(cmd, capture_output=True).stdout
            n = len(raw) // (dh * dw * 3)
            if n == 0:
                return
            import numpy as np
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, dh, dw, 3)
            self._frames = [
                ImageTk.PhotoImage(Image.fromarray(buf[i]))
                for i in range(n)]
        except Exception as e:
            print(f"VideoPlayer error: {e}", flush=True)
            self._frames = []
            return

        if not self._playing:
            self._playing = True
            self._play_loop()

    def _play_loop(self):
        if not self._frames:
            self._playing = False
            return
        self._frame_idx = self._frame_idx % len(self._frames)
        self.configure(image=self._frames[self._frame_idx])
        self._frame_idx += 1
        self.after(33, self._play_loop)  # ~30fps


# -- Tabs ----------------------------------------------------------------------

class DownloadTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="YouTube Download", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.url_var = make_entry(row1, "YouTube URL", width=60)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        f2, self.out_var = make_entry(
            row1, "Output dir",
            default=os.path.join(DATA_DIR, "raw_videos"), width=30)
        f2.pack(side="left", fill="x")

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.res_var = make_combo(
            row2, "Resolution", ["1080", "native", "2160", "1440", "720", "480", "360"],
            default="1080")
        f.pack(side="left", padx=(0, 10))
        f, self.fps_var = make_combo(
            row2, "FPS", ["60", "native", "30", "24", "15"], default="60")
        f.pack(side="left", padx=(0, 10))

        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Download", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Stop", self.stop, RED).pack(side="left")

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

    def start(self):
        url = self.url_var.get().strip()
        if not url:
            return
        cmd = [VENV_PYTHON, "-m", "scraper.scrape",
               "--url", url, "--output", self.out_var.get()]
        if self.res_var.get() != "native":
            cmd += ["--resolution", self.res_var.get()]
        if self.fps_var.get() != "native":
            cmd += ["--fps", self.fps_var.get()]
        self.runner.run(cmd)

    def stop(self):
        self.runner.stop()


class PreprocessTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Preprocess", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.input_var = make_entry(
            row1, "Input (video or dir)",
            default=os.path.join(DATA_DIR, "raw_videos"), width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))

        browse = make_btn(row1, "Browse", self.browse, BLUE, width=8)
        browse.pack(side="left", pady=(15, 0))

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.h_var = make_spin(row2, "Height", default=360)
        f.pack(side="left", padx=(0, 10))
        f, self.w_var = make_spin(row2, "Width", default=640)
        f.pack(side="left", padx=(0, 10))
        f, self.fps_var = make_spin(row2, "FPS", default=30)
        f.pack(side="left", padx=(0, 10))
        f, self.scale_var = make_combo(
            row2, "Scale", ["ewa_lanczos", "cascade_lanczos", "lanczos", "spline", "bicubic"],
            default="ewa_lanczos")
        f.pack(side="left", padx=(0, 10))
        f, self.seg_var = make_spin(row2, "Clip frames", default=48)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        self.extract_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row3, text="Split into clips", variable=self.extract_var,
                       bg=BG_PANEL, fg=FG, selectcolor=BG_INPUT,
                       activebackground=BG_PANEL, font=FONT).pack(side="left")

        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Preprocess", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Stop", self.stop, RED).pack(side="left")

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

    def browse(self):
        path = filedialog.askdirectory(initialdir=DATA_DIR)
        if path:
            self.input_var.set(path)

    def start(self):
        cmd = [VENV_PYTHON, "-m", "scraper.preprocess",
               "--input", self.input_var.get(),
               "--output-video", os.path.join(DATA_DIR, "preprocessed"),
               "--output-frames", os.path.join(DATA_DIR, "frames"),
               "--scale-method", self.scale_var.get(),
               "--seq-len", str(self.seg_var.get())]
        h, w, fps = self.h_var.get(), self.w_var.get(), self.fps_var.get()
        if h > 0:
            cmd += ["--height", str(h)]
        if w > 0:
            cmd += ["--width", str(w)]
        if fps > 0:
            cmd += ["--fps", str(fps)]
        if self.extract_var.get():
            cmd += ["--extract-frames"]
        self.runner.run(cmd)

    def stop(self):
        self.runner.stop()


class EncodeTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Encode Labels (Depth + Flow + Semantic)",
                 bg=BG_PANEL, fg=FG, font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.frames_var = make_entry(
            row1, "Frames dir",
            default=os.path.join(DATA_DIR, "frames"), width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        f, self.labels_var = make_entry(
            row1, "Labels dir",
            default=os.path.join(DATA_DIR, "labels"), width=40)
        f.pack(side="left", fill="x", expand=True)

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.device_var = make_combo(
            row2, "Device", ["cuda:0", "cpu"], default="cuda:0")
        f.pack(side="left", padx=(0, 10))
        f, self.pca_samples_var = make_spin(row2, "PCA samples", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.da3_var = make_combo(
            row2, "DA3 model", ["large", "base", "small", "nested", "giant"],
            default="large")
        f.pack(side="left", padx=(0, 10))
        f, self.flow_var = make_combo(
            row2, "Flow model", ["sea_raft_l", "sea_raft_m", "sea_raft_s"],
            default="sea_raft_l")
        f.pack(side="left")

        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Depth (DA3)", self.start_depth, GREEN).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Flow (SEA-RAFT)", self.start_flow, BLUE).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Semantic (C-RADIO)", self.start_radio, ACCENT).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Stop", self.stop, RED).pack(side="left")

        # Preview + log
        mid = tk.Frame(self, bg=BG)
        mid.pack(fill="x", padx=5, pady=5)
        self.preview = VideoPlayer(mid, max_width=500)
        self.preview.pack(side="left", padx=(0, 10))

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        # Auto-check for new preview
        self._check_preview()

    def start_depth(self):
        cmd = [VENV_PYTHON, "-m", "encode_depth",
               "--frames", self.frames_var.get(),
               "--output", self.labels_var.get(),
               "--device", self.device_var.get(),
               "--da3-model", self.da3_var.get()]
        self.runner.run(cmd)

    def start_flow(self):
        cmd = [VENV_PYTHON, "-m", "encode_flow",
               "--frames", self.frames_var.get(),
               "--output", self.labels_var.get(),
               "--device", self.device_var.get(),
               "--flow-model", self.flow_var.get()]
        self.runner.run(cmd)

    def start_radio(self):
        cmd = [VENV_PYTHON, "-m", "encode_radio",
               "--frames", self.frames_var.get(),
               "--output", self.labels_var.get(),
               "--device", self.device_var.get(),
               "--n-pca-samples", str(self.pca_samples_var.get())]
        self.runner.run(cmd)

    def _check_preview(self):
        labels = self.labels_var.get()
        # Find the most recently modified preview
        newest, newest_mtime = None, 0
        for name in ["_preview_depth.mp4", "_preview_flow.mp4", "_preview_semantic.mp4"]:
            p = os.path.join(labels, name)
            if os.path.exists(p):
                mt = os.path.getmtime(p)
                if mt > newest_mtime:
                    newest, newest_mtime = p, mt
        if newest:
            self.preview.load(newest)
        self.after(5000, self._check_preview)  # check every 5s

    def stop(self):
        self.runner.stop()


class TrainTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        # Scrollable params
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Train (9ch Causal VAE)",
                 bg=BG_PANEL, fg=FG, font=FONT_TITLE).pack(anchor="w")

        # Data
        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.frames_var = make_entry(
            row1, "Frames", default=os.path.join(DATA_DIR, "frames"), width=30)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        f, self.labels_var = make_entry(
            row1, "Labels", default=os.path.join(DATA_DIR, "labels"), width=30)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        f, self.logdir_var = make_entry(row1, "Log dir", default="logs", width=15)
        f.pack(side="left")

        # Training params
        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.lr_var = make_float(row2, "LR", 2e-4)
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row2, "Batch", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.clip_var = make_spin(row2, "Clip len", default=16)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row2, "Total steps", default=30000)
        f.pack(side="left", padx=(0, 10))
        f, self.prec_var = make_combo(
            row2, "Precision", ["bf16", "fp16", "fp32"], default="bf16")
        f.pack(side="left")

        # Loss weights
        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.w_rgb_var = make_float(row3, "w_rgb", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_depth_var = make_float(row3, "w_depth", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_flow_var = make_float(row3, "w_flow", 0.3)
        f.pack(side="left", padx=(0, 10))
        f, self.w_sem_var = make_float(row3, "w_semantic", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_temp_var = make_float(row3, "w_temporal", 2.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_lpips_var = make_float(row3, "w_lpips", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_gan_var = make_float(row3, "w_gan", 0.1)
        f.pack(side="left")

        # GAN / Disc
        row3b = tk.Frame(top, bg=BG_PANEL)
        row3b.pack(fill="x", pady=(5, 0))
        f, self.gan_start_var = make_spin(row3b, "GAN start step", default=15000)
        f.pack(side="left", padx=(0, 10))
        f, self.disc_ndf_var = make_spin(row3b, "Disc ndf", default=128)
        f.pack(side="left", padx=(0, 10))
        f, self.disc_layers_var = make_spin(row3b, "Disc layers", default=4)
        f.pack(side="left", padx=(0, 10))
        f, self.disc_window_var = make_spin(row3b, "Disc window", default=6)
        f.pack(side="left")

        # Logging
        row4 = tk.Frame(top, bg=BG_PANEL)
        row4.pack(fill="x", pady=(5, 0))
        f, self.log_every_var = make_spin(row4, "Log every", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.save_every_var = make_spin(row4, "Save every", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every_var = make_spin(row4, "Preview every", default=100)
        f.pack(side="left", padx=(0, 10))
        f, self.resume_var = make_entry(row4, "Resume from", width=20)
        f.pack(side="left", fill="x", expand=True)

        row5 = tk.Frame(top, bg=BG_PANEL)
        row5.pack(fill="x", pady=(5, 0))
        self.fresh_opt_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row5, text="Fresh optimizer", variable=self.fresh_opt_var,
                       bg=BG_PANEL, fg=FG, selectcolor=BG_INPUT,
                       activebackground=BG_PANEL, font=FONT).pack(side="left")

        # Buttons
        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Train", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Stop (save)", self.stop_save, BLUE).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Kill", self.kill, RED).pack(side="left")

        # Preview
        mid = tk.Frame(self, bg=BG)
        mid.pack(fill="x", padx=5, pady=5)
        self.preview = VideoPlayer(mid, max_width=600)
        self.preview.pack()

        # Log
        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        self._check_preview()

    def start(self):
        cmd = [VENV_PYTHON, "-m", "train",
               "--frames", self.frames_var.get(),
               "--labels", self.labels_var.get(),
               "--logdir", self.logdir_var.get(),
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--clip-len", str(self.clip_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--precision", self.prec_var.get(),
               "--w-rgb", self.w_rgb_var.get(),
               "--w-depth", self.w_depth_var.get(),
               "--w-flow", self.w_flow_var.get(),
               "--w-semantic", self.w_sem_var.get(),
               "--w-temporal", self.w_temp_var.get(),
               "--w-lpips", self.w_lpips_var.get(),
               "--w-gan", self.w_gan_var.get(),
               "--gan-start", str(self.gan_start_var.get()),
               "--disc-ndf", str(self.disc_ndf_var.get()),
               "--disc-layers", str(self.disc_layers_var.get()),
               "--disc-window", str(self.disc_window_var.get()),
               "--log-every", str(self.log_every_var.get()),
               "--save-every", str(self.save_every_var.get()),
               "--preview-every", str(self.preview_every_var.get())]
        resume = self.resume_var.get().strip()
        if resume:
            cmd += ["--resume", resume]
        if self.fresh_opt_var.get():
            cmd += ["--fresh-opt"]
        self.runner.run(cmd)

    def _check_preview(self):
        preview = os.path.join(PROJECT_ROOT, self.logdir_var.get(),
                               "preview_latest.mp4")
        self.preview.load(preview)
        self.after(5000, self._check_preview)

    def stop_save(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()


# -- Main app ------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mini VAE")
        self.geometry("1100x700")
        self.configure(bg=BG)

        # Style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_PANEL, foreground=FG,
                        padding=[12, 4], font=FONT_BOLD)
        style.map("TNotebook.Tab",
                  background=[("selected", BG)],
                  foreground=[("selected", ACCENT)])
        style.configure("TCombobox", fieldbackground=BG_INPUT,
                        background=BG_PANEL, foreground=FG)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=5, pady=5)

        nb.add(DownloadTab(nb), text="Download")
        nb.add(PreprocessTab(nb), text="Preprocess")
        nb.add(EncodeTab(nb), text="Encode")
        nb.add(TrainTab(nb), text="Train")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
