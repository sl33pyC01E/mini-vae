#!/usr/bin/env python3
"""SynthyperVAE GUI — Generator visualization + Training.

Standalone tkinter app for the synthyper pipeline.
"""

import os
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageTk

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHYPER_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(PROJECT_ROOT, "venv", "Scripts", "python.exe")
if not os.path.exists(VENV_PYTHON):
    VENV_PYTHON = sys.executable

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
        self._thread = threading.Thread(target=self._run, args=(cmd, cwd), daemon=True)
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
        if self.proc:
            try:
                self.proc.kill()
                self._append("\n[Killed]\n")
            except ProcessLookupError:
                pass

    def _append(self, text):
        self.log.after(0, self._do_append, text)

    def _do_append(self, text):
        self.log.insert(tk.END, text)
        self.log.see(tk.END)


# -- Helpers -------------------------------------------------------------------
def make_log(parent):
    return tk.Text(parent, bg=BG_LOG, fg=FG, font=FONT_SMALL,
                   insertbackground=FG, height=10, wrap=tk.WORD,
                   borderwidth=0, highlightthickness=0)

def make_btn(parent, text, command, color=ACCENT, width=14):
    return tk.Button(parent, text=text, command=command,
                     bg=color, fg="#ffffff", font=FONT_BOLD,
                     activebackground=color, activeforeground="#ffffff",
                     borderwidth=0, padx=8, pady=3, width=width)

def make_spin(parent, label, from_=0, to=99999, default=0, width=8):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.IntVar(value=default)
    tk.Spinbox(frame, textvariable=var, from_=from_, to=to,
               bg=BG_INPUT, fg=FG, font=FONT, width=width,
               buttonbackground=BG_PANEL, borderwidth=0).pack(fill="x")
    return frame, var

def make_float(parent, label, default=0.0, width=8):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.StringVar(value=str(default))
    tk.Entry(frame, textvariable=var, bg=BG_INPUT, fg=FG, font=FONT,
             width=width, borderwidth=0, insertbackground=FG).pack(fill="x")
    return frame, var


# -- Slider helper -------------------------------------------------------------
def make_slider(parent, label, from_=0.0, to=1.0, default=0.5, resolution=0.01):
    frame = tk.Frame(parent, bg=BG_PANEL)
    tk.Label(frame, text=label, bg=BG_PANEL, fg=FG_DIM,
             font=FONT_SMALL, anchor="w").pack(anchor="w")
    var = tk.DoubleVar(value=default)
    s = tk.Scale(frame, variable=var, from_=from_, to=to, resolution=resolution,
                 orient="horizontal", bg=BG_PANEL, fg=FG, troughcolor=BG_INPUT,
                 highlightthickness=0, font=FONT_SMALL, length=120,
                 activebackground=ACCENT, sliderrelief="flat")
    s.pack(fill="x")
    return frame, var


# -- Generator Tab -------------------------------------------------------------
class GeneratorTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.gen = None
        self._preview_photos = []
        self._bank_thumbs = []
        self.bank_dir = os.path.join(SYNTHYPER_ROOT, "bank")
        self.build()

    def build(self):
        # Main horizontal split: controls left, preview right
        main = tk.PanedWindow(self, orient="horizontal", bg=BG,
                               sashwidth=4, sashrelief="flat")
        main.pack(fill="both", expand=True, padx=5, pady=5)

        # ---- Left panel: controls (scrollable) ----
        left_outer = tk.Frame(main, bg=BG_PANEL)
        main.add(left_outer, width=380)

        canvas_scroll = tk.Canvas(left_outer, bg=BG_PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(left_outer, orient="vertical",
                                  command=canvas_scroll.yview)
        self.left = tk.Frame(canvas_scroll, bg=BG_PANEL, padx=10, pady=10)
        self.left.bind("<Configure>",
                        lambda e: canvas_scroll.configure(
                            scrollregion=canvas_scroll.bbox("all")))
        canvas_scroll.create_window((0, 0), window=self.left, anchor="nw")
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas_scroll.pack(side="left", fill="both", expand=True)
        # Mouse wheel scroll
        canvas_scroll.bind_all("<MouseWheel>",
            lambda e: canvas_scroll.yview_scroll(-e.delta // 120, "units"))

        self._build_controls()

        # ---- Right panel: preview ----
        right = tk.Frame(main, bg=BG)
        main.add(right)

        self.preview_label = tk.Label(right, bg=BG)
        self.preview_label.pack(fill="both", expand=True)

        # Bank browser at bottom
        self.bank_frame = tk.Frame(right, bg=BG_PANEL, height=140)
        self.bank_frame.pack(fill="x", side="bottom", pady=(5, 0))
        self.bank_frame.pack_propagate(False)

        tk.Label(self.bank_frame, text="Shape Bank Browser", bg=BG_PANEL,
                 fg=FG_DIM, font=FONT_SMALL).pack(anchor="w", padx=5)
        self.bank_canvas = tk.Canvas(self.bank_frame, bg=BG, height=110,
                                      highlightthickness=0)
        self.bank_scrollbar = tk.Scrollbar(self.bank_frame, orient="horizontal",
                                            command=self.bank_canvas.xview)
        self.bank_canvas.configure(xscrollcommand=self.bank_scrollbar.set)
        self.bank_scrollbar.pack(side="bottom", fill="x")
        self.bank_canvas.pack(fill="both", expand=True, padx=5)

    def _build_controls(self):
        L = self.left

        tk.Label(L, text="Generator Controls", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        # -- Bank settings --
        tk.Label(L, text="Bank", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        r = tk.Frame(L, bg=BG_PANEL)
        r.pack(fill="x")
        f, self.bank_size_var = make_spin(r, "Bank size", default=5000, width=6)
        f.pack(side="left", padx=(0, 5))
        f, self.layer_count_var = make_spin(r, "Layers", default=128, width=6)
        f.pack(side="left", padx=(0, 5))
        f, self.shapes_per_layer_var = make_spin(r, "Shapes/layer", default=30, width=6)
        f.pack(side="left")
        r2 = tk.Frame(L, bg=BG_PANEL)
        r2.pack(fill="x", pady=(2, 0))
        f, self.shape_res_var = make_spin(r2, "Shape res", default=128, width=6)
        f.pack(side="left", padx=(0, 5))
        f, self.alpha_var = make_float(r2, "Alpha", 3.0, width=6)
        f.pack(side="left")

        # -- Shape type weights --
        tk.Label(L, text="Shape Types", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        f, self.w_circle = make_slider(L, "Circle", 0, 1, 0.14)
        f.pack(fill="x")
        f, self.w_rect = make_slider(L, "Rectangle", 0, 1, 0.14)
        f.pack(fill="x")
        f, self.w_triangle = make_slider(L, "Triangle", 0, 1, 0.10)
        f.pack(fill="x")
        f, self.w_ellipse = make_slider(L, "Ellipse", 0, 1, 0.10)
        f.pack(fill="x")
        f, self.w_blob = make_slider(L, "Blob", 0, 1, 0.12)
        f.pack(fill="x")
        f, self.w_line = make_slider(L, "Line", 0, 1, 0.12)
        f.pack(fill="x")
        f, self.w_stroke = make_slider(L, "Stroke", 0, 1, 0.10)
        f.pack(fill="x")
        f, self.w_hatch = make_slider(L, "Hatch", 0, 1, 0.10)
        f.pack(fill="x")
        f, self.w_stipple = make_slider(L, "Stipple", 0, 1, 0.07)
        f.pack(fill="x")
        f, self.w_fractal = make_slider(L, "Fractal", 0, 1, 0.12)
        f.pack(fill="x")

        # -- Texture weights --
        tk.Label(L, text="Textures", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        f, self.w_flat = make_slider(L, "Flat", 0, 1, 0.30)
        f.pack(fill="x")
        f, self.w_perlin = make_slider(L, "Perlin", 0, 1, 0.35)
        f.pack(fill="x")
        f, self.w_gradient = make_slider(L, "Gradient", 0, 1, 0.15)
        f.pack(fill="x")
        f, self.w_voronoi = make_slider(L, "Voronoi", 0, 1, 0.20)
        f.pack(fill="x")

        # -- Edge weights --
        tk.Label(L, text="Edges", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        f, self.w_hard = make_slider(L, "Hard", 0, 1, 0.45)
        f.pack(fill="x")
        f, self.w_soft = make_slider(L, "Soft", 0, 1, 0.35)
        f.pack(fill="x")
        f, self.w_textured = make_slider(L, "Textured", 0, 1, 0.20)
        f.pack(fill="x")

        # -- Scene templates --
        tk.Label(L, text="Scene Templates", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        self.tmpl_sliders = {}
        tmpl_defaults = {
            "random": 0.20, "horizon": 0.06, "v_stripes": 0.04,
            "h_stripes": 0.04, "d_stripes": 0.04, "grid": 0.05,
            "radial": 0.03, "perspective": 0.05, "depth_layers": 0.05,
            "symmetry": 0.03, "border": 0.03, "clusters": 0.03,
            "gradient": 0.03,
            "block_city": 0.05, "landscape": 0.05, "interior": 0.04,
            "road": 0.04, "water": 0.04, "forest": 0.04,
        }
        for name, default in tmpl_defaults.items():
            f, var = make_slider(L, name.replace("_", " ").title(),
                                 0, 1, default)
            f.pack(fill="x")
            self.tmpl_sliders[name] = var

        # -- Color controls --
        tk.Label(L, text="Color", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        f, self.sat_lo = make_slider(L, "Sat min", 0, 1, 0.3)
        f.pack(fill="x")
        f, self.sat_hi = make_slider(L, "Sat max", 0, 1, 0.95)
        f.pack(fill="x")
        f, self.val_lo = make_slider(L, "Val min", 0, 1, 0.25)
        f.pack(fill="x")
        f, self.val_hi = make_slider(L, "Val max", 0, 1, 1.0)
        f.pack(fill="x")

        # -- Buttons --
        tk.Label(L, text="Actions", bg=BG_PANEL, fg=ACCENT,
                 font=FONT_BOLD).pack(anchor="w", pady=(10, 0))
        br = tk.Frame(L, bg=BG_PANEL)
        br.pack(fill="x", pady=2)
        make_btn(br, "Build Banks", self.build_banks, GREEN, 12).pack(side="left", padx=(0, 3))
        make_btn(br, "Refresh Layers", self.refresh_layers, BLUE, 12).pack(side="left")
        br2 = tk.Frame(L, bg=BG_PANEL)
        br2.pack(fill="x", pady=2)
        make_btn(br2, "Generate 1", self.gen_sample, ACCENT, 12).pack(side="left", padx=(0, 3))
        make_btn(br2, "Generate 8", self.gen_batch, ACCENT, 12).pack(side="left")
        br3 = tk.Frame(L, bg=BG_PANEL)
        br3.pack(fill="x", pady=2)
        make_btn(br3, "Save Bank", self.save_bank, BLUE, 12).pack(side="left", padx=(0, 3))
        make_btn(br3, "Load Bank", self.load_bank, BLUE, 12).pack(side="left")
        br4 = tk.Frame(L, bg=BG_PANEL)
        br4.pack(fill="x", pady=2)
        make_btn(br4, "Accumulate", self.build_accumulate, GREEN, 12).pack(side="left", padx=(0, 3))
        make_btn(br4, "Browse Bank", self.browse_bank, ACCENT, 12).pack(side="left")
        br5 = tk.Frame(L, bg=BG_PANEL)
        br5.pack(fill="x", pady=2)
        make_btn(br5, "Empty Banks", self.empty_banks, RED, 12).pack(side="left", padx=(0, 3))
        make_btn(br5, "Disco Bank", self.disco_bank, "#dd44dd", 12).pack(side="left", padx=(0, 3))
        self.disco_quadrant_var = tk.BooleanVar(value=False)
        tk.Checkbutton(br5, text="Disco Quadrant", variable=self.disco_quadrant_var,
                       bg=BG_PANEL, fg=FG, selectcolor=BG_INPUT,
                       activebackground=BG_PANEL, activeforeground=FG,
                       font=FONT_SMALL, command=self._toggle_disco_quadrant
                       ).pack(side="left")

        # Stats
        self.stats_label = tk.Label(L, text="Banks: not built", bg=BG_PANEL,
                                     fg=FG_DIM, font=FONT_SMALL, anchor="w",
                                     wraplength=350)
        self.stats_label.pack(fill="x", pady=(5, 0))

    def _get_slider_weights(self):
        """Read current slider values and normalize to probabilities."""
        sw = [self.w_circle.get(), self.w_rect.get(), self.w_triangle.get(),
              self.w_ellipse.get(), self.w_blob.get(),
              self.w_line.get(), self.w_stroke.get(),
              self.w_hatch.get(), self.w_stipple.get(),
              self.w_fractal.get()]
        tw = [self.w_flat.get(), self.w_perlin.get(),
              self.w_gradient.get(), self.w_voronoi.get()]
        ew = [self.w_hard.get(), self.w_soft.get(), self.w_textured.get()]
        # Normalize
        def norm(w):
            s = sum(w)
            return tuple(x / s if s > 0 else 1.0 / len(w) for x in w)
        return norm(sw), norm(tw), norm(ew)

    def _get_gen(self):
        sw, tw, ew = self._get_slider_weights()
        if self.gen is None:
            sys.path.insert(0, PROJECT_ROOT)
            from synthyper.generator import SynthyperGenerator
            self.gen = SynthyperGenerator(
                360, 640, device="cuda",
                bank_size=self.bank_size_var.get(),
                n_base_layers=self.layer_count_var.get(),
                shapes_per_layer=self.shapes_per_layer_var.get(),
                shape_res=self.shape_res_var.get(),
                alpha=float(self.alpha_var.get()),
                shape_weights=sw,
                texture_weights=tw,
                edge_weights=ew,
                saturation_range=(self.sat_lo.get(), self.sat_hi.get()),
                value_range=(self.val_lo.get(), self.val_hi.get()),
            )
        else:
            # Update weights on existing generator
            self.gen.shape_probs = torch.tensor(sw, device=self.gen.device)
            self.gen.texture_probs = torch.tensor(tw, device=self.gen.device)
            self.gen.edge_probs = torch.tensor(ew, device=self.gen.device)
            self.gen.sat_range = (self.sat_lo.get(), self.sat_hi.get())
            self.gen.val_range = (self.val_lo.get(), self.val_hi.get())
        # Update template weights
        tw_vals = [self.tmpl_sliders[n].get() for n in self.gen.template_names]
        tw_sum = sum(tw_vals)
        if tw_sum > 0:
            tw_vals = [v / tw_sum for v in tw_vals]
        self.gen.template_probs = torch.tensor(tw_vals, device=self.gen.device)
        return self.gen

    def build_banks(self):
        self.gen = None
        gen = self._get_gen()
        self.stats_label.config(text="Building banks...")
        self.update()
        def _build():
            gen.build_banks()
            self.after(0, self._update_stats)
            self.after(0, self._update_bank_browser)
        threading.Thread(target=_build, daemon=True).start()

    def refresh_layers(self):
        gen = self._get_gen()
        if gen.shape_bank is None:
            self.stats_label.config(text="Build banks first!")
            return
        self.stats_label.config(text="Refreshing layers...")
        self.update()
        def _refresh():
            gen.refresh_base_layers()
            self.after(0, self._update_stats)
        threading.Thread(target=_refresh, daemon=True).start()

    def gen_sample(self):
        gen = self._get_gen()
        if gen.base_layers is None:
            self.build_banks()
            return
        with torch.no_grad():
            batch = gen.generate(1)
        img = (batch[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        self._show_image(Image.fromarray(img))

    def gen_batch(self):
        gen = self._get_gen()
        if gen.base_layers is None:
            self.build_banks()
            return
        with torch.no_grad():
            batch = gen.generate(8)
        imgs = [(batch[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                for i in range(8)]
        H, W = imgs[0].shape[:2]
        gap = 4
        grid = np.full((H * 2 + gap, W * 4 + gap * 3, 3), 14, dtype=np.uint8)
        for i, img in enumerate(imgs):
            r, c = i // 4, i % 4
            grid[r * (H + gap):r * (H + gap) + H,
                 c * (W + gap):c * (W + gap) + W] = img
        self._show_image(Image.fromarray(grid))

    def save_bank(self):
        gen = self._get_gen()
        if gen.shape_bank is None:
            self.stats_label.config(text="Nothing to save")
            return
        gen.save_to_bank_dir(self.bank_dir)
        self._update_stats()

    def load_bank(self):
        gen = self._get_gen()
        gen.load_bank_dir(self.bank_dir)
        self._update_stats()
        self._update_bank_browser()

    def build_accumulate(self):
        gen = self._get_gen()
        self.stats_label.config(text="Building + accumulating...")
        self.update()
        def _build():
            new_shapes = []
            for i in range(self.bank_size_var.get()):
                new_shapes.append(gen._render_one_shape())
            new_bank = torch.stack(new_shapes)
            if gen.shape_bank is not None:
                gen.shape_bank = torch.cat([gen.shape_bank, new_bank], dim=0)
            else:
                gen.shape_bank = new_bank
            gen.bank_size = gen.shape_bank.shape[0]
            gen.build_base_layers()
            self.after(0, self._update_stats)
            self.after(0, self._update_bank_browser)
        threading.Thread(target=_build, daemon=True).start()

    def empty_banks(self):
        """Delete all bank files from disk and clear memory."""
        import shutil
        bank_dir = self.bank_dir
        if os.path.isdir(bank_dir):
            for f in os.listdir(bank_dir):
                fp = os.path.join(bank_dir, f)
                if os.path.isfile(fp):
                    os.remove(fp)
        if self.gen is not None:
            self.gen.shape_bank = None
            self.gen.base_layers = None
            self.gen.bank_size = 0
            self.gen._recipe_pool = []
        self._update_stats()
        self._bank_thumbs = []
        self.bank_canvas.delete("all")
        self.stats_label.config(text="Banks emptied")

    def _toggle_disco_quadrant(self):
        """Toggle disco quadrant mode on the generator."""
        gen = self._get_gen()
        gen.disco_quadrant = self.disco_quadrant_var.get()
        state = "ON" if gen.disco_quadrant else "OFF"
        self.stats_label.config(text=f"Disco quadrant mode: {state}")

    def disco_bank(self):
        """Build a bank where every shape has completely random parameters."""
        gen = self._get_gen()
        n = self.bank_size_var.get()
        self.stats_label.config(text=f"Disco mode: building {n} shapes with random params...")
        self.update()

        def _disco():
            shapes = []
            for i in range(n):
                # Randomize ALL generator params per shape
                gen.shape_probs = torch.rand(len(gen.shape_probs), device=gen.device)
                gen.shape_probs = gen.shape_probs / gen.shape_probs.sum()
                gen.texture_probs = torch.rand(len(gen.texture_probs), device=gen.device)
                gen.texture_probs = gen.texture_probs / gen.texture_probs.sum()
                gen.edge_probs = torch.rand(len(gen.edge_probs), device=gen.device)
                gen.edge_probs = gen.edge_probs / gen.edge_probs.sum()
                gen.sat_range = (torch.rand(1).item() * 0.5,
                                  torch.rand(1).item() * 0.5 + 0.5)
                gen.val_range = (torch.rand(1).item() * 0.4,
                                  torch.rand(1).item() * 0.4 + 0.6)
                gen.min_r_frac = torch.rand(1).item() * 0.3 + 0.05
                gen.max_r_frac = torch.rand(1).item() * 0.4 + 0.5
                gen.soft_range = (torch.rand(1).item() * 2 + 0.5,
                                   torch.rand(1).item() * 6 + 2)
                # Bias templates toward structured (random gets 10%, rest share 90%)
                tw = torch.rand(len(gen.template_names), device=gen.device)
                tw[0] = tw[0] * 0.1  # suppress "random" template
                gen.template_probs = tw / tw.sum()

                shapes.append(gen._render_one_shape())
                if (i + 1) % 100 == 0:
                    print(f"  disco [{i+1}/{n}] {gen._last_shape_log}", flush=True)

            new_bank = torch.stack(shapes)
            if gen.shape_bank is not None:
                gen.shape_bank = torch.cat([gen.shape_bank, new_bank], dim=0)
            else:
                gen.shape_bank = new_bank
            gen.bank_size = gen.shape_bank.shape[0]
            gen.build_base_layers()
            self.after(0, self._update_stats)
            self.after(0, self._update_bank_browser)

        threading.Thread(target=_disco, daemon=True).start()

    def browse_bank(self):
        """Refresh the bank browser strip."""
        self._update_bank_browser()

    def _update_bank_browser(self):
        """Show shape bank as scrollable thumbnail strip."""
        gen = self._get_gen()
        if gen.shape_bank is None:
            return
        self.bank_canvas.delete("all")
        self._bank_thumbs = []
        N = min(gen.shape_bank.shape[0], 200)  # limit displayed
        thumb_size = 96
        for i in range(N):
            rgba = gen.shape_bank[i].cpu().numpy()  # (4, S, S)
            rgb = rgba[:3].transpose(1, 2, 0)
            alpha = rgba[3]
            # Composite on dark background
            bg = np.full_like(rgb, 0.1)
            a = alpha[:, :, None]
            comp = bg * (1 - a) + rgb * a
            comp = (comp * 255).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(comp).resize((thumb_size, thumb_size), Image.BILINEAR)
            photo = ImageTk.PhotoImage(pil)
            self._bank_thumbs.append(photo)
            x = i * (thumb_size + 4) + 2
            self.bank_canvas.create_image(x, 2, image=photo, anchor="nw")
        self.bank_canvas.configure(scrollregion=(0, 0,
            N * (thumb_size + 4), thumb_size + 4))

    def _update_stats(self):
        gen = self._get_gen()
        stats = gen.bank_stats()
        n_files = 0
        if os.path.isdir(self.bank_dir):
            n_files = len([f for f in os.listdir(self.bank_dir) if f.endswith(".pt")])
        s = " | ".join(f"{k}: {v['count']} ({v['mb']:.0f} MB)" for k, v in stats.items())
        s += f" | disk: {n_files} files"
        self.stats_label.config(text=s)

    def _show_image(self, pil_img):
        # Scale to fit preview area
        max_w = self.preview_label.winfo_width() - 20
        max_h = self.preview_label.winfo_height() - 20
        if max_w < 100:
            max_w = 700
        if max_h < 100:
            max_h = 400
        scale = min(max_w / pil_img.width, max_h / pil_img.height, 1.0)
        if scale < 1.0:
            new_w = int(pil_img.width * scale)
            new_h = int(pil_img.height * scale)
            pil_img = pil_img.resize((new_w, new_h), Image.BILINEAR)

        photo = ImageTk.PhotoImage(pil_img)
        self._preview_photos = [photo]  # keep reference
        self.preview_label.config(image=photo)


# -- Training Tab --------------------------------------------------------------
class TrainingTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="SynthyperVAE Training", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        # Model architecture presets
        arch_row = tk.Frame(top, bg=BG_PANEL)
        arch_row.pack(fill="x", pady=(10, 0))
        self._presets = {
            "Pico (3ch, 1M, 4MB)":    {"image_ch": 3, "latent_ch": 4,  "enc_ch": 32, "dec_ch": "64,32,16"},
            "Nano (3ch, 1.2M, 5MB)":  {"image_ch": 3, "latent_ch": 8,  "enc_ch": 32, "dec_ch": "64,48,32"},
            "Tiny (3ch, 3.3M, 13MB)": {"image_ch": 3, "latent_ch": 16, "enc_ch": 48, "dec_ch": "128,64,32"},
            "Small (3ch, 4M, 16MB)":  {"image_ch": 3, "latent_ch": 16, "enc_ch": 64, "dec_ch": "128,64,48"},
            "Medium (3ch, 11M, 43MB)":{"image_ch": 3, "latent_ch": 32, "enc_ch": 64, "dec_ch": "256,128,64"},
            "Large (9ch, 11M, 43MB)": {"image_ch": 9, "latent_ch": 32, "enc_ch": 64, "dec_ch": "256,128,64"},
            "XL (9ch, 25M, 97MB)":    {"image_ch": 9, "latent_ch": 32, "enc_ch": 96, "dec_ch": "384,192,96"},
            "Custom":                  None,
        }
        tk.Label(arch_row, text="Preset", bg=BG_PANEL, fg=FG_DIM,
                 font=FONT_SMALL).pack(side="left", padx=(0, 5))
        self.preset_var = tk.StringVar(value="Medium (3ch, 11M, 43MB)")
        preset_menu = tk.OptionMenu(arch_row, self.preset_var,
                                     *self._presets.keys(),
                                     command=self._apply_preset)
        preset_menu.config(bg=BG_INPUT, fg=FG, font=FONT_SMALL,
                           activebackground=BG_PANEL, activeforeground=FG,
                           highlightthickness=0, borderwidth=0)
        preset_menu.pack(side="left", padx=(0, 10))

        f, self.image_ch_var = make_spin(arch_row, "Image ch", default=3)
        f.pack(side="left", padx=(0, 10))
        f, self.latent_var = make_spin(arch_row, "Latent ch", default=32)
        f.pack(side="left", padx=(0, 10))
        f, self.enc_ch_var = make_spin(arch_row, "Enc ch", default=64)
        f.pack(side="left", padx=(0, 10))
        f, self.dec_ch_var = make_float(arch_row, "Dec ch", "256,128,64", width=12)
        f.pack(side="left")

        # Resolution
        res_row = tk.Frame(top, bg=BG_PANEL)
        res_row.pack(fill="x", pady=(5, 0))
        f, self.H_var = make_spin(res_row, "H", default=360)
        f.pack(side="left", padx=(0, 10))
        f, self.W_var = make_spin(res_row, "W", default=640)
        f.pack(side="left", padx=(0, 10))
        tk.Label(res_row, text="Spatial: 8x | Temporal: off (static)",
                 bg=BG_PANEL, fg=FG_DIM, font=FONT_SMALL).pack(
                     side="left", padx=(10, 0))

        # Params
        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(5, 0))
        f, self.lr_var = make_float(row1, "LR", "2e-4")
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row1, "Batch", default=4)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row1, "Total steps", default=30000)
        f.pack(side="left", padx=(0, 10))
        f, self.prec_var = make_float(row1, "Precision", "bf16")
        f.pack(side="left")

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.w_mse_var = make_float(row2, "w_mse", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_lpips_var = make_float(row2, "w_lpips", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.min_shapes_var = make_spin(row2, "Bank size", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.max_shapes_var = make_spin(row2, "Layers", default=128)
        f.pack(side="left", padx=(0, 10))
        f, self.alpha_var = make_float(row2, "Alpha", 3.0)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.log_every_var = make_spin(row3, "Log every", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.save_every_var = make_spin(row3, "Save every", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every_var = make_spin(row3, "Preview every", default=100)
        f.pack(side="left", padx=(0, 10))
        f, self.logdir_var = make_float(row3, "Log dir", "synthyper_logs")
        f.pack(side="left", padx=(0, 10))
        f, self.resume_var = make_float(row3, "Resume",
            os.path.join(PROJECT_ROOT, "synthyper_logs", "latest.pt"))
        f.pack(side="left")

        # Buttons
        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Train", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Stop (save)", self.stop_save, BLUE).pack(side="left", padx=(0, 5))
        make_btn(btn_row, "Kill", self.kill, RED).pack(side="left", padx=(0, 5))
        self.disco_var = tk.BooleanVar(value=False)
        tk.Checkbutton(btn_row, text="Disco Quadrant", variable=self.disco_var,
                       bg=BG_PANEL, fg=FG, selectcolor=BG_INPUT,
                       activebackground=BG_PANEL, activeforeground=FG,
                       font=FONT_SMALL).pack(side="left")

        # Preview
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(pady=5)
        self._preview_photo = None

        # Log
        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        # Auto-refresh preview
        self._check_preview()

    def _apply_preset(self, name):
        """Apply architecture preset to the controls."""
        cfg = self._presets.get(name)
        if cfg is None:
            return  # Custom — don't change anything
        self.image_ch_var.set(cfg["image_ch"])
        self.latent_var.set(cfg["latent_ch"])
        self.enc_ch_var.set(cfg["enc_ch"])
        self.dec_ch_var.set(cfg["dec_ch"])

    def start(self):
        cmd = [VENV_PYTHON, "-m", "synthyper.train_synthyper",
               "--H", str(self.H_var.get()),
               "--W", str(self.W_var.get()),
               "--image-ch", str(self.image_ch_var.get()),
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--precision", self.prec_var.get(),
               "--latent-ch", str(self.latent_var.get()),
               "--enc-ch", str(self.enc_ch_var.get()),
               "--dec-ch", self.dec_ch_var.get(),
               "--w-mse", self.w_mse_var.get(),
               "--w-lpips", self.w_lpips_var.get(),
               "--bank-size", str(self.min_shapes_var.get()),
               "--n-layers", str(self.max_shapes_var.get()),
               "--alpha", self.alpha_var.get(),
               "--log-every", str(self.log_every_var.get()),
               "--save-every", str(self.save_every_var.get()),
               "--preview-every", str(self.preview_every_var.get()),
               "--logdir", self.logdir_var.get()]
        resume = self.resume_var.get().strip()
        if resume:
            cmd += ["--resume", resume]
        if self.disco_var.get():
            cmd.append("--disco")
        self.runner.run(cmd, cwd=PROJECT_ROOT)

    def stop_save(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()

    def _check_preview(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        preview = os.path.join(logdir, "preview_latest.png")
        if os.path.exists(preview):
            try:
                mtime = os.path.getmtime(preview)
                if not hasattr(self, '_last_mtime') or mtime != self._last_mtime:
                    self._last_mtime = mtime
                    img = Image.open(preview)
                    # Scale
                    max_w = 900
                    scale = min(max_w / img.width, 1.0)
                    if scale < 1.0:
                        img = img.resize((int(img.width * scale),
                                          int(img.height * scale)), Image.BILINEAR)
                    self._preview_photo = ImageTk.PhotoImage(img)
                    self.preview_label.config(image=self._preview_photo)
            except Exception:
                pass
        self.after(5000, self._check_preview)


# -- Inference Tab -------------------------------------------------------------
class InferenceTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._preview_photo = None
        self.model = None
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Inference (GT | Recon)", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.ckpt_var = make_float(row1, "Checkpoint", "synthyper_logs/latest.pt", width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        make_btn(row1, "Load", self.load_model, GREEN, width=8).pack(side="left", pady=(15, 0))

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.input_var = make_float(row2, "Image or directory", "", width=50)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        make_btn(row2, "Browse", self.browse, BLUE, width=8).pack(side="left", pady=(15, 0), padx=(0, 5))
        make_btn(row2, "Run", self.run_inference, ACCENT, width=8).pack(side="left", pady=(15, 0))

        self.status_label = tk.Label(top, text="No model loaded", bg=BG_PANEL,
                                      fg=FG_DIM, font=FONT_SMALL)
        self.status_label.pack(fill="x", pady=(5, 0))

        # Preview
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(fill="both", expand=True, pady=5)

    def browse(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All", "*.*")])
        if not path:
            path = filedialog.askdirectory()
        if path:
            self.input_var.set(path)

    def load_model(self):
        import torch
        sys.path.insert(0, PROJECT_ROOT)
        from model import MiniVAE

        ckpt_path = self.ckpt_var.get().strip()
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            ch = config.get("image_channels", 3)
            lat = config.get("latent_channels", 32)

            self.model = MiniVAE(
                latent_channels=lat,
                image_channels=ch,
                output_channels=ch,
                encoder_channels=64,
                decoder_channels=(256, 128, 64),
                encoder_time_downscale=(False, False, False),
                decoder_time_upscale=(False, False, False),
            ).cuda()
            sd = ckpt["model"] if "model" in ckpt else ckpt
            self.model.load_state_dict(sd, strict=False)
            self.model.eval()
            step = ckpt.get("global_step", "?")
            pc = sum(p.numel() for p in self.model.parameters())
            self.status_label.config(
                text=f"Loaded: {ch}ch, {lat} latent, step {step}, {pc:,} params")
        except Exception as e:
            self.status_label.config(text=f"Error: {e}")

    @torch.no_grad()
    def run_inference(self):
        if self.model is None:
            self.status_label.config(text="Load a model first")
            return

        import torch

        input_path = self.input_var.get().strip()
        if not input_path:
            self.status_label.config(text="Set an image or directory path")
            return

        # Collect images
        img_paths = []
        if os.path.isfile(input_path):
            img_paths = [input_path]
        elif os.path.isdir(input_path):
            exts = {".png", ".jpg", ".jpeg", ".bmp"}
            img_paths = sorted(
                os.path.join(input_path, f) for f in os.listdir(input_path)
                if os.path.splitext(f)[1].lower() in exts)[:16]

        if not img_paths:
            self.status_label.config(text="No images found")
            return

        ch = self.model.image_channels

        # Load and process
        pairs = []
        for p in img_paths:
            img = Image.open(p).convert("RGB")
            img = img.resize((640, 360), Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
            if ch > 3:
                # Pad with zeros for extra channels
                t = torch.cat([t, torch.zeros(ch - 3, 360, 640)], dim=0)
            inp = t.unsqueeze(0).unsqueeze(0).cuda()  # (1, 1, C, H, W)
            recon, _ = self.model(inp)
            rc = recon[0, -1, :3].clamp(0, 1).cpu().numpy()  # take RGB
            gt = arr.transpose(2, 0, 1)  # (3, H, W)

            gt_img = (gt.transpose(1, 2, 0) * 255).astype(np.uint8)
            rc_img = (rc.transpose(1, 2, 0) * 255).astype(np.uint8)
            pair = np.concatenate([gt_img, np.full((360, 4, 3), 14, dtype=np.uint8),
                                   rc_img], axis=1)
            pairs.append(pair)

        # Stack vertically (up to 16)
        if len(pairs) == 1:
            grid = pairs[0]
        else:
            gap = np.full((4, pairs[0].shape[1], 3), 14, dtype=np.uint8)
            rows = []
            for i in range(0, len(pairs), 4):
                chunk = pairs[i:i+4]
                row = np.concatenate(
                    [np.concatenate([c, gap], axis=0) for c in chunk][:-1] + [chunk[-1]],
                    axis=0)
                rows.append(row)
            if len(rows) > 1:
                max_w = max(r.shape[1] for r in rows)
                padded = []
                for r in rows:
                    if r.shape[1] < max_w:
                        pad = np.full((r.shape[0], max_w - r.shape[1], 3), 14, dtype=np.uint8)
                        r = np.concatenate([r, pad], axis=1)
                    padded.append(r)
                vgap = np.full((4, max_w, 3), 14, dtype=np.uint8)
                grid = np.concatenate(
                    sum([[r, vgap] for r in padded], [])[:-1], axis=0)
            else:
                grid = rows[0]

        pil_img = Image.fromarray(grid)
        # Scale to fit
        max_w = 1000
        max_h = 600
        scale = min(max_w / pil_img.width, max_h / pil_img.height, 1.0)
        if scale < 1.0:
            pil_img = pil_img.resize(
                (int(pil_img.width * scale), int(pil_img.height * scale)),
                Image.BILINEAR)

        self._preview_photo = ImageTk.PhotoImage(pil_img)
        self.preview_label.config(image=self._preview_photo)
        self.status_label.config(text=f"Inference: {len(pairs)} images")


# -- Convert Tab ---------------------------------------------------------------
class ConvertTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Checkpoint Converter", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        tk.Label(top, text="Inflate a Stage 1 (static) checkpoint into a "
                 "Stage 2 (temporal) checkpoint.\nSpatial weights transfer, "
                 "temporal weights initialize fresh.",
                 bg=BG_PANEL, fg=FG_DIM, font=FONT_SMALL,
                 justify="left").pack(anchor="w", pady=(5, 10))

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(5, 0))
        f, self.src_var = make_float(row1, "Source (Stage 1 checkpoint)",
            os.path.join(PROJECT_ROOT, "synthyper_logs", "latest.pt"), width=50)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        make_btn(row1, "Browse", self._browse_src, BLUE, width=8).pack(
            side="left", pady=(15, 0))

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.dst_var = make_float(row2, "Output (Stage 2 checkpoint)",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "converted.pt"), width=50)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        make_btn(row2, "Browse", self._browse_dst, BLUE, width=8).pack(
            side="left", pady=(15, 0))

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.latent_var = make_spin(row3, "Latent ch", default=32, width=6)
        f.pack(side="left", padx=(0, 10))

        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Convert", self._convert, GREEN).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Verify", self._verify, ACCENT).pack(side="left")

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)

    def _browse_src(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            filetypes=[("Checkpoints", "*.pt"), ("All", "*.*")])
        if path:
            self.src_var.set(path)

    def _browse_dst(self):
        from tkinter import filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".pt",
            filetypes=[("Checkpoints", "*.pt"), ("All", "*.*")])
        if path:
            self.dst_var.set(path)

    def _log(self, text):
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)

    def _convert(self):
        self.log.delete("1.0", tk.END)
        src = self.src_var.get().strip()
        dst = self.dst_var.get().strip()
        lat = self.latent_var.get()

        if not src or not os.path.exists(src):
            self._log(f"Source not found: {src}")
            return

        os.makedirs(os.path.dirname(dst), exist_ok=True)

        self._log(f"Loading source: {src}")
        try:
            ckpt = torch.load(src, map_location="cpu", weights_only=False)
            src_sd = ckpt["model"] if "model" in ckpt else ckpt
            src_config = ckpt.get("config", {})
            src_step = ckpt.get("global_step", 0)
            self._log(f"  Step: {src_step}")
            self._log(f"  Config: {src_config}")
        except Exception as e:
            self._log(f"  Error: {e}")
            return

        # Build temporal model
        self._log(f"\nBuilding temporal model (latent_ch={lat})...")
        sys.path.insert(0, PROJECT_ROOT)
        from model import MiniVAE
        temporal_model = MiniVAE(
            latent_channels=lat,
            image_channels=3,
            output_channels=3,
            encoder_channels=64,
            decoder_channels=(256, 128, 64),
            encoder_time_downscale=(True, True, False),
            decoder_time_upscale=(False, True, True),
        )
        pc = temporal_model.param_count()
        self._log(f"  Params: {pc['total']:,}")
        self._log(f"  t_downscale={temporal_model.t_downscale}, "
                  f"t_upscale={temporal_model.t_upscale}")

        # Load spatial weights — filter out size mismatches
        target_sd = temporal_model.state_dict()
        loaded, skipped_size, skipped_missing = 0, 0, 0
        for k, v in src_sd.items():
            if k in target_sd:
                if v.shape == target_sd[k].shape:
                    target_sd[k] = v
                    loaded += 1
                else:
                    skipped_size += 1
                    self._log(f"  Size mismatch: {k} "
                              f"{list(v.shape)} -> {list(target_sd[k].shape)}")
            else:
                skipped_missing += 1
        temporal_model.load_state_dict(target_sd)
        new_keys = len(target_sd) - loaded - skipped_size
        self._log(f"\nWeight transfer:")
        self._log(f"  Loaded: {loaded}")
        self._log(f"  Size mismatch (reinit): {skipped_size}")
        self._log(f"  New temporal keys: {new_keys}")
        if skipped_missing:
            self._log(f"  Unexpected in source: {skipped_missing}")

        # Save
        out_ckpt = {
            "model": temporal_model.state_dict(),
            "optimizer": None,
            "global_step": 0,
            "config": {
                "latent_channels": lat,
                "image_channels": 3,
                "output_channels": 3,
                "encoder_channels": 64,
                "decoder_channels": "256,128,64",
                "temporal": True,
                "synthyper_stage": 2,
                "converted_from": src,
                "converted_from_step": src_step,
            },
        }
        torch.save(out_ckpt, dst)
        size_mb = os.path.getsize(dst) / 1e6
        self._log(f"\nSaved: {dst} ({size_mb:.1f} MB)")
        self._log("Done. Use this as --resume for Video Training.")

    def _verify(self):
        """Verify a converted checkpoint loads correctly."""
        self.log.delete("1.0", tk.END)
        dst = self.dst_var.get().strip()
        if not dst or not os.path.exists(dst):
            self._log(f"File not found: {dst}")
            return

        self._log(f"Loading: {dst}")
        try:
            ckpt = torch.load(dst, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            step = ckpt.get("global_step", 0)
            self._log(f"  Step: {step}")
            self._log(f"  Config: {config}")

            sd = ckpt["model"]
            # Check key shapes
            checks = [
                ("encoder.0.weight", None),
                ("encoder.17.weight", None),
                ("decoder.1.weight", None),
                ("decoder.22.weight", None),
            ]
            self._log("\nKey shapes:")
            for k, _ in checks:
                if k in sd:
                    self._log(f"  {k}: {list(sd[k].shape)}")
                else:
                    self._log(f"  {k}: MISSING")

            # Test forward pass
            self._log("\nTest forward pass...")
            sys.path.insert(0, PROJECT_ROOT)
            from model import MiniVAE
            lat = config.get("latent_channels", 32)
            model = MiniVAE(
                latent_channels=lat, image_channels=3, output_channels=3,
                encoder_channels=64, decoder_channels=(256, 128, 64),
                encoder_time_downscale=(True, True, False),
                decoder_time_upscale=(False, True, True),
            )
            model.load_state_dict(sd, strict=False)
            model.eval()

            x = torch.randn(1, 8, 3, 64, 64)
            with torch.no_grad():
                recon, latent = model(x)
            self._log(f"  Input:  {list(x.shape)}")
            self._log(f"  Latent: {list(latent.shape)}")
            self._log(f"  Recon:  {list(recon.shape)}")
            self._log("\nVerification PASSED")

        except Exception as e:
            import traceback
            self._log(f"  Error: {e}")
            traceback.print_exc()


# -- Video Generator Tab -------------------------------------------------------
class VideoGenTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.gen = None
        self._preview_photos = []
        self._video_frames = []
        self._video_playing = False
        self._video_idx = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Video Generator (Stage 2)", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.T_var = make_spin(row1, "Frames (T)", default=24, width=6)
        f.pack(side="left", padx=(0, 10))
        f, self.bank_var = make_spin(row1, "Bank size", default=5000, width=6)
        f.pack(side="left", padx=(0, 10))
        f, self.layers_var = make_spin(row1, "Layers", default=128, width=6)
        f.pack(side="left")

        # Motion controls
        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.pan_str = make_slider(row2, "Pan", 0, 1, 0.5)
        f.pack(side="left", padx=(0, 5))
        f, self.motion_str = make_slider(row2, "Motion", 0, 1, 0.4)
        f.pack(side="left", padx=(0, 5))

        # Checkboxes
        row2b = tk.Frame(top, bg=BG_PANEL)
        row2b.pack(fill="x", pady=(2, 0))
        self.physics_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2b, text="Physics",
                       variable=self.physics_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.rotation_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2b, text="Rotation",
                       variable=self.rotation_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.zoom_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2b, text="Zoom",
                       variable=self.zoom_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.fade_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2b, text="Fade",
                       variable=self.fade_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.viewport_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2b, text="Viewport",
                       variable=self.viewport_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.fluid_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row2b, text="Fluid",
                       variable=self.fluid_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")

        # Viewport + fluid sliders
        row2c = tk.Frame(top, bg=BG_PANEL)
        row2c.pack(fill="x", pady=(2, 0))
        f, self.vp_pan_str = make_slider(row2c, "VP Pan", 0, 1, 0.3)
        f.pack(side="left", padx=(0, 5))
        f, self.vp_zoom_str = make_slider(row2c, "VP Zoom", 0, 0.5, 0.15)
        f.pack(side="left", padx=(0, 5))
        f, self.vp_rot_str = make_slider(row2c, "VP Rot", 0, 1, 0.2)
        f.pack(side="left", padx=(0, 5))
        f, self.fluid_str = make_slider(row2c, "Fluid", 0, 3, 1.0)
        f.pack(side="left")

        # Buttons
        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        make_btn(row3, "Generate 1", self.gen_video, GREEN).pack(
            side="left", padx=(0, 5))
        make_btn(row3, "Generate 8 Grid", self.gen_grid, ACCENT).pack(
            side="left", padx=(0, 5))
        make_btn(row3, "Build Banks", self.build_banks, BLUE).pack(
            side="left", padx=(0, 5))

        row3b = tk.Frame(top, bg=BG_PANEL)
        row3b.pack(fill="x", pady=(2, 0))
        make_btn(row3b, "Build Pool", self.build_pool, GREEN).pack(
            side="left", padx=(0, 5))
        make_btn(row3b, "Save Pool", self.save_pool, BLUE).pack(
            side="left", padx=(0, 5))
        make_btn(row3b, "Load Pool", self.load_pool, BLUE).pack(
            side="left", padx=(0, 5))

        row3c = tk.Frame(top, bg=BG_PANEL)
        row3c.pack(fill="x", pady=(2, 0))
        make_btn(row3c, "Empty Pool", self.empty_pool, RED).pack(
            side="left", padx=(0, 5))
        make_btn(row3c, "Disco Pool", self.disco_pool, "#dd44dd").pack(
            side="left")

        self.status = tk.Label(top, text="Ready", bg=BG_PANEL, fg=FG_DIM,
                                font=FONT_SMALL)
        self.status.pack(fill="x", pady=(5, 0))

        # Preview — shows first frame of generated video
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(fill="both", expand=True, pady=5)

    def _get_gen(self):
        if self.gen is None:
            sys.path.insert(0, PROJECT_ROOT)
            from synthyper.generator import SynthyperGenerator
            self.gen = SynthyperGenerator(
                360, 640, device="cuda",
                bank_size=self.bank_var.get(),
                n_base_layers=self.layers_var.get(),
            )
            # Try loading from bank dir
            bank_dir = os.path.join(SYNTHYPER_ROOT, "bank")
            if os.path.isdir(bank_dir):
                bank_files = [f for f in os.listdir(bank_dir)
                              if f.startswith("shapes_") and f.endswith(".pt")]
                if bank_files:
                    self.gen.setup_dynamic_bank(bank_dir,
                        working_size=self.bank_var.get())
        return self.gen

    def build_banks(self):
        self.gen = None  # force recreate with current settings
        gen = self._get_gen()
        self.status.config(text="Building banks...")
        self.update()
        def _build():
            gen.build_banks()
            self.after(0, lambda: self.status.config(
                text=f"Banks ready: {gen.bank_size} shapes"))
        threading.Thread(target=_build, daemon=True).start()

    def _get_seq_kwargs(self):
        return dict(
            use_physics=self.physics_var.get(),
            use_rotation=self.rotation_var.get(),
            use_zoom=self.zoom_var.get(),
            use_fade=self.fade_var.get(),
            use_viewport=self.viewport_var.get(),
            use_fluid=self.fluid_var.get(),
            pan_strength=self.pan_str.get(),
            motion_strength=self.motion_str.get(),
            viewport_pan=self.vp_pan_str.get(),
            viewport_zoom=self.vp_zoom_str.get(),
            viewport_rotation=self.vp_rot_str.get(),
            fluid_strength=self.fluid_str.get(),
        )

    def build_pool(self):
        gen = self._get_gen()
        if gen.base_layers is None:
            gen.build_base_layers()
        T = self.T_var.get()
        self.status.config(text=f"Building motion pool T={T}...")
        self.update()
        def _build():
            gen.build_motion_pool(n_clips=200, T=T, **self._get_seq_kwargs())
            self.after(0, lambda: self.status.config(
                text=f"Pool ready: {gen.motion_pool_stats()}"))
        threading.Thread(target=_build, daemon=True).start()

    def save_pool(self):
        gen = self._get_gen()
        pool_path = os.path.join(SYNTHYPER_ROOT, "bank", "motion_pool.json")
        os.makedirs(os.path.dirname(pool_path), exist_ok=True)
        gen.save_motion_pool(pool_path)
        self.status.config(text=f"Saved pool to {pool_path}")

    def load_pool(self):
        gen = self._get_gen()
        bank_dir = os.path.join(SYNTHYPER_ROOT, "bank")
        gen.load_motion_pool(bank_dir)
        stats = gen.motion_pool_stats()
        if stats:
            self.status.config(text=f"Loaded pool: {stats['count']} recipes")
        else:
            self.status.config(text="No recipes found in bank/")

    def empty_pool(self):
        """Delete all recipe files and clear pool from memory."""
        bank_dir = os.path.join(SYNTHYPER_ROOT, "bank")
        if os.path.isdir(bank_dir):
            for f in os.listdir(bank_dir):
                if f.startswith("recipes_") and f.endswith(".json"):
                    os.remove(os.path.join(bank_dir, f))
        gen = self._get_gen()
        gen._recipe_pool = []
        self.status.config(text="Recipe pool emptied")

    def disco_pool(self):
        """Build recipes with randomized parameters for each recipe."""
        gen = self._get_gen()
        if gen.base_layers is None:
            gen.build_base_layers()

        n = 200
        self.status.config(text=f"Disco: building {n} randomized recipes...")
        self.update()

        def _disco():
            T = self.T_var.get()
            for i in range(n):
                # Randomize all motion params per recipe
                kw = {
                    "use_physics": torch.rand(1).item() > 0.3,
                    "use_rotation": torch.rand(1).item() > 0.3,
                    "use_zoom": torch.rand(1).item() > 0.3,
                    "use_fade": torch.rand(1).item() > 0.3,
                    "use_viewport": torch.rand(1).item() > 0.3,
                    "use_fluid": torch.rand(1).item() > 0.7,
                    "pan_strength": torch.rand(1).item() * 0.8,
                    "motion_strength": torch.rand(1).item() * 0.6,
                    "viewport_pan": torch.rand(1).item() * 0.5,
                    "viewport_zoom": torch.rand(1).item() * 0.3,
                    "viewport_rotation": torch.rand(1).item() * 0.4,
                    "fluid_strength": torch.rand(1).item() * 2.0,
                }
                # Also randomize generator params for this recipe
                gen.shape_probs = torch.rand(len(gen.shape_probs), device=gen.device)
                gen.shape_probs = gen.shape_probs / gen.shape_probs.sum()
                gen.texture_probs = torch.rand(len(gen.texture_probs), device=gen.device)
                gen.texture_probs = gen.texture_probs / gen.texture_probs.sum()
                # Bias templates toward structured
                tw = torch.rand(len(gen.template_names), device=gen.device)
                tw[0] = tw[0] * 0.1
                gen.template_probs = tw / tw.sum()

                recipe = gen._generate_recipe(T=T, **kw)
                gen._recipe_pool.append(recipe)

                if (i + 1) % 50 == 0:
                    print(f"  disco recipes [{i+1}/{n}]", flush=True)

            gen._motion_pool_T = T
            self.after(0, lambda: self.status.config(
                text=f"Disco pool: {len(gen._recipe_pool)} recipes"))

        threading.Thread(target=_disco, daemon=True).start()

    def gen_video(self):
        # Stop any existing playback
        self._video_playing = False

        gen = self._get_gen()
        if gen.base_layers is None:
            gen.build_base_layers()

        T = self.T_var.get()
        self.status.config(text=f"Generating T={T} clip...")
        self.update()

        with torch.no_grad():
            clip = gen.generate_sequence(
                1, T=T,
                use_physics=self.physics_var.get(),
                use_rotation=self.rotation_var.get(),
                use_zoom=self.zoom_var.get(),
                use_fade=self.fade_var.get(),
                use_viewport=self.viewport_var.get(),
                use_fluid=self.fluid_var.get(),
                pan_strength=self.pan_str.get(),
                motion_strength=self.motion_str.get(),
                viewport_pan=self.vp_pan_str.get(),
                viewport_zoom=self.vp_zoom_str.get(),
                viewport_rotation=self.vp_rot_str.get(),
                fluid_strength=self.fluid_str.get(),
            )  # (1, T, 3, H, W)

        # Convert to PIL frames for inline playback
        scale = min(700 / gen.W, 400 / gen.H, 1.0)
        self._video_frames = []
        for t in range(T):
            arr = (clip[0, t].permute(1, 2, 0).cpu().numpy() * 255
                   ).clip(0, 255).astype(np.uint8)
            pil = Image.fromarray(arr)
            if scale < 1.0:
                pil = pil.resize((int(gen.W * scale), int(gen.H * scale)),
                                 Image.BILINEAR)
            self._video_frames.append(ImageTk.PhotoImage(pil))

        self._video_idx = 0
        self._play_gen = getattr(self, '_play_gen', 0) + 1
        self.status.config(text=f"Playing T={T} clip (looping)")
        self._play_video_loop(self._play_gen)

    def gen_grid(self):
        """Generate 8 clips, tile into a 4x2 grid, play inline."""
        self._video_playing = False

        gen = self._get_gen()
        if gen.base_layers is None:
            gen.build_base_layers()

        T = self.T_var.get()
        self.status.config(text=f"Generating 8 clips T={T}...")
        self.update()

        with torch.no_grad():
            clips = gen.generate_sequence(
                8, T=T,
                use_physics=self.physics_var.get(),
                use_rotation=self.rotation_var.get(),
                use_zoom=self.zoom_var.get(),
                use_fade=self.fade_var.get(),
                use_viewport=self.viewport_var.get(),
                use_fluid=self.fluid_var.get(),
                pan_strength=self.pan_str.get(),
                motion_strength=self.motion_str.get(),
                viewport_pan=self.vp_pan_str.get(),
                viewport_zoom=self.vp_zoom_str.get(),
                viewport_rotation=self.vp_rot_str.get(),
                fluid_strength=self.fluid_str.get(),
            )  # (8, T, 3, H, W)

        # Build per-frame grids: shrink each clip to 1/4 size, tile 4x2
        H, W = gen.H, gen.W
        sh, sw = H // 2, W // 2
        gap = 2
        grid_w = sw * 4 + gap * 3
        grid_h = sh * 2 + gap

        self._video_frames = []
        for ti in range(T):
            grid = np.full((grid_h, grid_w, 3), 14, dtype=np.uint8)
            for ci in range(8):
                frame = (clips[ci, ti].permute(1, 2, 0).cpu().numpy() * 255
                         ).clip(0, 255).astype(np.uint8)
                small = np.array(Image.fromarray(frame).resize((sw, sh),
                                 Image.BILINEAR))
                r, c = ci // 4, ci % 4
                y = r * (sh + gap)
                x = c * (sw + gap)
                grid[y:y+sh, x:x+sw] = small

            pil = Image.fromarray(grid)
            scale = min(700 / grid_w, 400 / grid_h, 1.0)
            if scale < 1.0:
                pil = pil.resize((int(grid_w * scale), int(grid_h * scale)),
                                 Image.BILINEAR)
            self._video_frames.append(ImageTk.PhotoImage(pil))

        self._video_idx = 0
        self._play_gen = getattr(self, '_play_gen', 0) + 1
        self.status.config(text=f"Playing 8-clip grid T={T} (looping)")
        self._play_video_loop(self._play_gen)

    def _play_video_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        self._video_idx = self._video_idx % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[self._video_idx])
        self._video_idx += 1
        self.after(33, self._play_video_loop, self._play_gen)


# -- Video Training Tab --------------------------------------------------------
class VideoTrainTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._video_frames = []
        self._video_playing = False
        self._video_idx = 0
        self._preview_photo = None
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Video Training (Stage 2)", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.lr_var = make_float(row1, "LR", "2e-4")
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row1, "Batch", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.T_var = make_spin(row1, "T (frames)", default=24)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row1, "Total steps", default=30000)
        f.pack(side="left", padx=(0, 10))
        f, self.prec_var = make_float(row1, "Precision", "bf16")
        f.pack(side="left")

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.w_mse_var = make_float(row2, "w_mse", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_lpips_var = make_float(row2, "w_lpips", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_temp_var = make_float(row2, "w_temporal", 2.0)
        f.pack(side="left", padx=(0, 10))
        f, self.bank_var = make_spin(row2, "Bank size", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.layers_var = make_spin(row2, "Layers", default=128)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.log_every_var = make_spin(row3, "Log every", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.save_every_var = make_spin(row3, "Save every", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every_var = make_spin(row3, "Preview every", default=100)
        f.pack(side="left", padx=(0, 10))
        f, self.logdir_var = make_float(row3, "Log dir", "synthyper_video_logs")
        f.pack(side="left", padx=(0, 10))
        f, self.resume_var = make_float(row3, "Resume",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "converted.pt"))
        f.pack(side="left")

        row4 = tk.Frame(top, bg=BG_PANEL)
        row4.pack(fill="x", pady=(5, 0))
        self.use_latest_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row4, text="Resume from latest.pt",
                       variable=self.use_latest_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, activebackground=BG_PANEL,
                       font=FONT, command=self._toggle_latest).pack(side="left")
        self.fresh_opt_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row4, text="Fresh optimizer",
                       variable=self.fresh_opt_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, activebackground=BG_PANEL,
                       font=FONT).pack(side="left")

        btn_row = tk.Frame(top, bg=BG_PANEL)
        btn_row.pack(fill="x", pady=(10, 0))
        make_btn(btn_row, "Train", self.start, GREEN).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Stop (save)", self.stop_save, BLUE).pack(
            side="left", padx=(0, 5))
        make_btn(btn_row, "Kill", self.kill, RED).pack(side="left", padx=(0, 5))
        self.disco_var = tk.BooleanVar(value=False)
        tk.Checkbutton(btn_row, text="Disco Quadrant", variable=self.disco_var,
                       bg=BG_PANEL, fg=FG, selectcolor=BG_INPUT,
                       activebackground=BG_PANEL, activeforeground=FG,
                       font=FONT_SMALL).pack(side="left")

        # Preview
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(pady=5)
        self._preview_photo = None

        # Log
        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        self._check_preview()

    def _toggle_latest(self):
        if self.use_latest_var.get():
            logdir = self.logdir_var.get()
            self.resume_var.set(os.path.join(PROJECT_ROOT, logdir, "latest.pt"))
            self.fresh_opt_var.set(False)

    def start(self):
        cmd = [VENV_PYTHON, "-m", "synthyper.train_video",
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--T", str(self.T_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--precision", self.prec_var.get(),
               "--w-mse", self.w_mse_var.get(),
               "--w-lpips", self.w_lpips_var.get(),
               "--w-temporal", self.w_temp_var.get(),
               "--bank-size", str(self.bank_var.get()),
               "--n-layers", str(self.layers_var.get()),
               "--log-every", str(self.log_every_var.get()),
               "--save-every", str(self.save_every_var.get()),
               "--preview-every", str(self.preview_every_var.get()),
               "--logdir", self.logdir_var.get()]
        resume = self.resume_var.get().strip()
        if resume:
            cmd += ["--resume", resume]
        if self.fresh_opt_var.get():
            cmd += ["--fresh-opt"]
        if self.disco_var.get():
            cmd.append("--disco")
        self.runner.run(cmd, cwd=PROJECT_ROOT)

    def stop_save(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()

    def _check_preview(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        preview = os.path.join(logdir, "preview_latest.mp4")
        if os.path.exists(preview):
            try:
                mtime = os.path.getmtime(preview)
                if not hasattr(self, '_last_mtime') or mtime != self._last_mtime:
                    self._last_mtime = mtime
                    self._video_playing = False
                    # Decode ALL frames for inline playback
                    probe = subprocess.run(
                        ["ffprobe", "-v", "quiet", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", preview],
                        capture_output=True, text=True)
                    parts = probe.stdout.strip().split(",")
                    if len(parts) >= 2:
                        w, h = int(parts[0]), int(parts[1])
                        cmd = ["ffmpeg", "-v", "quiet", "-i", preview,
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                        raw = subprocess.run(cmd, capture_output=True).stdout
                        fs = w * h * 3
                        n = len(raw) // fs
                        if n > 0:
                            scale = min(700 / w, 300 / h, 1.0)
                            dw = int(w * scale) if scale < 1 else w
                            dh = int(h * scale) if scale < 1 else h
                            self._video_frames = []
                            for fi in range(n):
                                arr = np.frombuffer(
                                    raw[fi*fs:(fi+1)*fs],
                                    dtype=np.uint8).reshape(h, w, 3)
                                pil = Image.fromarray(arr)
                                if scale < 1:
                                    pil = pil.resize((dw, dh), Image.BILINEAR)
                                self._video_frames.append(
                                    ImageTk.PhotoImage(pil))
                            self._video_idx = 0
                            self._play_gen = getattr(self, '_play_gen', 0) + 1
                            self._play_preview_loop(self._play_gen)
            except Exception:
                pass
        self.after(5000, self._check_preview)

    def _play_preview_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        self._video_idx = self._video_idx % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[self._video_idx])
        self._video_idx += 1
        self.after(33, self._play_preview_loop, self._play_gen)


# -- Chunked video inference helper --------------------------------------------
CHUNK_SIZE = 24  # frames per chunk for VAE inference (must be multiple of 4)

@torch.no_grad()
def chunked_vae_inference(model, x, chunk_size=CHUNK_SIZE, amp_dtype=torch.bfloat16):
    """Run VAE encode+decode in chunks to avoid OOM on long sequences.

    Args:
        model: MiniVAE with temporal enabled
        x: (1, T, C, H, W) input tensor on GPU
        chunk_size: frames per chunk
        amp_dtype: autocast dtype

    Returns:
        recon: (1, T_out, C, H, W) reconstruction
        latent: (1, T_lat, C, H_lat, W_lat) latent
    """
    T = x.shape[1]
    if T <= chunk_size:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon, latent = model(x)
        return recon, latent

    # Process in chunks
    all_recon = []
    all_latent = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = x[:, start:end]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            rc, lat = model(chunk)
        all_recon.append(rc.float().cpu())
        all_latent.append(lat.float().cpu())
        del rc, lat
        torch.cuda.empty_cache()

    recon = torch.cat(all_recon, dim=1)
    latent = torch.cat(all_latent, dim=1)
    return recon, latent


@torch.no_grad()
def chunked_flatten_inference(vae, bottleneck, x, chunk_size=CHUNK_SIZE,
                               amp_dtype=torch.bfloat16):
    """Run VAE encode → flatten/deflatten → VAE decode in chunks.

    Returns:
        recon_vae: (1, T_out, C, H, W) VAE-only reconstruction
        recon_flat: (1, T_out, C, H, W) VAE+flatten reconstruction
        latent: (1, T_lat, C, H_lat, W_lat) latent
    """
    T = x.shape[1]
    if T <= chunk_size:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon_vae, _ = vae(x)
            lat = vae.encode_video(x)
            B, Tp, C, Hl, Wl = lat.shape
            lat_flat = lat.reshape(B * Tp, C, Hl, Wl)
            lat_recon, _ = bottleneck(lat_flat)
            lat_recon = lat_recon.reshape(B, Tp, C, Hl, Wl)
            recon_flat = vae.decode_video(lat_recon)
        return recon_vae, recon_flat, lat

    all_vae = []
    all_flat = []
    all_lat = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk = x[:, start:end]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            rc_vae, _ = vae(chunk)
            lat = vae.encode_video(chunk)
            B, Tp, C, Hl, Wl = lat.shape
            lat_f = lat.reshape(B * Tp, C, Hl, Wl)
            lat_r, _ = bottleneck(lat_f)
            lat_r = lat_r.reshape(B, Tp, C, Hl, Wl)
            rc_flat = vae.decode_video(lat_r)

        all_vae.append(rc_vae.float().cpu())
        all_flat.append(rc_flat.float().cpu())
        all_lat.append(lat.float().cpu())
        del rc_vae, rc_flat, lat, lat_r, lat_f
        torch.cuda.empty_cache()

    return torch.cat(all_vae, dim=1), torch.cat(all_flat, dim=1), \
           torch.cat(all_lat, dim=1)


# -- Video Inference Tab -------------------------------------------------------
class VideoInferenceTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.model = None
        self._video_frames = []
        self._play_gen = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Video Inference (GT | Recon)", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.ckpt_var = make_float(row1, "Checkpoint",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "latest.pt"), width=50)
        f.pack(side="left", fill="x", expand=True, padx=(0, 10))
        make_btn(row1, "Load", self.load_model, GREEN, width=8).pack(
            side="left", pady=(15, 0))

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.T_var = make_spin(row2, "T (frames)", default=24, width=6)
        f.pack(side="left", padx=(0, 10))

        tk.Label(top, text="Feed synthetic video or mp4 file through the temporal VAE",
                 bg=BG_PANEL, fg=FG_DIM, font=FONT_SMALL).pack(anchor="w", pady=(5, 0))

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        make_btn(row3, "Test Synthetic", self.test_synthetic, ACCENT).pack(
            side="left", padx=(0, 5))
        make_btn(row3, "Test MP4 File", self.test_mp4, BLUE).pack(
            side="left")

        self.status = tk.Label(top, text="No model loaded", bg=BG_PANEL,
                                fg=FG_DIM, font=FONT_SMALL)
        self.status.pack(fill="x", pady=(5, 0))

        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(fill="both", expand=True, pady=5)

    def load_model(self):
        sys.path.insert(0, PROJECT_ROOT)
        from model import MiniVAE

        ckpt_path = self.ckpt_var.get().strip()
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)

        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            ch = config.get("image_channels", 3)
            lat = config.get("latent_channels", 32)
            temporal = config.get("temporal", True)

            if temporal:
                etd = (True, True, False)
                dtu = (False, True, True)
            else:
                etd = (False, False, False)
                dtu = (False, False, False)

            self.model = MiniVAE(
                latent_channels=lat, image_channels=ch, output_channels=ch,
                encoder_channels=64, decoder_channels=(256, 128, 64),
                encoder_time_downscale=etd, decoder_time_upscale=dtu,
            ).cuda()

            src_sd = ckpt["model"] if "model" in ckpt else ckpt
            target_sd = self.model.state_dict()
            loaded = 0
            for k, v in src_sd.items():
                if k in target_sd and v.shape == target_sd[k].shape:
                    target_sd[k] = v
                    loaded += 1
            self.model.load_state_dict(target_sd)
            self.model.eval()

            step = ckpt.get("global_step", "?")
            pc = sum(p.numel() for p in self.model.parameters())
            self.status.config(
                text=f"Loaded: {ch}ch, lat={lat}, temporal={temporal}, "
                     f"step {step}, {pc:,} params, {loaded} weights")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

    @torch.no_grad()
    def test_synthetic(self):
        if self.model is None:
            self.status.config(text="Load a model first")
            return

        sys.path.insert(0, PROJECT_ROOT)
        from synthyper.generator import SynthyperGenerator

        T = self.T_var.get()
        self.status.config(text=f"Generating T={T} synthetic clip...")
        self.update()

        gen = SynthyperGenerator(360, 640, device="cuda", bank_size=200,
                                  n_base_layers=64)
        gen.build_banks()

        clip = gen.generate_sequence(1, T=T)  # (1, T, 3, H, W)
        x = clip.cuda()

        recon, latent = chunked_vae_inference(self.model, x)
        recon = recon.cuda()

        T_out = recon.shape[1]
        T_in = x.shape[1]
        T_show = min(T_out, T_in)
        gt = x[0, T_in - T_show:].float().cpu().numpy()
        rc = recon[0, T_out - T_show:].clamp(0, 1).float().cpu().numpy()

        self.status.config(text=f"Input T={T_in}, Latent T'={latent.shape[1]}, "
                           f"Output T''={T_out}")

        self._show_video(gt, rc, T_show)

    @torch.no_grad()
    def test_mp4(self):
        if self.model is None:
            self.status.config(text="Load a model first")
            return

        from tkinter import filedialog
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mkv *.avi"), ("All", "*.*")])
        if not path:
            return

        T = self.T_var.get()
        self.status.config(text=f"Loading {os.path.basename(path)}...")
        self.update()

        # Decode T frames
        cmd = ["ffmpeg", "-v", "quiet", "-i", path,
               "-frames:v", str(T),
               "-vf", "scale=640:360",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        raw = subprocess.run(cmd, capture_output=True).stdout
        fs = 360 * 640 * 3
        n = min(len(raw) // fs, T)
        if n < 2:
            self.status.config(text="Not enough frames")
            return

        frames = np.frombuffer(raw[:n*fs], dtype=np.uint8).reshape(n, 360, 640, 3)
        clip = torch.from_numpy(frames.astype(np.float32) / 255.0
                                ).permute(0, 3, 1, 2).unsqueeze(0).cuda()

        ch = self.model.image_channels
        if ch > 3:
            clip = torch.cat([clip, torch.zeros(1, n, ch - 3, 360, 640,
                                                 device="cuda")], dim=2)

        recon, latent = chunked_vae_inference(self.model, clip)

        T_out = recon.shape[1]
        T_in = clip.shape[1]
        T_show = min(T_out, T_in)
        gt = clip[0, T_in - T_show:, :3].float().cpu().numpy()
        rc = recon[0, T_out - T_show:, :3].clamp(0, 1).float().cpu().numpy()

        self.status.config(text=f"Input T={T_in}, Latent T'={latent.shape[1]}, "
                           f"Output T''={T_out}")

        self._show_video(gt, rc, T_show)

    def _show_video(self, gt, rc, T_show):
        """Play GT|Recon side by side as inline video loop."""
        H, W = 360, 640
        sep = np.full((H, 4, 3), 14, dtype=np.uint8)
        frame_w = W * 2 + 4
        scale = min(700 / frame_w, 400 / H, 1.0)
        dw = int(frame_w * scale) if scale < 1 else frame_w
        dh = int(H * scale) if scale < 1 else H

        self._video_frames = []
        for t in range(T_show):
            g = (gt[t].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            r = (rc[t].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            frame = np.concatenate([g, sep, r], axis=1)
            pil = Image.fromarray(frame)
            if scale < 1:
                pil = pil.resize((dw, dh), Image.BILINEAR)
            self._video_frames.append(ImageTk.PhotoImage(pil))

        self._play_gen += 1
        self._play_video_loop(self._play_gen)

    def _play_video_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        idx = getattr(self, '_video_idx', 0) % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[idx])
        self._video_idx = idx + 1
        self.after(33, self._play_video_loop, self._play_gen)


# -- 9ch Training Tab ----------------------------------------------------------
class NineChTrainTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._video_frames = []
        self._play_gen = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="9ch Training (Stage 3)", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.lr_var = make_float(row1, "LR", "2e-4")
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row1, "Batch", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.T_var = make_spin(row1, "T", default=24)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row1, "Steps", default=30000)
        f.pack(side="left", padx=(0, 10))
        f, self.prec_var = make_float(row1, "Precision", "bf16")
        f.pack(side="left")

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.w_rgb = make_float(row2, "w_rgb", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_depth = make_float(row2, "w_depth", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_flow = make_float(row2, "w_flow", 0.3)
        f.pack(side="left", padx=(0, 10))
        f, self.w_sem = make_float(row2, "w_sem", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_temp = make_float(row2, "w_temp", 2.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_lpips = make_float(row2, "w_lpips", 0.5)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.log_every = make_spin(row3, "Log", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.save_every = make_spin(row3, "Save", default=5000)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every = make_spin(row3, "Preview", default=100)
        f.pack(side="left", padx=(0, 10))
        f, self.logdir_var = make_float(row3, "Log dir", "synthyper_9ch_logs")
        f.pack(side="left", padx=(0, 10))
        f, self.resume_var = make_float(row3, "Resume",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "latest.pt"))
        f.pack(side="left")

        row4 = tk.Frame(top, bg=BG_PANEL)
        row4.pack(fill="x", pady=(5, 0))
        self.fresh_opt_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row4, text="Fresh optimizer",
                       variable=self.fresh_opt_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT).pack(side="left")
        self.use_latest_var = tk.BooleanVar(value=False)
        tk.Checkbutton(row4, text="Resume from latest.pt",
                       variable=self.use_latest_var, bg=BG_PANEL, fg=FG,
                       selectcolor=BG_INPUT, font=FONT,
                       command=self._toggle_latest).pack(side="left")

        btn = tk.Frame(top, bg=BG_PANEL)
        btn.pack(fill="x", pady=(10, 0))
        make_btn(btn, "Train", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn, "Stop (save)", self.stop_save, BLUE).pack(side="left", padx=(0, 5))
        make_btn(btn, "Kill", self.kill, RED).pack(side="left")

        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(pady=5)

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        self._check_preview()

    def _toggle_latest(self):
        if self.use_latest_var.get():
            self.resume_var.set(os.path.join(PROJECT_ROOT,
                self.logdir_var.get(), "latest.pt"))
            self.fresh_opt_var.set(False)

    def start(self):
        cmd = [VENV_PYTHON, "-m", "synthyper.train_9ch",
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--T", str(self.T_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--precision", self.prec_var.get(),
               "--w-rgb", self.w_rgb.get(),
               "--w-depth", self.w_depth.get(),
               "--w-flow", self.w_flow.get(),
               "--w-semantic", self.w_sem.get(),
               "--w-temporal", self.w_temp.get(),
               "--w-lpips", self.w_lpips.get(),
               "--log-every", str(self.log_every.get()),
               "--save-every", str(self.save_every.get()),
               "--preview-every", str(self.preview_every.get()),
               "--logdir", self.logdir_var.get()]
        resume = self.resume_var.get().strip()
        if resume:
            cmd += ["--resume", resume]
        if self.fresh_opt_var.get():
            cmd += ["--fresh-opt"]
        self.runner.run(cmd, cwd=PROJECT_ROOT)

    def stop_save(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()

    def _check_preview(self):
        logdir = os.path.join(PROJECT_ROOT, self.logdir_var.get())
        preview = os.path.join(logdir, "preview_latest.mp4")
        if os.path.exists(preview):
            try:
                mtime = os.path.getmtime(preview)
                if not hasattr(self, '_last_mtime') or mtime != self._last_mtime:
                    self._last_mtime = mtime
                    probe = subprocess.run(
                        ["ffprobe", "-v", "quiet", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", preview],
                        capture_output=True, text=True)
                    parts = probe.stdout.strip().split(",")
                    if len(parts) >= 2:
                        w, h = int(parts[0]), int(parts[1])
                        cmd = ["ffmpeg", "-v", "quiet", "-i", preview,
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                        raw = subprocess.run(cmd, capture_output=True).stdout
                        fs = w * h * 3
                        n = len(raw) // fs
                        if n > 0:
                            scale = min(700 / w, 250 / h, 1.0)
                            dw = int(w * scale) if scale < 1 else w
                            dh = int(h * scale) if scale < 1 else h
                            self._video_frames = []
                            for fi in range(n):
                                arr = np.frombuffer(raw[fi*fs:(fi+1)*fs],
                                    dtype=np.uint8).reshape(h, w, 3)
                                pil = Image.fromarray(arr)
                                if scale < 1:
                                    pil = pil.resize((dw, dh), Image.BILINEAR)
                                self._video_frames.append(ImageTk.PhotoImage(pil))
                            self._play_gen += 1
                            self._play_loop(self._play_gen)
            except Exception:
                pass
        self.after(5000, self._check_preview)

    def _play_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        idx = getattr(self, '_vidx', 0) % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[idx])
        self._vidx = idx + 1
        self.after(33, self._play_loop, self._play_gen)


# -- Flatten Experiment Tab -----------------------------------------------------
class FlattenTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._preview_photo = None
        self._last_mtime = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Flatten/Deflatten Experiment", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")
        tk.Label(top, text="Freeze VAE encoder+decoder. Train 1D kernel-1 conv "
                 "bottleneck in latent space.",
                 bg=BG_PANEL, fg=FG_DIM, font=FONT_SMALL,
                 justify="left").pack(anchor="w", pady=(5, 10))

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(5, 0))
        f, self.vae_ckpt = make_float(row1, "VAE checkpoint",
            os.path.join(PROJECT_ROOT, "synthyper_logs", "latest.pt"), width=50)
        f.pack(side="left", fill="x", expand=True)

        row1b = tk.Frame(top, bg=BG_PANEL)
        row1b.pack(fill="x", pady=(5, 0))
        f, self.resume_var = make_float(row1b, "Resume", "", width=50)
        f.pack(side="left", fill="x", expand=True)

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.bottleneck_ch = make_spin(row2, "Bottleneck ch", default=6)
        f.pack(side="left", padx=(0, 10))
        f, self.walk_var = make_float(row2, "Walk order", "raster")
        f.pack(side="left", padx=(0, 10))
        f, self.lr_var = make_float(row2, "LR", "1e-3")
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row2, "Batch", default=4)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row2, "Steps", default=10000)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.w_lat = make_float(row3, "w_latent", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_pix = make_float(row3, "w_pixel", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.log_every = make_spin(row3, "Log", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every = make_spin(row3, "Preview", default=200)
        f.pack(side="left")

        btn = tk.Frame(top, bg=BG_PANEL)
        btn.pack(fill="x", pady=(10, 0))
        make_btn(btn, "Train", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn, "Stop", self.stop, BLUE).pack(side="left", padx=(0, 5))
        make_btn(btn, "Kill", self.kill, RED).pack(side="left")

        # Preview: GT | VAE | Flatten
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(pady=5)

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        self._check_preview()

    def start(self):
        cmd = [VENV_PYTHON, "-m", "synthyper.flatten_experiment",
               "--vae-ckpt", self.vae_ckpt.get(),
               "--bottleneck-ch", str(self.bottleneck_ch.get()),
               "--walk-order", self.walk_var.get(),
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--w-latent", self.w_lat.get(),
               "--w-pixel", self.w_pix.get(),
               "--log-every", str(self.log_every.get()),
               "--preview-every", str(self.preview_every.get())]
        resume = self.resume_var.get().strip()
        if resume:
            cmd.extend(["--resume", resume])
        self.runner.run(cmd, cwd=PROJECT_ROOT)

    def stop(self):
        logdir = os.path.join(PROJECT_ROOT, "flatten_logs")
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()

    def _check_preview(self):
        preview = os.path.join(PROJECT_ROOT, "flatten_logs", "preview_latest.png")
        if os.path.exists(preview):
            try:
                mtime = os.path.getmtime(preview)
                if mtime != self._last_mtime:
                    self._last_mtime = mtime
                    img = Image.open(preview)
                    scale = min(900 / img.width, 400 / img.height, 1.0)
                    if scale < 1:
                        img = img.resize((int(img.width * scale),
                                          int(img.height * scale)),
                                         Image.BILINEAR)
                    self._preview_photo = ImageTk.PhotoImage(img)
                    self.preview_label.config(image=self._preview_photo)
            except Exception:
                pass
        self.after(5000, self._check_preview)


# -- Flatten Inference Tab -----------------------------------------------------
class FlattenInferenceTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.vae = None
        self.bottleneck = None
        self._preview_photo = None
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Flatten Inference (GT | VAE | Flatten)",
                 bg=BG_PANEL, fg=FG, font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.vae_ckpt = make_float(row1, "VAE checkpoint",
            os.path.join(PROJECT_ROOT, "synthyper_logs", "latest.pt"), width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 5))
        f, self.bn_ckpt = make_float(row1, "Bottleneck ckpt",
            os.path.join(PROJECT_ROOT, "flatten_logs", "latest.pt"), width=40)
        f.pack(side="left", fill="x", expand=True)

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.input_path = make_float(row2, "Image/folder (drop or browse)",
                                        "", width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 5))
        make_btn(row2, "Browse", self._browse_image, FG_DIM, width=7).pack(
            side="left", pady=(15, 0))

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        make_btn(row3, "Load", self.load_model, GREEN, width=8).pack(
            side="left", padx=(0, 10), pady=(0, 0))
        make_btn(row3, "Test Synthetic", self.test_synthetic, ACCENT).pack(
            side="left", padx=(0, 5))
        make_btn(row3, "Test Image", self.test_image, BLUE).pack(
            side="left")

        self.status = tk.Label(top, text="No model loaded", bg=BG_PANEL,
                                fg=FG_DIM, font=FONT_SMALL)
        self.status.pack(fill="x", pady=(5, 0))

        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(fill="both", expand=True, pady=5)

        # Enable drag-and-drop (files dropped onto the input field)
        self._setup_drop()

    def _setup_drop(self):
        """Try to enable tkdnd drag-and-drop. Falls back silently."""
        try:
            # tkinterdnd2 must be installed: pip install tkinterdnd2
            from tkinterdnd2 import DND_FILES
            # Need TkinterDnD root — check if available
            root = self.winfo_toplevel()
            if hasattr(root, 'drop_target_register'):
                self.drop_target_register(DND_FILES)
                self.dnd_bind('<<Drop>>', self._on_drop)
        except Exception:
            pass  # No drag-and-drop support — that's fine

    def _on_drop(self, event):
        path = event.data.strip().strip('{}')
        self.input_path.set(path)

    def _browse_image(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                       ("All", "*.*")])
        if path:
            self.input_path.set(path)

    def load_model(self):
        sys.path.insert(0, PROJECT_ROOT)
        from model import MiniVAE
        from synthyper.flatten_experiment import FlattenDeflatten

        try:
            # Load VAE
            vae_path = self.vae_ckpt.get().strip()
            if not os.path.isabs(vae_path):
                vae_path = os.path.join(PROJECT_ROOT, vae_path)
            ckpt = torch.load(vae_path, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            ch = config.get("image_channels", 3)
            lat = config.get("latent_channels", 32)

            self.vae = MiniVAE(
                latent_channels=lat, image_channels=ch, output_channels=ch,
                encoder_channels=64, decoder_channels=(256, 128, 64),
                encoder_time_downscale=(False, False, False),
                decoder_time_upscale=(False, False, False),
            ).cuda()
            src_sd = ckpt["model"] if "model" in ckpt else ckpt
            target_sd = self.vae.state_dict()
            for k, v in src_sd.items():
                if k in target_sd and v.shape == target_sd[k].shape:
                    target_sd[k] = v
            self.vae.load_state_dict(target_sd)
            self.vae.eval()
            self.vae.requires_grad_(False)

            # Probe latent dims
            with torch.no_grad():
                dummy = torch.randn(1, 1, ch, 360, 640, device="cuda")
                lat_d = self.vae.encode_video(dummy)
                _, _, lat_C, lat_H, lat_W = lat_d.shape
                del dummy, lat_d

            # Load bottleneck
            bn_path = self.bn_ckpt.get().strip()
            if not os.path.isabs(bn_path):
                bn_path = os.path.join(PROJECT_ROOT, bn_path)
            bn_ckpt = torch.load(bn_path, map_location="cpu", weights_only=False)
            bn_cfg = bn_ckpt.get("config", {})
            bn_ch = bn_cfg.get("bottleneck_channels", 6)
            walk = bn_cfg.get("walk_order", "raster")

            self.bottleneck = FlattenDeflatten(
                latent_channels=lat_C, bottleneck_channels=bn_ch,
                spatial_h=lat_H, spatial_w=lat_W, walk_order=walk,
            ).cuda()
            self.bottleneck.load_state_dict(bn_ckpt["bottleneck"])
            self.bottleneck.eval()

            self._image_channels = ch
            step = bn_ckpt.get("step", "?")
            self.status.config(
                text=f"VAE: {ch}ch lat={lat} | Bottleneck: {bn_ch}ch "
                     f"({lat_C}→{bn_ch}→{lat_C}), step {step}, "
                     f"walk={walk}")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

    @torch.no_grad()
    def test_synthetic(self):
        if self.vae is None or self.bottleneck is None:
            self.status.config(text="Load models first")
            return

        sys.path.insert(0, PROJECT_ROOT)
        from synthyper.generator import SynthyperGenerator

        self.status.config(text="Generating...")
        self.update()

        gen = SynthyperGenerator(360, 640, device="cuda", bank_size=200,
                                  n_base_layers=64)
        gen.build_banks()
        images = gen.generate(4)  # (4, 3, H, W)
        x = images.unsqueeze(1).cuda()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            recon_vae, _ = self.vae(x)
            lat = self.vae.encode_video(x).squeeze(1)
            lat_recon, _ = self.bottleneck(lat)
            recon_flat = self.vae.decode_video(lat_recon.unsqueeze(1))

        gt = images.cpu().numpy()
        rc_vae = recon_vae[:, -1, :3].clamp(0, 1).float().cpu().numpy()
        rc_flat = recon_flat[:, -1, :3].clamp(0, 1).float().cpu().numpy()
        self._display_grid(gt, rc_vae, rc_flat)
        self.status.config(text="GT | VAE | Flatten (synthetic)")

    @torch.no_grad()
    def test_image(self):
        """Test on a user-provided image file."""
        if self.vae is None or self.bottleneck is None:
            self.status.config(text="Load models first")
            return

        path = self.input_path.get().strip()
        if not path:
            # Fall back to file dialog
            from tkinter import filedialog
            path = filedialog.askopenfilename(
                filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                           ("All", "*.*")])
            if not path:
                return
            self.input_path.set(path)

        self.status.config(text=f"Loading {os.path.basename(path)}...")
        self.update()

        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((640, 360), Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)
            t = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)

            ch = getattr(self, '_image_channels', 3)
            if ch > 3:
                t = torch.cat([t, torch.zeros(ch - 3, 360, 640)], dim=0)

            x = t.unsqueeze(0).unsqueeze(0).cuda()  # (1, 1, C, H, W)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                recon_vae, _ = self.vae(x)
                lat = self.vae.encode_video(x).squeeze(1)
                lat_recon, _ = self.bottleneck(lat)
                recon_flat = self.vae.decode_video(lat_recon.unsqueeze(1))

            gt = t[:3].unsqueeze(0).numpy()  # (1, 3, H, W)
            rc_vae = recon_vae[:, -1, :3].clamp(0, 1).float().cpu().numpy()
            rc_flat = recon_flat[:, -1, :3].clamp(0, 1).float().cpu().numpy()
            self._display_grid(gt, rc_vae, rc_flat)
            self.status.config(text=f"GT | VAE | Flatten — {os.path.basename(path)}")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

    def _display_grid(self, gt, rc_vae, rc_flat):
        """Show GT | VAE | Flatten grid for 1-4 images."""
        H, W = 360, 640
        sep = np.full((H, 4, 3), 14, dtype=np.uint8)
        gap = np.full((4, W * 3 + 8, 3), 14, dtype=np.uint8)
        rows = []
        for i in range(min(4, len(gt))):
            g = (gt[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            v = (rc_vae[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            f = (rc_flat[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            row = np.concatenate([g, sep, v, sep, f], axis=1)
            rows.append(row)

        grid = np.concatenate(sum([[r, gap] for r in rows], [])[:-1], axis=0)
        pil = Image.fromarray(grid)
        scale = min(900 / pil.width, 500 / pil.height, 1.0)
        if scale < 1:
            pil = pil.resize((int(pil.width * scale), int(pil.height * scale)),
                             Image.BILINEAR)
        self._preview_photo = ImageTk.PhotoImage(pil)
        self.preview_label.config(image=self._preview_photo)


# -- Flatten Video Tab ---------------------------------------------------------
class FlattenVideoTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self._video_frames = []
        self._play_gen = 0
        self._video_idx = 0
        self._last_mtime = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Flatten Video Experiment", bg=BG_PANEL, fg=FG,
                 font=FONT_TITLE).pack(anchor="w")
        tk.Label(top, text="Freeze temporal VAE. Train per-frame 1D conv "
                 "bottleneck in latent space.",
                 bg=BG_PANEL, fg=FG_DIM, font=FONT_SMALL,
                 justify="left").pack(anchor="w", pady=(5, 10))

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(5, 0))
        f, self.vae_ckpt = make_float(row1, "Temporal VAE ckpt",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "latest.pt"),
            width=50)
        f.pack(side="left", fill="x", expand=True)

        row1b = tk.Frame(top, bg=BG_PANEL)
        row1b.pack(fill="x", pady=(5, 0))
        f, self.resume_var = make_float(row1b, "Resume", "", width=50)
        f.pack(side="left", fill="x", expand=True)

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.bottleneck_ch = make_spin(row2, "Bottleneck ch", default=6)
        f.pack(side="left", padx=(0, 10))
        f, self.walk_var = make_float(row2, "Walk order", "raster")
        f.pack(side="left", padx=(0, 10))
        f, self.lr_var = make_float(row2, "LR", "1e-3")
        f.pack(side="left", padx=(0, 10))
        f, self.batch_var = make_spin(row2, "Batch", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.steps_var = make_spin(row2, "Steps", default=10000)
        f.pack(side="left")

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.T_var = make_spin(row3, "T", default=24)
        f.pack(side="left", padx=(0, 10))
        f, self.w_lat = make_float(row3, "w_latent", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.w_pix = make_float(row3, "w_pixel", 0.5)
        f.pack(side="left", padx=(0, 10))
        f, self.w_temp = make_float(row3, "w_temporal", 1.0)
        f.pack(side="left", padx=(0, 10))
        f, self.log_every = make_spin(row3, "Log", default=1)
        f.pack(side="left", padx=(0, 10))
        f, self.preview_every = make_spin(row3, "Preview", default=100)
        f.pack(side="left")

        btn = tk.Frame(top, bg=BG_PANEL)
        btn.pack(fill="x", pady=(10, 0))
        make_btn(btn, "Train", self.start, GREEN).pack(side="left", padx=(0, 5))
        make_btn(btn, "Stop", self.stop, BLUE).pack(side="left", padx=(0, 5))
        make_btn(btn, "Kill", self.kill, RED).pack(side="left")

        # Preview: video playback
        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(pady=5)

        self.log = make_log(self)
        self.log.pack(fill="both", expand=True, padx=5, pady=5)
        self.runner = ProcRunner(self.log)

        self._check_preview()

    def start(self):
        cmd = [VENV_PYTHON, "-m", "synthyper.flatten_video_experiment",
               "--vae-ckpt", self.vae_ckpt.get(),
               "--bottleneck-ch", str(self.bottleneck_ch.get()),
               "--walk-order", self.walk_var.get(),
               "--lr", self.lr_var.get(),
               "--batch-size", str(self.batch_var.get()),
               "--total-steps", str(self.steps_var.get()),
               "--T", str(self.T_var.get()),
               "--w-latent", self.w_lat.get(),
               "--w-pixel", self.w_pix.get(),
               "--w-temporal", self.w_temp.get(),
               "--log-every", str(self.log_every.get()),
               "--preview-every", str(self.preview_every.get())]
        resume = self.resume_var.get().strip()
        if resume:
            cmd.extend(["--resume", resume])
        self.runner.run(cmd, cwd=PROJECT_ROOT)

    def stop(self):
        logdir = os.path.join(PROJECT_ROOT, "flatten_video_logs")
        os.makedirs(logdir, exist_ok=True)
        Path(os.path.join(logdir, ".stop")).touch()
        self.runner._append("[Stop file written]\n")

    def kill(self):
        self.runner.kill()

    def _check_preview(self):
        preview = os.path.join(PROJECT_ROOT, "flatten_video_logs",
                               "preview_latest.mp4")
        if os.path.exists(preview):
            try:
                mtime = os.path.getmtime(preview)
                if mtime != self._last_mtime:
                    self._last_mtime = mtime
                    # Stop old playback
                    self._play_gen += 1
                    # Decode ALL frames for inline playback
                    probe = subprocess.run(
                        ["ffprobe", "-v", "quiet", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", preview],
                        capture_output=True, text=True)
                    parts = probe.stdout.strip().split(",")
                    if len(parts) >= 2:
                        w, h = int(parts[0]), int(parts[1])
                        cmd = ["ffmpeg", "-v", "quiet", "-i", preview,
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                        raw = subprocess.run(cmd, capture_output=True).stdout
                        fs = w * h * 3
                        n = len(raw) // fs
                        if n > 0:
                            scale = min(900 / w, 350 / h, 1.0)
                            dw = int(w * scale) if scale < 1 else w
                            dh = int(h * scale) if scale < 1 else h
                            self._video_frames = []
                            for fi in range(n):
                                arr = np.frombuffer(
                                    raw[fi*fs:(fi+1)*fs],
                                    dtype=np.uint8).reshape(h, w, 3)
                                pil = Image.fromarray(arr)
                                if scale < 1:
                                    pil = pil.resize((dw, dh), Image.BILINEAR)
                                self._video_frames.append(
                                    ImageTk.PhotoImage(pil))
                            self._video_idx = 0
                            self._play_gen += 1
                            self._play_video_loop(self._play_gen)
            except Exception:
                pass
        self.after(5000, self._check_preview)

    def _play_video_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        idx = self._video_idx % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[idx])
        self._video_idx = idx + 1
        self.after(33, self._play_video_loop, self._play_gen)


# -- Flatten Video Inference Tab -----------------------------------------------
class FlattenVideoInferenceTab(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.vae = None
        self.bottleneck = None
        self._video_frames = []
        self._play_gen = 0
        self._video_idx = 0
        self.build()

    def build(self):
        top = tk.Frame(self, bg=BG_PANEL, padx=10, pady=10)
        top.pack(fill="x", padx=5, pady=5)

        tk.Label(top, text="Flatten Video Inference (GT | VAE | Flatten)",
                 bg=BG_PANEL, fg=FG, font=FONT_TITLE).pack(anchor="w")

        row1 = tk.Frame(top, bg=BG_PANEL)
        row1.pack(fill="x", pady=(10, 0))
        f, self.vae_ckpt = make_float(row1, "Temporal VAE ckpt",
            os.path.join(PROJECT_ROOT, "synthyper_video_logs", "latest.pt"),
            width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 5))
        f, self.bn_ckpt = make_float(row1, "Bottleneck ckpt",
            os.path.join(PROJECT_ROOT, "flatten_video_logs", "latest.pt"),
            width=40)
        f.pack(side="left", fill="x", expand=True)

        row2 = tk.Frame(top, bg=BG_PANEL)
        row2.pack(fill="x", pady=(5, 0))
        f, self.input_path = make_float(row2, "Video path (drop or browse)",
                                        "", width=40)
        f.pack(side="left", fill="x", expand=True, padx=(0, 5))
        make_btn(row2, "Browse", self._browse_video, FG_DIM, width=7).pack(
            side="left", pady=(15, 0))

        row3 = tk.Frame(top, bg=BG_PANEL)
        row3.pack(fill="x", pady=(5, 0))
        f, self.T_var = make_spin(row3, "T (frames)", default=24, width=6)
        f.pack(side="left", padx=(0, 10))
        make_btn(row3, "Load", self.load_model, GREEN, width=8).pack(
            side="left", padx=(0, 10))
        make_btn(row3, "Test Synthetic", self.test_synthetic, ACCENT).pack(
            side="left", padx=(0, 5))
        make_btn(row3, "Test Video", self.test_video, BLUE).pack(
            side="left")

        self.status = tk.Label(top, text="No model loaded", bg=BG_PANEL,
                                fg=FG_DIM, font=FONT_SMALL)
        self.status.pack(fill="x", pady=(5, 0))

        self.preview_label = tk.Label(self, bg=BG)
        self.preview_label.pack(fill="both", expand=True, pady=5)

        # Enable drag-and-drop
        self._setup_drop()

    def _setup_drop(self):
        try:
            from tkinterdnd2 import DND_FILES
            root = self.winfo_toplevel()
            if hasattr(root, 'drop_target_register'):
                self.drop_target_register(DND_FILES)
                self.dnd_bind('<<Drop>>', self._on_drop)
        except Exception:
            pass

    def _on_drop(self, event):
        path = event.data.strip().strip('{}')
        self.input_path.set(path)

    def _browse_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm"),
                       ("All", "*.*")])
        if path:
            self.input_path.set(path)

    def load_model(self):
        sys.path.insert(0, PROJECT_ROOT)
        from model import MiniVAE
        from synthyper.flatten_experiment import FlattenDeflatten

        try:
            # Load temporal VAE
            vae_path = self.vae_ckpt.get().strip()
            if not os.path.isabs(vae_path):
                vae_path = os.path.join(PROJECT_ROOT, vae_path)
            ckpt = torch.load(vae_path, map_location="cpu", weights_only=False)
            config = ckpt.get("config", {})
            ch = config.get("image_channels", 3)
            lat = config.get("latent_channels", 32)

            self.vae = MiniVAE(
                latent_channels=lat, image_channels=ch, output_channels=ch,
                encoder_channels=64, decoder_channels=(256, 128, 64),
                encoder_time_downscale=(True, True, False),
                decoder_time_upscale=(False, True, True),
            ).cuda()
            src_sd = ckpt["model"] if "model" in ckpt else ckpt
            target_sd = self.vae.state_dict()
            loaded = 0
            for k, v in src_sd.items():
                if k in target_sd and v.shape == target_sd[k].shape:
                    target_sd[k] = v
                    loaded += 1
            self.vae.load_state_dict(target_sd)
            self.vae.eval()
            self.vae.requires_grad_(False)

            # Probe latent dims
            with torch.no_grad():
                dummy = torch.randn(1, 8, ch, 360, 640, device="cuda")
                lat_d = self.vae.encode_video(dummy)
                _, _, lat_C, lat_H, lat_W = lat_d.shape
                del dummy, lat_d

            # Load bottleneck
            bn_path = self.bn_ckpt.get().strip()
            if not os.path.isabs(bn_path):
                bn_path = os.path.join(PROJECT_ROOT, bn_path)
            bn_ckpt = torch.load(bn_path, map_location="cpu", weights_only=False)
            bn_cfg = bn_ckpt.get("config", {})
            bn_ch = bn_cfg.get("bottleneck_channels", 6)
            walk = bn_cfg.get("walk_order", "raster")

            self.bottleneck = FlattenDeflatten(
                latent_channels=lat_C, bottleneck_channels=bn_ch,
                spatial_h=lat_H, spatial_w=lat_W, walk_order=walk,
            ).cuda()
            self.bottleneck.load_state_dict(bn_ckpt["bottleneck"])
            self.bottleneck.eval()

            step = bn_ckpt.get("step", "?")
            self.status.config(
                text=f"VAE: {ch}ch lat={lat} temporal | Bottleneck: "
                     f"{bn_ch}ch ({lat_C}→{bn_ch}→{lat_C}), step {step}, "
                     f"walk={walk}, {loaded} VAE weights")
        except Exception as e:
            self.status.config(text=f"Error: {e}")

    @torch.no_grad()
    def test_synthetic(self):
        if self.vae is None or self.bottleneck is None:
            self.status.config(text="Load models first")
            return

        sys.path.insert(0, PROJECT_ROOT)
        from synthyper.generator import SynthyperGenerator

        T = self.T_var.get()
        self.status.config(text=f"Generating T={T} clip...")
        self.update()

        gen = SynthyperGenerator(360, 640, device="cuda", bank_size=200,
                                  n_base_layers=64)
        gen.build_banks()
        clip = gen.generate_sequence(1, T=T)  # (1, T, 3, H, W)
        x = clip.cuda()

        recon_vae, recon_flat, lat = chunked_flatten_inference(
            self.vae, self.bottleneck, x)

        T_vae = recon_vae.shape[1]
        T_flat = recon_flat.shape[1]
        T_in = x.shape[1]
        T_show = min(T_vae, T_flat, T_in)

        gt = x[0, T_in - T_show:, :3].float().cpu().numpy()
        rc_vae = recon_vae[0, T_vae - T_show:, :3].clamp(0, 1).float().cpu().numpy()
        rc_flat = recon_flat[0, T_flat - T_show:, :3].clamp(0, 1).float().cpu().numpy()

        self.status.config(text=f"Input T={T_in}, Latent T'={lat.shape[1]}, "
                           f"Output T''={T_vae}, showing {T_show} frames")
        self._show_video(gt, rc_vae, rc_flat, T_show)

    @torch.no_grad()
    def test_video(self):
        """Test on user-provided video file (from path field or browse)."""
        if self.vae is None or self.bottleneck is None:
            self.status.config(text="Load models first")
            return

        path = self.input_path.get().strip()
        if not path:
            from tkinter import filedialog
            path = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm"),
                           ("All", "*.*")])
            if not path:
                return
            self.input_path.set(path)

        T = self.T_var.get()
        self.status.config(text=f"Loading {os.path.basename(path)}...")
        self.update()

        cmd = ["ffmpeg", "-v", "quiet", "-i", path,
               "-frames:v", str(T), "-vf", "scale=640:360",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        raw = subprocess.run(cmd, capture_output=True).stdout
        fs = 360 * 640 * 3
        n = min(len(raw) // fs, T)
        if n < 2:
            self.status.config(text="Not enough frames")
            return

        frames = np.frombuffer(raw[:n*fs], dtype=np.uint8).reshape(n, 360, 640, 3)
        clip = torch.from_numpy(frames.astype(np.float32) / 255.0
                                ).permute(0, 3, 1, 2).unsqueeze(0).cuda()

        ch = self.vae.image_channels
        if ch > 3:
            clip = torch.cat([clip, torch.zeros(1, n, ch - 3, 360, 640,
                                                 device="cuda")], dim=2)

        recon_vae, recon_flat, lat = chunked_flatten_inference(
            self.vae, self.bottleneck, clip)

        T_vae = recon_vae.shape[1]
        T_flat = recon_flat.shape[1]
        T_in = clip.shape[1]
        T_show = min(T_vae, T_flat, T_in)

        gt = clip[0, T_in - T_show:, :3].float().cpu().numpy()
        rc_vae = recon_vae[0, T_vae - T_show:, :3].clamp(0, 1).float().cpu().numpy()
        rc_flat = recon_flat[0, T_flat - T_show:, :3].clamp(0, 1).float().cpu().numpy()

        self.status.config(text=f"{os.path.basename(path)} — T={T_in}, "
                           f"Latent T'={lat.shape[1]}, showing {T_show} frames")
        self._show_video(gt, rc_vae, rc_flat, T_show)

    def _show_video(self, gt, rc_vae, rc_flat, T_show):
        """Play GT | VAE | Flatten side by side as looping video."""
        H, W = 360, 640
        sep = np.full((H, 4, 3), 14, dtype=np.uint8)
        frame_w = W * 3 + 8  # 3 columns + 2 seps
        scale = min(900 / frame_w, 400 / H, 1.0)
        dw = int(frame_w * scale) if scale < 1 else frame_w
        dh = int(H * scale) if scale < 1 else H

        self._video_frames = []
        for t in range(T_show):
            g = (gt[t].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            v = (rc_vae[t].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            f = (rc_flat[t].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            frame = np.concatenate([g, sep, v, sep, f], axis=1)
            pil = Image.fromarray(frame)
            if scale < 1:
                pil = pil.resize((dw, dh), Image.BILINEAR)
            self._video_frames.append(ImageTk.PhotoImage(pil))

        self._video_idx = 0
        self._play_gen += 1
        self._play_video_loop(self._play_gen)

    def _play_video_loop(self, gen_id=None):
        if gen_id != self._play_gen or not self._video_frames:
            return
        idx = self._video_idx % len(self._video_frames)
        self.preview_label.config(image=self._video_frames[idx])
        self._video_idx = idx + 1
        self.after(33, self._play_video_loop, self._play_gen)


# -- Main App ------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SynthyperVAE")
        self.geometry("1100x750")
        self.configure(bg=BG)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=BG_PANEL, foreground=FG,
                        padding=[12, 4], font=FONT_BOLD)
        style.map("TNotebook.Tab",
                  background=[("selected", BG)],
                  foreground=[("selected", ACCENT)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=5, pady=5)

        nb.add(GeneratorTab(nb), text="Generator")
        nb.add(TrainingTab(nb), text="Training")
        nb.add(InferenceTab(nb), text="Inference")
        nb.add(ConvertTab(nb), text="Convert")
        nb.add(VideoGenTab(nb), text="Video Generator")
        nb.add(VideoTrainTab(nb), text="Video Training")
        nb.add(VideoInferenceTab(nb), text="Video Inference")
        nb.add(NineChTrainTab(nb), text="9ch Training")
        nb.add(FlattenTab(nb), text="Flatten")
        nb.add(FlattenInferenceTab(nb), text="Flatten Inf")
        nb.add(FlattenVideoTab(nb), text="Flatten Video")
        nb.add(FlattenVideoInferenceTab(nb), text="Flatten Vid Inf")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
