#!/usr/bin/env python3
"""SynthyperVAE Stage 3 — 9ch temporal training on synthetic data.

All 9 channels generated synthetically: RGB + depth + flow + semantic.
Depth from z-order, flow from motion params, semantic from role assignment.

Usage:
    python -m synthyper.train_9ch
    python -m synthyper.train_9ch --resume synthyper_video_logs/latest.pt --fresh-opt
"""

import argparse
import os
import pathlib
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import MiniVAE
from synthyper.generator import SynthyperGenerator


# -- Preview -------------------------------------------------------------------

@torch.no_grad()
def save_preview(model, gen, logdir, step, device, amp_dtype, T=8):
    """Save 9ch GT|Recon side-by-side mp4 video."""
    try:
        model.eval()
        clips = gen.generate_sequence_9ch(1, T=T)
        x = clips.to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon, _ = model(x)

        T_out = recon.shape[1]
        T_in = x.shape[1]
        T_show = min(T_out, T_in)
        gt = x[0, T_in - T_show:].float().cpu().numpy()
        rc = recon[0, T_out - T_show:].clamp(0, 1).float().cpu().numpy()

        del recon, x
        model.train()

        H, W = gen.H, gen.W
        sep = np.full((H, 2, 3), 14, dtype=np.uint8)
        hsep = np.full((2, W * 4 + 6, 3), 14, dtype=np.uint8)

        def ch_to_rgb(arr, start, count):
            if count == 1:
                d = (arr[start] * 255).clip(0, 255).astype(np.uint8)
                return np.stack([d, d, d], axis=-1)
            elif count == 2:
                out = np.zeros((H, W, 3), dtype=np.uint8)
                out[:, :, 0] = (arr[start] * 255).clip(0, 255)
                out[:, :, 1] = (arr[start+1] * 255).clip(0, 255)
                out[:, :, 2] = 128
                return out
            else:
                return (arr[start:start+count].transpose(1, 2, 0) * 255
                        ).clip(0, 255).astype(np.uint8)

        stepped = os.path.join(logdir, f"preview_{step:06d}.mp4")
        latest = os.path.join(logdir, "preview_latest.mp4")

        row_w = W * 4 + 6
        frame_h = H * 2 + 2

        for out_path in [stepped, latest]:
            cmd = ["ffmpeg", "-y", "-v", "quiet",
                   "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{row_w}x{frame_h}", "-r", "30",
                   "-i", "pipe:0",
                   "-c:v", "libx264", "-crf", "18",
                   "-pix_fmt", "yuv420p", out_path]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

            for t in range(T_show):
                # Top: GT (RGB | Depth | Flow | Semantic)
                top = np.concatenate([
                    ch_to_rgb(gt[t], 0, 3), sep,
                    ch_to_rgb(gt[t], 3, 1), sep,
                    ch_to_rgb(gt[t], 4, 2), sep,
                    ch_to_rgb(gt[t], 6, 3)], axis=1)
                # Bottom: Recon
                bot = np.concatenate([
                    ch_to_rgb(rc[t], 0, 3), sep,
                    ch_to_rgb(rc[t], 3, 1), sep,
                    ch_to_rgb(rc[t], 4, 2), sep,
                    ch_to_rgb(rc[t], 6, 3)], axis=1)
                frame = np.concatenate([top, hsep, bot], axis=0)
                proc.stdin.write(frame.tobytes())

            proc.stdin.close()
            proc.wait()

        print(f"  preview: {stepped} ({T_show} frames)", flush=True)
    except Exception as e:
        import traceback
        print(f"  preview failed: {e}", flush=True)
        traceback.print_exc()
        model.train()


# -- Training ------------------------------------------------------------------

_stop_requested = False

def _handle_stop(sig, frame):
    global _stop_requested
    _stop_requested = True
    print("\n[Stop requested]", flush=True)

signal.signal(signal.SIGTERM, _handle_stop)
signal.signal(signal.SIGINT, _handle_stop)
if sys.platform == "win32":
    signal.signal(signal.SIGBREAK, _handle_stop)


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    logdir = pathlib.Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    # -- Model (9ch, temporal) --
    model = MiniVAE(
        latent_channels=args.latent_ch,
        image_channels=9,
        output_channels=9,
        encoder_channels=64,
        decoder_channels=(256, 128, 64),
        encoder_time_downscale=(True, True, False),
        decoder_time_upscale=(False, True, True),
    ).to(device)
    pc = model.param_count()
    print(f"MiniVAE (9ch, temporal 4x): {pc['total']:,} params")

    # -- Generator --
    gen = SynthyperGenerator(
        height=args.H, width=args.W, device=str(device),
        bank_size=args.bank_size, n_base_layers=args.n_layers,
    )
    bank_dir = os.path.join(os.path.dirname(__file__), "bank")
    bank_files = [f for f in os.listdir(bank_dir)
                  if f.startswith("shapes_") and f.endswith(".pt")] \
        if os.path.isdir(bank_dir) else []
    if bank_files:
        gen.setup_dynamic_bank(bank_dir, working_size=args.bank_size,
                                refresh_interval=50)
        gen.build_base_layers()
    else:
        gen.build_banks()
    print(f"Generator: bank={gen.bank_size}, layers={args.n_layers}, T={args.T}")

    # -- LPIPS --
    lpips_fn = None
    if args.w_lpips > 0:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net="squeeze").to(device)
            lpips_fn.eval()
            lpips_fn.requires_grad_(False)
        except ImportError:
            print("WARNING: pip install lpips")

    # -- Optimizer --
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.total_steps, eta_min=float(args.lr) * 0.01)

    # -- Resume --
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "model" in ckpt:
            src_sd = ckpt["model"]
            target_sd = model.state_dict()
            loaded, skipped = 0, 0
            for k, v in src_sd.items():
                if k in target_sd and v.shape == target_sd[k].shape:
                    target_sd[k] = v
                    loaded += 1
                else:
                    skipped += 1
            model.load_state_dict(target_sd)
            print(f"  Loaded {loaded} layers, {skipped} skipped")
            global_step = ckpt.get("global_step", 0)
            if not args.fresh_opt and ckpt.get("optimizer"):
                try:
                    opt.load_state_dict(ckpt["optimizer"])
                except Exception:
                    print("  Fresh optimizer (mismatch)")
        print(f"Resumed from {args.resume} at step {global_step}")

    if args.fresh_opt and global_step > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                                weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.total_steps - global_step,
            eta_min=float(args.lr) * 0.01)
        print(f"  Fresh optimizer")

    if global_step > 0 and not args.fresh_opt:
        sched.last_epoch = global_step

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[args.precision]
    scaler = torch.amp.GradScaler("cuda",
                                   enabled=(args.precision == "fp16"))

    print(f"Steps: {args.total_steps}, LR: {args.lr}, "
          f"Batch: {args.batch_size}, T: {args.T}")
    print(f"Weights: rgb={args.w_rgb} depth={args.w_depth} flow={args.w_flow} "
          f"sem={args.w_semantic} temp={args.w_temporal} lpips={args.w_lpips}")
    print(flush=True)

    # Initial preview
    save_preview(model, gen, str(logdir), global_step, device, amp_dtype, args.T)

    # -- Loop --
    t0 = time.time()
    start_step = global_step

    stop_file = logdir / ".stop"
    if stop_file.exists():
        stop_file.unlink()

    while global_step < args.total_steps:
        if _stop_requested or stop_file.exists():
            if stop_file.exists():
                stop_file.unlink()
            print("[Stop detected, saving...]", flush=True)
            break

        # Generate 9ch clip
        clips = gen.generate_sequence_9ch(args.batch_size, T=args.T)
        x = clips.to(device)

        model.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon, latent = model(x)

            T_out = recon.shape[1]
            T_in = x.shape[1]
            T_match = min(T_out, T_in)
            gt = x[:, T_in - T_match:]
            rc = recon[:, T_out - T_match:]

            losses = {}
            # Per-channel losses
            losses["rgb"] = F.mse_loss(rc[:, :, :3], gt[:, :, :3])
            losses["depth"] = F.l1_loss(rc[:, :, 3:4], gt[:, :, 3:4])

            # Flow: L1 + magnitude-weighted
            flow_rc = rc[:, :, 4:6]
            flow_gt = gt[:, :, 4:6]
            flow_l1 = F.l1_loss(flow_rc, flow_gt)
            flow_mag = ((flow_gt - 0.5).abs()).sum(dim=2, keepdim=True).detach()
            flow_mag = flow_mag / (flow_mag.mean() + 1e-6)
            flow_weighted = (flow_mag * (flow_rc - flow_gt).abs()).mean()
            losses["flow"] = flow_l1 + flow_weighted

            losses["sem"] = F.mse_loss(rc[:, :, 6:9], gt[:, :, 6:9])

            # Temporal consistency on RGB
            if T_match >= 2:
                gt_diff = gt[:, 1:, :3] - gt[:, :-1, :3]
                rc_diff = rc[:, 1:, :3] - rc[:, :-1, :3]
                losses["temp"] = F.l1_loss(rc_diff, gt_diff)

            total = (args.w_rgb * losses["rgb"]
                     + args.w_depth * losses.get("depth", 0)
                     + args.w_flow * losses.get("flow", 0)
                     + args.w_semantic * losses["sem"]
                     + args.w_temporal * losses.get("temp", 0))

            # LPIPS on RGB
            if lpips_fn is not None:
                BT = rc.shape[0] * T_match
                rc_lp = rc[:, :, :3].reshape(BT, 3, args.H, args.W) * 2 - 1
                gt_lp = gt[:, :, :3].reshape(BT, 3, args.H, args.W) * 2 - 1
                lp_chunks = []
                for ci in range(0, BT, 4):
                    lp_chunks.append(lpips_fn(rc_lp[ci:ci+4], gt_lp[ci:ci+4]))
                lp = torch.cat(lp_chunks, 0).mean()
                total = total + args.w_lpips * lp
                losses["lpips"] = lp.item()

        if total.dim() > 0:
            total = total.mean()

        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        del recon, latent, rc, gt, clips, x
        global_step += 1

        # Log
        if global_step % args.log_every == 0:
            el = time.time() - t0
            steps_run = global_step - start_step
            sps = steps_run / max(el, 1)
            eta = (args.total_steps - global_step) / max(sps, 1e-6)
            lr = opt.param_groups[0]["lr"]
            vm = torch.cuda.memory_allocated() / 1e9
            ls = " ".join(f"{k}={v:.4f}" if isinstance(v, float)
                          else f"{k}={v.item():.4f}"
                          for k, v in losses.items())
            eta_str = f"{eta/3600:.1f}h" if eta > 3600 else f"{eta/60:.0f}m"
            print(f"[{global_step}/{args.total_steps}] {ls} "
                  f"lr={lr:.1e} vram={vm:.1f}G "
                  f"({sps:.1f} step/s, {eta_str} left)", flush=True)

        # Preview
        if global_step % args.preview_every == 0:
            save_preview(model, gen, str(logdir), global_step,
                         device, amp_dtype, args.T)

        # Checkpoint
        if global_step % args.save_every == 0:
            d = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "global_step": global_step,
                "config": {
                    "latent_channels": args.latent_ch,
                    "image_channels": 9,
                    "output_channels": 9,
                    "encoder_channels": 64,
                    "decoder_channels": "256,128,64",
                    "temporal": True,
                    "T": args.T,
                    "synthyper_stage": 3,
                },
            }
            p = logdir / f"step_{global_step:06d}.pt"
            torch.save(d, p)
            torch.save(d, logdir / "latest.pt")
            print(f"  saved {p}", flush=True)

            ckpts = sorted(logdir.glob("step_*.pt"),
                           key=lambda x: x.stat().st_mtime)
            while len(ckpts) > 10:
                ckpts.pop(0).unlink()

    # Save on exit
    if global_step > start_step:
        d = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "global_step": global_step,
            "config": {
                "latent_channels": args.latent_ch,
                "image_channels": 9,
                "output_channels": 9,
                "encoder_channels": 64,
                "decoder_channels": "256,128,64",
                "temporal": True,
                "T": args.T,
                "synthyper_stage": 3,
            },
        }
        torch.save(d, logdir / f"step_{global_step:06d}.pt")
        torch.save(d, logdir / "latest.pt")
        print(f"  saved step {global_step}", flush=True)

    print(f"\nDone. {global_step - start_step} steps in "
          f"{(time.time() - t0) / 60:.1f}min", flush=True)


def main():
    p = argparse.ArgumentParser(description="SynthyperVAE Stage 3 — 9ch temporal")
    p.add_argument("--H", type=int, default=360)
    p.add_argument("--W", type=int, default=640)
    p.add_argument("--T", type=int, default=24)
    p.add_argument("--latent-ch", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", default="2e-4")
    p.add_argument("--total-steps", type=int, default=30000)
    p.add_argument("--precision", default="bf16",
                   choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--w-rgb", type=float, default=1.0)
    p.add_argument("--w-depth", type=float, default=0.5)
    p.add_argument("--w-flow", type=float, default=0.3)
    p.add_argument("--w-semantic", type=float, default=0.5)
    p.add_argument("--w-temporal", type=float, default=2.0)
    p.add_argument("--w-lpips", type=float, default=0.5)
    p.add_argument("--bank-size", type=int, default=5000)
    p.add_argument("--n-layers", type=int, default=128)
    p.add_argument("--resume", default=None)
    p.add_argument("--fresh-opt", action="store_true")
    p.add_argument("--logdir", default="synthyper_9ch_logs")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--preview-every", type=int, default=100)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
