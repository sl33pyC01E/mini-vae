#!/usr/bin/env python3
"""Train Mini VAE — 6ch causal temporal autoencoder.

Phase 1: Continuous latent, 6ch (RGB + semantic) reconstruction.
Phase 2: Insert FSQ quantization, fine-tune from Phase 1 checkpoint.

Usage:
    python -m train --frames data/frames --labels data/labels
    python -m train --frames F --labels L --resume logs/latest.pt
"""

import argparse
import math
import os
import pathlib
import random
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import MiniVAE
from diffusion_observer import LatentRefinerObserver
from discriminator import (
    TemporalPatchGAN, build_temporal_patches,
    logistic_loss_d, logistic_loss_g,
)


# -- Dataset -------------------------------------------------------------------

def _decode_video(path, h, w):
    """Decode mp4 to list of (H, W, 3) uint8 numpy arrays."""
    cmd = ["ffmpeg", "-v", "quiet", "-i", str(path),
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-vf", f"scale={w}:{h}", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (h * w * 3)
    if n == 0:
        return []
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)


def _decode_flow_mkv(path, h, w):
    """Decode lossless flow mkv to numpy array. R=flow_x, G=flow_y."""
    cmd = ["ffmpeg", "-v", "quiet", "-i", str(path),
           "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-vf", f"scale={w}:{h}", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (h * w * 3)
    if n == 0:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)


class ClipDataset(Dataset):
    """Yields (T, 9, H, W) clips: RGB(3) + depth(1) + flow(2) + semantic(3).

    Layout:
        frames/{seq}.mp4             — RGB video segments
        labels/depth/{seq}.mp4       — grayscale depth as RGB
        labels/flow/{seq}.mkv        — lossless ffv1 (R=fx, G=fy, B=128)
        labels/semantic/{seq}.mp4    — C-RADIO PCA features
    """

    def __init__(self, frames_root, labels_root, clip_len=24, h=360, w=640):
        self.clip_len = clip_len
        self.h, self.w = h, w

        frames_root = str(frames_root)
        labels_root = str(labels_root)
        depth_dir = os.path.join(labels_root, "depth")
        flow_dir = os.path.join(labels_root, "flow")
        sem_dir = os.path.join(labels_root, "semantic")

        self.sequences = []
        if not os.path.isdir(frames_root):
            raise FileNotFoundError(f"Frames not found: {frames_root}")

        for f in sorted(os.listdir(frames_root)):
            if not f.endswith(".mp4"):
                continue
            name = os.path.splitext(f)[0]
            rgb_path = os.path.join(frames_root, f)
            d_path = os.path.join(depth_dir, f)
            f_path = os.path.join(flow_dir, name + ".mkv")
            s_path = os.path.join(sem_dir, f)
            if os.path.exists(d_path) and os.path.exists(f_path) and os.path.exists(s_path):
                self.sequences.append((name, rgb_path, d_path, f_path, s_path))

        self.clips = [(si, 0) for si in range(len(self.sequences))]

        print(f"  {len(self.sequences)} sequences, {len(self.clips)} clips "
              f"(T={clip_len})")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        si, start = self.clips[idx]
        name, rgb_path, depth_path, flow_path, sem_path = self.sequences[si]

        rgb_frames = _decode_video(rgb_path, self.h, self.w)
        depth_frames = _decode_video(depth_path, self.h, self.w)
        flow_frames = _decode_flow_mkv(flow_path, self.h, self.w)
        sem_frames = _decode_video(sem_path, self.h, self.w)

        n = min(len(rgb_frames), len(depth_frames),
                len(flow_frames), len(sem_frames))
        end = start + self.clip_len
        if end > n:
            start = max(0, n - self.clip_len)
            end = start + self.clip_len

        frames_9ch = []
        for i in range(start, min(end, n)):
            rgb = torch.from_numpy(
                rgb_frames[i].astype(np.float32).transpose(2, 0, 1) / 255.0)
            depth = torch.from_numpy(
                depth_frames[i][:, :, 0:1].astype(np.float32).transpose(2, 0, 1) / 255.0)
            flow = torch.from_numpy(
                flow_frames[i][:, :, :2].astype(np.float32).transpose(2, 0, 1) / 255.0)
            sem = torch.from_numpy(
                sem_frames[i].astype(np.float32).transpose(2, 0, 1) / 255.0)
            frames_9ch.append(torch.cat([rgb, depth, flow, sem], dim=0))

        while len(frames_9ch) < self.clip_len:
            frames_9ch.append(frames_9ch[-1].clone())

        return torch.stack(frames_9ch)  # (T, 9, H, W)


# -- Preview -------------------------------------------------------------------

@torch.no_grad()
def save_preview(model, dataset, logdir, amp_dtype, device, step):
    """Save GT|Recon side-by-side mp4 video."""
    try:
        model.eval()
        si = random.randint(0, len(dataset.sequences) - 1)
        name, rgb_path, depth_path, flow_path, sem_path = dataset.sequences[si]

        rgb_frames = _decode_video(rgb_path, dataset.h, dataset.w)
        depth_frames = _decode_video(depth_path, dataset.h, dataset.w)
        flow_frames = _decode_flow_mkv(flow_path, dataset.h, dataset.w)
        sem_frames = _decode_video(sem_path, dataset.h, dataset.w)
        n = min(32, len(rgb_frames), len(depth_frames),
                len(flow_frames), len(sem_frames))
        if n == 0:
            model.train()
            return

        frames_9ch = []
        for i in range(n):
            rgb = torch.from_numpy(
                rgb_frames[i].astype(np.float32).transpose(2, 0, 1) / 255.0)
            depth = torch.from_numpy(
                depth_frames[i][:, :, 0:1].astype(np.float32).transpose(2, 0, 1) / 255.0)
            flow = torch.from_numpy(
                flow_frames[i][:, :, :2].astype(np.float32).transpose(2, 0, 1) / 255.0)
            sem = torch.from_numpy(
                sem_frames[i].astype(np.float32).transpose(2, 0, 1) / 255.0)
            frames_9ch.append(torch.cat([rgb, depth, flow, sem], dim=0))

        inp = torch.stack(frames_9ch).unsqueeze(0).to(device)  # (1, T, 9, H, W)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon, _ = model(inp)

        recon = recon.clamp(0, 1)
        T_out = recon.shape[1]
        rc = recon[0].float().cpu().numpy()  # (T, 6, H, W)
        off = n - T_out

        del recon, inp
        model.train()

        H, W = dataset.h, dataset.w
        sep = np.full((H, 2, 3), 14, dtype=np.uint8)
        # Two rows: GT top, Recon bottom
        # Columns: RGB | Depth | Flow | Semantic
        row_w = W * 4 + 6
        frame_h = H * 2 + 2
        hsep = np.full((2, row_w, 3), 14, dtype=np.uint8)

        stepped = os.path.join(logdir, f"preview_{step:06d}.mp4")
        latest = os.path.join(logdir, "preview_latest.mp4")

        for out_path in [stepped, latest]:
            cmd = ["ffmpeg", "-y", "-v", "quiet",
                   "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{row_w}x{frame_h}", "-r", "30",
                   "-i", "pipe:0",
                   "-c:v", "libx264", "-crf", "18",
                   "-pix_fmt", "yuv420p", out_path]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for t in range(T_out):
                ti = t + off
                gt_f = frames_9ch[ti].numpy()  # (9, H, W)
                rc_f = rc[t]                    # (9, H, W)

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

                top = np.concatenate([
                    ch_to_rgb(gt_f, 0, 3), sep,
                    ch_to_rgb(gt_f, 3, 1), sep,
                    ch_to_rgb(gt_f, 4, 2), sep,
                    ch_to_rgb(gt_f, 6, 3)], axis=1)
                bot = np.concatenate([
                    ch_to_rgb(rc_f, 0, 3), sep,
                    ch_to_rgb(rc_f, 3, 1), sep,
                    ch_to_rgb(rc_f, 4, 2), sep,
                    ch_to_rgb(rc_f, 6, 3)], axis=1)
                frame = np.concatenate([top, hsep, bot], axis=0)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            proc.wait()

        print(f"  preview: {stepped} ({T_out} frames)", flush=True)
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

    # -- Model --
    taehv_path = os.path.join(os.path.dirname(__file__), "taehv", "taehv.pth")
    if not args.resume and os.path.exists(taehv_path):
        print(f"Initializing from pretrained TAEHV: {taehv_path}")
        model = MiniVAE.from_pretrained_taehv(
            taehv_path, latent_channels=args.latent_ch,
        ).to(device)
    else:
        model = MiniVAE(
            latent_channels=args.latent_ch,
            image_channels=9,
            output_channels=9,
            encoder_channels=args.enc_ch,
            decoder_channels=tuple(int(x) for x in args.dec_ch.split(",")),
        ).to(device)
    pc = model.param_count()
    print(f"MiniVAE: {pc['total']:,} params "
          f"(enc {pc['encoder']:,}, dec {pc['decoder']:,})")

    # -- Latent refiner (Route B warmup, no VAE gradient) --
    refiner = LatentRefinerObserver(
        latent_channels=args.latent_ch,
        hidden_dim=128, lr=1e-4,
        device=str(device))

    # -- LPIPS --
    lpips_fn = None
    if args.w_lpips > 0:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net="squeeze").to(device)
            lpips_fn.eval()
            lpips_fn.requires_grad_(False)
            print(f"LPIPS (squeeze) on {device}")
        except ImportError:
            print("WARNING: pip install lpips")

    # -- Discriminator (starts on CPU, moves to GPU at phase 2) --
    disc = TemporalPatchGAN(
        in_channels=9, t_window=args.disc_window,
        ndf=args.disc_ndf, n_layers=args.disc_layers)
    disc_opt = None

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
            model.load_state_dict(ckpt["model"], strict=False)
            global_step = ckpt.get("global_step", 0)
            if not args.fresh_opt and ckpt.get("optimizer"):
                try:
                    opt.load_state_dict(ckpt["optimizer"])
                except Exception:
                    print("  Fresh optimizer (mismatch)")
        else:
            model.load_state_dict(ckpt, strict=False)
        if "diff_observer" in ckpt and ckpt["diff_observer"]:
            try:
                refiner.load_state_dict(ckpt["diff_observer"])
                print(f"  Latent refiner resumed ({refiner.n_steps} steps)")
            except Exception:
                print("  Latent refiner reset (architecture changed)")
        if "disc_state" in ckpt and ckpt["disc_state"]:
            try:
                disc.load_state_dict(ckpt["disc_state"])
                print("  Discriminator resumed")
            except Exception:
                print("  Discriminator reset (mismatch)")
        print(f"Resumed from {args.resume} at step {global_step}")

    if args.fresh_opt and global_step > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                                weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.total_steps - global_step,
            eta_min=float(args.lr) * 0.01)
        print(f"  Fresh optimizer from step {global_step}")

    if global_step > 0 and not args.fresh_opt:
        sched.last_epoch = global_step

    # -- Precision --
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                 "fp32": torch.float32}[args.precision]
    scaler = torch.amp.GradScaler("cuda",
                                   enabled=(args.precision == "fp16"))

    # -- Dataset --
    print("Loading dataset...")
    ds = ClipDataset(args.frames, args.labels,
                     clip_len=args.clip_len, h=args.H, w=args.W)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)

    print(f"Steps: {args.total_steps}, LR: {args.lr}, "
          f"Batch: {args.batch_size}, Clip: {args.clip_len}")
    print(f"Weights: rgb={args.w_rgb} depth={args.w_depth} flow={args.w_flow} "
          f"sem={args.w_semantic} temp={args.w_temporal} lpips={args.w_lpips} "
          f"gan={args.w_gan}")
    print(f"GAN starts at step {args.gan_start}, disc: ndf={args.disc_ndf} "
          f"layers={args.disc_layers} window={args.disc_window}")
    print(f"Precision: {args.precision}, Device: {device}")
    print(flush=True)

    # -- Initial preview --
    save_preview(model, ds, str(logdir), amp_dtype, device, global_step)

    # -- Loop --
    t0 = time.time()
    start_step = global_step
    loader_iter = iter(loader)

    stop_file = logdir / ".stop"
    if stop_file.exists():
        stop_file.unlink()

    while global_step < args.total_steps:
        if _stop_requested or stop_file.exists():
            if stop_file.exists():
                stop_file.unlink()
            print("[Stop detected, saving...]", flush=True)
            break

        # Batch
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        inp = batch.to(device)  # (B, T, 6, H, W)

        model.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            recon, latent = model(inp)

            # Align temporal
            T_out = recon.shape[1]
            T_in = inp.shape[1]
            T = min(T_out, T_in)
            gt = inp[:, T_in - T:]
            rc = recon[:, T_out - T:]

            # Losses — 9ch: RGB(0-2) depth(3) flow(4-5) semantic(6-8)
            losses = {}
            losses["rgb"] = F.mse_loss(rc[:, :, :3], gt[:, :, :3])
            losses["depth"] = F.l1_loss(rc[:, :, 3:4], gt[:, :, 3:4])
            # Flow: L1 + magnitude-weighted loss (penalize missing actual motion)
            flow_rc = rc[:, :, 4:6]
            flow_gt = gt[:, :, 4:6]
            flow_l1 = F.l1_loss(flow_rc, flow_gt)
            # Weight by how far from neutral (0.5) the GT flow is
            flow_mag = ((flow_gt - 0.5).abs()).sum(dim=2, keepdim=True).detach()
            flow_mag = flow_mag / (flow_mag.mean() + 1e-6)  # normalize
            flow_weighted = (flow_mag * (flow_rc - flow_gt).abs()).mean()
            losses["flow"] = flow_l1 + flow_weighted
            losses["sem"] = F.mse_loss(rc[:, :, 6:9], gt[:, :, 6:9])

            if T >= 2:
                gt_diff = gt[:, 1:, :3] - gt[:, :-1, :3]
                rc_diff = rc[:, 1:, :3] - rc[:, :-1, :3]
                losses["temp"] = F.l1_loss(rc_diff, gt_diff)

            total = (args.w_rgb * losses["rgb"]
                     + args.w_depth * losses.get("depth", 0)
                     + args.w_flow * losses.get("flow", 0)
                     + args.w_semantic * losses["sem"]
                     + args.w_temporal * losses.get("temp", 0))

            # LPIPS in same autocast block
            if lpips_fn is not None:
                BT = rc.shape[0] * T
                rc_lp = rc[:, :, :3].reshape(BT, 3, args.H, args.W) * 2 - 1
                gt_lp = gt[:, :, :3].reshape(BT, 3, args.H, args.W) * 2 - 1
                lp_chunks = []
                for ci in range(0, BT, 4):
                    lp_chunks.append(lpips_fn(rc_lp[ci:ci+4], gt_lp[ci:ci+4]))
                lp = torch.cat(lp_chunks, 0).mean()
                total = total + args.w_lpips * lp
                losses["lpips"] = lp.item()

            # GAN generator loss (after gan_start step)
            use_gan = (global_step >= args.gan_start and args.w_gan > 0
                       and T >= args.disc_window)
            if use_gan:
                if disc_opt is None:
                    disc.to(device)
                    disc_opt = torch.optim.AdamW(
                        disc.parameters(), lr=float(args.disc_lr),
                        weight_decay=0.01)
                    print(f"  GAN enabled at step {global_step}", flush=True)
                fake_patches = build_temporal_patches(
                    rc, window=args.disc_window)
                total = total + args.w_gan * logistic_loss_g(disc(fake_patches))

        if total.dim() > 0:
            total = total.mean()

        scaler.scale(total).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        # Discriminator step
        if use_gan:
            disc.train()
            disc_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                fake_p = build_temporal_patches(rc.detach(), args.disc_window)
                real_p = build_temporal_patches(gt, args.disc_window)
                ld = logistic_loss_d(disc(real_p), disc(fake_p))
            ld.backward()
            disc_opt.step()
            losses["disc"] = ld.item()

        # Latent refiner step (detached, no VAE gradient)
        # Second encoder pass with aux channels zeroed -> RGB-only latent
        with torch.no_grad():
            inp_rgb_only = inp.clone()
            inp_rgb_only[:, :, 3:] = 0  # zero depth, flow, semantic
            _, rgb_latent = model(inp_rgb_only)
        refiner_loss = refiner.step(latent.detach(), rgb_latent.detach())
        losses["ref"] = refiner_loss

        del recon, latent, rc, gt
        global_step += 1

        # -- Log --
        if global_step % args.log_every == 0:
            el = time.time() - t0
            steps_this_run = global_step - start_step
            sps = steps_this_run / max(el, 1)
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

        # -- Preview --
        if global_step % args.preview_every == 0:
            save_preview(model, ds, str(logdir), amp_dtype, device,
                         global_step)

        # -- Checkpoint --
        if global_step % args.save_every == 0:
            d = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "diff_observer": refiner.state_dict(),
                "disc_state": disc.state_dict() if disc_opt else None,
                "global_step": global_step,
                "config": {
                    "latent_channels": args.latent_ch,
                    "image_channels": 9,
                    "output_channels": 9,
                    "encoder_channels": args.enc_ch,
                    "decoder_channels": args.dec_ch,
                },
            }
            p = logdir / f"step_{global_step:06d}.pt"
            torch.save(d, p)
            torch.save(d, logdir / "latest.pt")
            print(f"  saved {p}", flush=True)

            # Keep last 10
            ckpts = sorted(logdir.glob("step_*.pt"),
                           key=lambda x: x.stat().st_mtime)
            while len(ckpts) > 10:
                ckpts.pop(0).unlink()

    # Save on exit
    if global_step > start_step:
        d = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "diff_observer": refiner.state_dict(),
            "global_step": global_step,
            "config": {
                "latent_channels": args.latent_ch,
                "image_channels": 9,
                "output_channels": 9,
                "encoder_channels": args.enc_ch,
                "decoder_channels": args.dec_ch,
            },
        }
        torch.save(d, logdir / f"step_{global_step:06d}.pt")
        torch.save(d, logdir / "latest.pt")
        print(f"  saved step {global_step}", flush=True)

    print(f"\nDone. {global_step - start_step} steps in "
          f"{(time.time() - t0) / 60:.1f}min", flush=True)


def main():
    p = argparse.ArgumentParser(description="Train Mini VAE")
    p.add_argument("--frames", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--H", type=int, default=360)
    p.add_argument("--W", type=int, default=640)
    p.add_argument("--latent-ch", type=int, default=32)
    p.add_argument("--enc-ch", type=int, default=64)
    p.add_argument("--dec-ch", default="256,128,64")
    p.add_argument("--clip-len", type=int, default=24)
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
    p.add_argument("--w-gan", type=float, default=0.1)
    p.add_argument("--gan-start", type=int, default=15000,
                   help="Step to enable GAN (0 = from start)")
    p.add_argument("--disc-lr", default="1e-4")
    p.add_argument("--disc-window", type=int, default=6)
    p.add_argument("--disc-ndf", type=int, default=128)
    p.add_argument("--disc-layers", type=int, default=4)
    p.add_argument("--w-fsq", type=float, default=0.0,
                   help="FSQ commitment weight (0 = no FSQ, Phase 1)")
    p.add_argument("--resume", default=None)
    p.add_argument("--fresh-opt", action="store_true")
    p.add_argument("--logdir", default="logs")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--preview-every", type=int, default=100)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
