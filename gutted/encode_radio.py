#!/usr/bin/env python3
"""C-RADIOv4-H semantic feature encoding.

Generates 3-channel PCA semantic labels from video segments using C-RADIOv4-H.
Output: labels/semantic/{seq_name}.mp4

Usage:
    python -m encode_radio --frames data/frames --output data/labels
"""

import argparse
import gc
import os
import pathlib
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


PATCH_SIZE = 16  # C-RADIOv4-H uses 16px patches


def decode_video_segment(path, target_h=None, target_w=None):
    """Decode mp4 segment to list of PIL images."""
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if not probe.stdout.strip():
        return []
    w, h = map(int, probe.stdout.strip().split(","))
    if target_h and target_w:
        w, h = target_w, target_h

    vf = f"scale={w}:{h}" if target_h else ""
    cmd = ["ffmpeg", "-v", "quiet", "-i", str(path)]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    if n == 0:
        return []
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)
    return [Image.fromarray(buf[i]) for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description="C-RADIOv4-H semantic encoding")
    parser.add_argument("--frames", required=True, help="Frames directory (mp4 segments)")
    parser.add_argument("--output", required=True, help="Output labels directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-components", type=int, default=3)
    parser.add_argument("--n-pca-samples", type=int, default=5000)
    args = parser.parse_args()

    frames_root = pathlib.Path(args.frames)
    output_root = pathlib.Path(args.output)
    sem_dir = output_root / "semantic"
    sem_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    # Discover video segments
    segments = sorted(
        f for f in os.listdir(frames_root)
        if f.endswith(".mp4"))
    print(f"C-RADIOv4-H semantic pass: {len(segments)} segments, "
          f"{args.n_components} PCA components")

    # Load model
    from transformers import AutoModel
    radio_model = AutoModel.from_pretrained(
        "nvidia/C-RADIOv4-H", trust_remote_code=True
    ).to(device)
    radio_model.eval()
    radio_model.requires_grad_(False)

    # Probe feature dim (first CUDA call may be slow due to kernel compilation)
    print(f"  Probing feature dim (first forward pass, may take a minute)...", flush=True)
    with torch.no_grad():
        _d = torch.zeros(1, 3, PATCH_SIZE * 2, PATCH_SIZE * 2, device=device)
        _, _f = radio_model(_d)
        feat_dim = _f.shape[-1]
    print(f"  Loaded on {device}, feat_dim={feat_dim}", flush=True)

    def pad_and_forward(img_pil):
        w_img, h_img = img_pil.size
        hp = (h_img + PATCH_SIZE - 1) // PATCH_SIZE
        wp = (w_img + PATCH_SIZE - 1) // PATCH_SIZE
        h_pad = hp * PATCH_SIZE
        w_pad = wp * PATCH_SIZE

        img_np = np.array(img_pil, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

        pad_b = h_pad - h_img
        pad_r = w_pad - w_img
        if pad_b > 0 or pad_r > 0:
            img_t = F.pad(img_t, (0, pad_r, 0, pad_b), mode="reflect")

        with torch.no_grad():
            _, spatial = radio_model(img_t)
        return spatial[0].cpu().numpy(), hp, wp

    # Stage 1: PCA
    pca_path = output_root / "radio_pca.npz"
    if pca_path.exists():
        pca_data = np.load(str(pca_path))
        pca_mean = pca_data["mean"]
        pca_components = pca_data["components"]
        pca_mins = pca_data["mins"]
        pca_maxs = pca_data["maxs"]
        if pca_mean.shape[0] != feat_dim:
            print(f"  PCA dim mismatch ({pca_mean.shape[0]} vs {feat_dim}), refitting")
            pca_path.unlink()

    if not pca_path.exists():
        # Pick ~10 evenly spaced segments, dump all patches from all frames
        n_segs = min(10, len(segments))
        pick = np.linspace(0, len(segments) - 1, n_segs, dtype=int)
        print(f"  Fitting PCA on {n_segs} segments (full dump)...", flush=True)
        all_patches = []
        for si in pick:
            print(f"    {segments[si]}", flush=True)
            images = decode_video_segment(frames_root / segments[si])
            if not images:
                continue
            for img in images:
                patches, _, _ = pad_and_forward(img)
                all_patches.append(patches)

        all_patches = np.concatenate(all_patches, axis=0)
        print(f"  {all_patches.shape[0]} patches ({all_patches.shape[1]}D), fitting...")

        pca_mean = all_patches.mean(axis=0)
        centered = all_patches - pca_mean
        _, S, Vt = np.linalg.svd(centered, full_matrices=False)
        pca_components = Vt[:args.n_components]

        projected = centered @ pca_components.T
        pca_mins = projected.min(axis=0)
        pca_maxs = projected.max(axis=0)

        variance_explained = (S[:args.n_components] ** 2 / (S ** 2).sum() * 100)
        print(f"  PCA variance: {variance_explained}")

        np.savez(str(pca_path), mean=pca_mean, components=pca_components,
                 mins=pca_mins, maxs=pca_maxs)
        print(f"  Saved PCA to {pca_path}")

    # Stage 2: Encode all segments
    done, skipped = 0, 0
    t0 = time.time()

    for seg_name in segments:
        out_path = sem_dir / seg_name  # same name, .mp4
        if out_path.exists():
            skipped += 1
            done += 1
            continue

        images = decode_video_segment(frames_root / seg_name)
        if not images:
            done += 1
            continue

        w_img, h_img = images[0].size
        cmd = ["ffmpeg", "-y", "-v", "quiet",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w_img}x{h_img}", "-r", "30",
               "-i", "pipe:0",
               "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p",
               "-g", str(len(images)),
               str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        for img in images:
            patches, hp, wp = pad_and_forward(img)
            projected = (patches - pca_mean) @ pca_components.T

            for c in range(args.n_components):
                rng = pca_maxs[c] - pca_mins[c]
                if rng > 1e-6:
                    projected[:, c] = (projected[:, c] - pca_mins[c]) / rng
                else:
                    projected[:, c] = 0.5
            projected = np.clip(projected * 255, 0, 255).astype(np.uint8)

            pca_map = projected.reshape(hp, wp, 3)
            pca_full = np.array(
                Image.fromarray(pca_map).resize((w_img, h_img), Image.BILINEAR))
            proc.stdin.write(pca_full.tobytes())

        proc.stdin.close()
        proc.wait()
        done += 1

        if done % 1 == 0 or done == len(segments):
            elapsed = time.time() - t0
            processed = done - skipped
            sps = processed / max(elapsed, 1)
            eta = (len(segments) - done) / max(sps, 1e-6)
            eta_str = f"{eta / 3600:.1f}h" if eta > 3600 else f"{eta / 60:.0f}m"
            print(f"  [{100 * done / len(segments):5.1f}%] "
                  f"{done}/{len(segments)} ({skipped} skipped) "
                  f"{sps:.1f} seg/s  ETA {eta_str}", flush=True)

        # Preview every 10
        if done % 10 == 1:
            try:
                viz_path = str(output_root / "_preview_semantic.mp4")
                cmd_read = ["ffmpeg", "-v", "quiet", "-i", str(out_path),
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                raw_sem = subprocess.run(cmd_read, capture_output=True).stdout
                dfs = w_img * h_img * 3
                ndf = len(raw_sem) // dfs
                npv = min(len(images), ndf)

                cmd_viz = ["ffmpeg", "-y", "-v", "quiet",
                           "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w_img * 2}x{h_img}", "-r", "30",
                           "-i", "pipe:0",
                           "-c:v", "libx264", "-crf", "20",
                           "-pix_fmt", "yuv420p", viz_path]
                pviz = subprocess.Popen(cmd_viz, stdin=subprocess.PIPE)
                for fi in range(npv):
                    rgb_f = np.array(images[fi])
                    sem_f = np.frombuffer(
                        raw_sem[fi * dfs:(fi + 1) * dfs],
                        dtype=np.uint8).reshape(h_img, w_img, 3)
                    frame = np.concatenate([rgb_f, sem_f], axis=1)
                    pviz.stdin.write(frame.tobytes())
                pviz.stdin.close()
                pviz.wait()
                print(f"  Preview: {viz_path}", flush=True)
            except Exception as e:
                print(f"  Preview failed: {e}", flush=True)

        if done % 50 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    elapsed = time.time() - t0
    print(f"\nDone: {done} segs ({skipped} skipped) in {elapsed / 60:.1f}min")


if __name__ == "__main__":
    main()
