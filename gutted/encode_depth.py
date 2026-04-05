#!/usr/bin/env python3
"""DA3 depth label generation for video segments.

Output: labels/depth/{seq_name}.mp4 — grayscale depth as RGB mp4

Usage:
    python -m encode_depth --frames data/frames --output data/labels
"""

import argparse
import gc
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# DA3 source path — adjust if needed
DA3_PATH = os.path.join(os.path.dirname(__file__),
    "..", "gamer", "game_world", "mineWorld", "depth_anything_v3", "src")
if not os.path.isdir(DA3_PATH):
    # Try common locations
    for candidate in [
        os.path.expanduser("~/Documents/gamer/game_world/mineWorld/depth_anything_v3/src"),
        "C:/Users/forre/Documents/gamer/game_world/mineWorld/depth_anything_v3/src",
    ]:
        if os.path.isdir(candidate):
            DA3_PATH = candidate
            break


def decode_video_segment(path, target_h=None, target_w=None):
    """Decode mp4 to numpy array of frames."""
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if not probe.stdout.strip():
        return [], 0, 0
    w, h = map(int, probe.stdout.strip().split(","))
    if target_h and target_w:
        w, h = target_w, target_h

    cmd = ["ffmpeg", "-v", "quiet", "-i", str(path),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    if target_h:
        cmd = ["ffmpeg", "-v", "quiet", "-i", str(path),
               "-vf", f"scale={w}:{h}",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (h * w * 3)
    if n == 0:
        return [], w, h
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)
    images = [Image.fromarray(buf[i]) for i in range(n)]
    return images, w, h


def main():
    parser = argparse.ArgumentParser(description="DA3 depth encoding")
    parser.add_argument("--frames", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--da3-model", default="large",
                        choices=["nested", "giant", "large", "base", "small"])
    args = parser.parse_args()

    # Add DA3 to path
    if DA3_PATH not in sys.path:
        sys.path.insert(0, DA3_PATH)
    print(f"DA3 source: {DA3_PATH}", flush=True)

    from depth_anything_3.api import DepthAnything3

    DA3_MODELS = {
        "giant": "depth-anything/DA3-GIANT",
        "nested": "depth-anything/DA3NESTED-GIANT-LARGE-1.1",
        "large": "depth-anything/DA3-LARGE",
        "base": "depth-anything/DA3-BASE",
        "small": "depth-anything/DA3-SMALL",
    }

    frames_root = pathlib.Path(args.frames)
    output_root = pathlib.Path(args.output)
    depth_dir = output_root / "depth"
    depth_dir.mkdir(parents=True, exist_ok=True)

    segments = sorted(f for f in os.listdir(frames_root) if f.endswith(".mp4"))
    print(f"DA3 depth pass: {len(segments)} segments", flush=True)

    repo_id = DA3_MODELS[args.da3_model]
    print(f"Loading {repo_id}...", flush=True)
    model = DepthAnything3.from_pretrained(repo_id)
    model = model.to(args.device)
    model.eval()
    print(f"  Loaded on {args.device}", flush=True)

    done, skipped = 0, 0
    t0 = time.time()

    for seg_name in segments:
        out_path = depth_dir / seg_name
        if out_path.exists():
            skipped += 1
            done += 1
            continue

        images, w_img, h_img = decode_video_segment(frames_root / seg_name)
        if not images:
            done += 1
            continue

        # Multi-frame inference
        try:
            pred = model.inference(images, ref_view_strategy="middle")
            depths = np.array(pred.depth)  # (N, H, W)

            # Sky mask
            sky_mask = None
            if hasattr(pred, 'sky') and pred.sky is not None:
                sky_raw = np.array(pred.sky).astype(np.float32)
                sky_mask = 1.0 / (1.0 + np.exp(-10.0 * (sky_raw - 0.3)))
        except Exception as e:
            print(f"  FAIL {seg_name}: {e}", flush=True)
            done += 1
            continue

        # Encode depth video
        cmd = ["ffmpeg", "-y", "-v", "quiet",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w_img}x{h_img}", "-r", "30",
               "-i", "pipe:0",
               "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p",
               "-g", str(len(images)),
               str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        for i in range(len(depths)):
            depth_t = torch.from_numpy(depths[i]).float()
            if depth_t.ndim == 2:
                depth_t = depth_t.unsqueeze(0)
            d_min, d_max = depth_t.min(), depth_t.max()
            d_range = d_max - d_min
            if d_range > 1e-3:
                depth_t = (depth_t - d_min) / d_range
            else:
                depth_t = torch.full_like(depth_t, 0.5)

            # Sky mask blend
            if sky_mask is not None and i < len(sky_mask):
                sky_t = torch.from_numpy(sky_mask[i]).float()
                if sky_t.ndim == 2:
                    sky_t = sky_t.unsqueeze(0)
                if sky_t.shape[1:] != depth_t.shape[1:]:
                    sky_t = F.interpolate(
                        sky_t.unsqueeze(0), size=depth_t.shape[1:],
                        mode="bilinear", align_corners=False).squeeze(0)
                depth_t = depth_t * (1.0 - sky_t) + sky_t

            # Resize to source resolution if needed
            if (depth_t.shape[1], depth_t.shape[2]) != (h_img, w_img):
                depth_t = F.interpolate(
                    depth_t.unsqueeze(0), size=(h_img, w_img),
                    mode="bilinear", align_corners=False).squeeze(0)

            d_np = (depth_t[0].clamp(0, 1).numpy() * 255).astype(np.uint8)
            d_rgb = np.stack([d_np, d_np, d_np], axis=-1)
            proc.stdin.write(d_rgb.tobytes())

        proc.stdin.close()
        proc.wait()
        done += 1

        if done % 1 == 0:
            elapsed = time.time() - t0
            processed = done - skipped
            sps = processed / max(elapsed, 1)
            eta = (len(segments) - done) / max(sps, 1e-6)
            eta_str = f"{eta/3600:.1f}h" if eta > 3600 else f"{eta/60:.0f}m"
            print(f"  [{100*done/len(segments):5.1f}%] "
                  f"{done}/{len(segments)} ({skipped} skipped) "
                  f"{sps:.1f} seg/s  ETA {eta_str}", flush=True)

        if done % 10 == 1:
            try:
                viz_path = str(output_root / "_preview_depth.mp4")
                cmd_read = ["ffmpeg", "-v", "quiet", "-i", str(out_path),
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                raw_d = subprocess.run(cmd_read, capture_output=True).stdout
                dfs = w_img * h_img * 3
                npv = min(len(images), len(raw_d) // dfs)
                cmd_viz = ["ffmpeg", "-y", "-v", "quiet",
                           "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{w_img*2}x{h_img}", "-r", "30",
                           "-i", "pipe:0",
                           "-c:v", "libx264", "-crf", "20",
                           "-pix_fmt", "yuv420p", viz_path]
                pviz = subprocess.Popen(cmd_viz, stdin=subprocess.PIPE)
                for fi in range(npv):
                    rgb_f = np.array(images[fi])
                    d_f = np.frombuffer(raw_d[fi*dfs:(fi+1)*dfs],
                                        dtype=np.uint8).reshape(h_img, w_img, 3)
                    frame = np.concatenate([rgb_f, d_f], axis=1)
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
    print(f"\nDone: {done} segs ({skipped} skipped) in {elapsed/60:.1f}min",
          flush=True)


if __name__ == "__main__":
    main()
