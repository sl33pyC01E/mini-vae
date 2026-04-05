#!/usr/bin/env python3
"""SEA-RAFT optical flow label generation for video segments.

Output: labels/flow/{seq_name}.mkv — lossless ffv1 (R=flow_x, G=flow_y, B=128)

Usage:
    python -m encode_flow --frames data/frames --output data/labels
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


def decode_video_segment(path):
    """Decode mp4 to list of PIL images."""
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if not probe.stdout.strip():
        return [], 0, 0
    w, h = map(int, probe.stdout.strip().split(","))
    cmd = ["ffmpeg", "-v", "quiet", "-i", str(path),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (h * w * 3)
    if n == 0:
        return [], w, h
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n, h, w, 3)
    images = [Image.fromarray(buf[i]) for i in range(n)]
    return images, w, h


def main():
    parser = argparse.ArgumentParser(description="SEA-RAFT flow encoding")
    parser.add_argument("--frames", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--flow-model", default="sea_raft_l",
                        help="ptlflow model: sea_raft_l, sea_raft_m, sea_raft_s")
    args = parser.parse_args()

    frames_root = pathlib.Path(args.frames)
    output_root = pathlib.Path(args.output)
    flow_dir = output_root / "flow"
    flow_dir.mkdir(parents=True, exist_ok=True)

    segments = sorted(f for f in os.listdir(frames_root) if f.endswith(".mp4"))
    print(f"SEA-RAFT flow pass: {len(segments)} segments", flush=True)

    # Load model — MUST use ckpt_path='things' or it loads random weights
    import ptlflow
    print(f"Loading {args.flow_model} (things)...", flush=True)
    model = ptlflow.get_model(args.flow_model, ckpt_path='things')
    model = model.to(args.device)
    model.eval()
    print(f"  Loaded on {args.device}", flush=True)

    done, skipped = 0, 0
    t0 = time.time()

    for seg_name in segments:
        out_name = os.path.splitext(seg_name)[0] + ".mkv"
        out_path = flow_dir / out_name
        if out_path.exists():
            skipped += 1
            done += 1
            continue

        images, w_img, h_img = decode_video_segment(frames_root / seg_name)
        if len(images) < 2:
            done += 1
            continue

        # Encode flow as lossless ffv1 mkv
        cmd = ["ffmpeg", "-y", "-v", "quiet",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w_img}x{h_img}", "-r", "30",
               "-i", "pipe:0",
               "-c:v", "ffv1", "-pix_fmt", "rgb24",
               str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        first_flow_rgb = None
        for i in range(1, len(images)):
            img1 = np.array(images[i-1], dtype=np.float32)
            img2 = np.array(images[i], dtype=np.float32)

            # ptlflow expects (B, 2, C, H, W) in [0, 1]
            img1_t = torch.from_numpy(img1 / 255.0).permute(2, 0, 1)  # (3, H, W) [0,1]
            img2_t = torch.from_numpy(img2 / 255.0).permute(2, 0, 1)

            images_t = torch.stack([img1_t, img2_t]).unsqueeze(0).to(args.device)
            # Pad to multiple of 8
            pad_h = (8 - h_img % 8) % 8
            pad_w = (8 - w_img % 8) % 8
            if pad_h > 0 or pad_w > 0:
                images_t = F.pad(images_t, [0, pad_w, 0, pad_h], mode="replicate")

            inputs = {"images": images_t}

            with torch.no_grad():
                preds = model(inputs)

            flow = preds["flows"][0, 0, :, :h_img, :w_img].cpu()  # (2, H, W)

            # Normalize: pixel displacement -> [-1, 1] -> [0, 255]
            flow_norm = flow.clone()
            flow_norm[0] = (flow[0] / (w_img / 2)).clamp(-1, 1)
            flow_norm[1] = (flow[1] / (h_img / 2)).clamp(-1, 1)

            fx_uint8 = ((flow_norm[0] + 1) / 2 * 255).to(torch.uint8).numpy()
            fy_uint8 = ((flow_norm[1] + 1) / 2 * 255).to(torch.uint8).numpy()

            flow_rgb = np.zeros((h_img, w_img, 3), dtype=np.uint8)
            flow_rgb[:, :, 0] = fx_uint8
            flow_rgb[:, :, 1] = fy_uint8
            flow_rgb[:, :, 2] = 128

            if first_flow_rgb is None:
                first_flow_rgb = flow_rgb.copy()
                # Write frame 0 as duplicate of frame 1's flow
                proc.stdin.write(first_flow_rgb.tobytes())
            proc.stdin.write(flow_rgb.tobytes())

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
                import cv2
                viz_path = str(output_root / "_preview_flow.mp4")

                # Read back flow mkv
                cmd_read = ["ffmpeg", "-v", "quiet", "-i", str(out_path),
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
                raw_f = subprocess.run(cmd_read, capture_output=True).stdout
                dfs = w_img * h_img * 3
                npv = min(len(images), len(raw_f) // dfs)

                # Encode arrow visualization
                cmd_viz = ["ffmpeg", "-y", "-v", "quiet",
                           "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w_img}x{h_img}", "-r", "30",
                           "-i", "pipe:0",
                           "-c:v", "libx264", "-crf", "20",
                           "-pix_fmt", "yuv420p", viz_path]
                pviz = subprocess.Popen(cmd_viz, stdin=subprocess.PIPE)

                arrow_step = 32
                arrow_scale = 0.5
                for fi in range(npv):
                    # Desaturated RGB background
                    bgr = cv2.cvtColor(np.array(images[fi]), cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    desat = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    frame = cv2.addWeighted(desat, 0.7, bgr, 0.3, 0)

                    # Decode flow from stored R/G channels
                    flow_rgb = np.frombuffer(
                        raw_f[fi * dfs:(fi + 1) * dfs],
                        dtype=np.uint8).reshape(h_img, w_img, 3)
                    fx_norm = flow_rgb[:, :, 0].astype(np.float32) / 255.0 * 2 - 1
                    fy_norm = flow_rgb[:, :, 1].astype(np.float32) / 255.0 * 2 - 1
                    fx = fx_norm * (w_img / 2) * arrow_scale
                    fy = fy_norm * (h_img / 2) * arrow_scale

                    # Draw arrows
                    for y in range(arrow_step // 2, h_img, arrow_step):
                        for x in range(arrow_step // 2, w_img, arrow_step):
                            dx, dy = fx[y, x], fy[y, x]
                            mag = (dx * dx + dy * dy) ** 0.5
                            if mag < 15.0:
                                continue
                            t = min(mag / 30.0, 1.0)
                            color = (0, int(255 * (1 - t)), int(255 * t))
                            cv2.arrowedLine(frame, (x, y),
                                            (int(x + dx), int(y + dy)),
                                            color, 1, tipLength=0.3)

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
