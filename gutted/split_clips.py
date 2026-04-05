#!/usr/bin/env python3
"""Split 48-frame clips into 24-frame clips.

Splits all mp4/mkv files in a directory into two halves.
Handles RGB frames, depth, flow (mkv), and semantic labels.

Usage:
    python split_clips.py
"""

import os
import subprocess
import sys

DATA = os.path.join(os.path.dirname(__file__), "data")

DIRS = [
    ("spark_frames/frames", "frames_24", ".mp4"),
    ("spark_labels/depth/depth", "labels_24/depth", ".mp4"),
    ("spark_labels/flow/flow", "labels_24/flow", ".mkv"),
    ("spark_labels/dino/dino", "labels_24/dino", ".mp4"),
]


def split_video(src, dst_a, dst_b, n_frames=24, ext=".mp4"):
    """Split a video into two halves of n_frames each."""
    codec = "copy"  # fast, no re-encode
    # First half: frames 0-23
    cmd_a = ["ffmpeg", "-y", "-v", "quiet",
             "-i", src,
             "-frames:v", str(n_frames),
             "-c", codec, "-an", dst_a]
    # Second half: skip first 24 frames
    cmd_b = ["ffmpeg", "-y", "-v", "quiet",
             "-i", src,
             "-vf", f"select='gte(n\\,{n_frames})',setpts=PTS-STARTPTS",
             "-frames:v", str(n_frames),
             "-an", dst_b]
    if ext == ".mkv":
        # For lossless flow mkv, keep codec
        cmd_b = ["ffmpeg", "-y", "-v", "quiet",
                 "-i", src,
                 "-vf", f"select='gte(n\\,{n_frames})',setpts=PTS-STARTPTS",
                 "-frames:v", str(n_frames),
                 "-c:v", "ffv1", "-an", dst_b]

    subprocess.run(cmd_a, capture_output=True)
    subprocess.run(cmd_b, capture_output=True)


def main():
    for src_rel, dst_rel, ext in DIRS:
        src_dir = os.path.join(DATA, src_rel)
        dst_dir = os.path.join(DATA, dst_rel)
        os.makedirs(dst_dir, exist_ok=True)

        if not os.path.isdir(src_dir):
            print(f"SKIP: {src_dir} not found")
            continue

        files = sorted(f for f in os.listdir(src_dir)
                       if f.endswith(ext))
        print(f"{src_rel}: {len(files)} files -> {dst_rel}", flush=True)

        for i, f in enumerate(files):
            src_path = os.path.join(src_dir, f)
            name = os.path.splitext(f)[0]
            idx_a = i * 2
            idx_b = i * 2 + 1
            dst_a = os.path.join(dst_dir, f"seq_{idx_a:05d}{ext}")
            dst_b = os.path.join(dst_dir, f"seq_{idx_b:05d}{ext}")

            if os.path.exists(dst_a) and os.path.exists(dst_b):
                continue

            split_video(src_path, dst_a, dst_b, n_frames=24, ext=ext)

            if (i + 1) % 50 == 0 or i == len(files) - 1:
                print(f"  [{i+1}/{len(files)}]", flush=True)

        print(f"  Done: {len(files) * 2} clips", flush=True)


if __name__ == "__main__":
    main()
