#!/usr/bin/env python3
"""Fix frame 0 in flow mkv files — replace blue frame with copy of frame 1."""

import os
import subprocess
import sys
import tempfile

FLOW_DIR = os.path.join(os.path.dirname(__file__), "data", "labels", "flow")


def fix_mkv(path):
    """Replace frame 0 with frame 1 in a flow mkv."""
    # Decode all frames
    cmd = ["ffmpeg", "-v", "quiet", "-i", path,
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True).stdout

    # Probe dimensions
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", path], capture_output=True, text=True)
    w, h = map(int, probe.stdout.strip().split(","))
    frame_size = w * h * 3
    n = len(raw) // frame_size

    if n < 2:
        return False

    # Replace frame 0 with frame 1
    frames = bytearray(raw)
    frames[0:frame_size] = frames[frame_size:frame_size * 2]

    # Write back as lossless ffv1 mkv
    tmp = path + ".tmp"
    cmd_out = ["ffmpeg", "-y", "-v", "quiet",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", "30",
               "-i", "pipe:0",
               "-c:v", "ffv1", "-pix_fmt", "rgb24",
               tmp]
    proc = subprocess.Popen(cmd_out, stdin=subprocess.PIPE)
    proc.stdin.write(bytes(frames))
    proc.stdin.close()
    proc.wait()

    if proc.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
        os.replace(tmp, path)
        return True
    else:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def main():
    files = sorted(f for f in os.listdir(FLOW_DIR) if f.endswith(".mkv"))
    print(f"Fixing frame 0 in {len(files)} flow files...", flush=True)

    fixed = 0
    for i, f in enumerate(files):
        path = os.path.join(FLOW_DIR, f)
        if fix_mkv(path):
            fixed += 1
        if (i + 1) % 100 == 0 or i == len(files) - 1:
            print(f"  [{i+1}/{len(files)}] {fixed} fixed", flush=True)

    print(f"Done: {fixed}/{len(files)} fixed", flush=True)


if __name__ == "__main__":
    main()
