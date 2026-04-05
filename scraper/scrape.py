#!/usr/bin/env python3
"""YouTube video downloader using yt-dlp.

Downloads videos to trainingdata/raw_videos/ by default.
Optionally runs preprocessing after download.

Usage:
    python -m scraper.scrape --url https://youtube.com/watch?v=xxx
    python -m scraper.scrape --url URL --resolution 720 --fps 30
    python -m scraper.scrape --url URL --preprocess --height 360 --width 640
"""

import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "data", "raw_videos")


def download(url, output_dir=None, resolution=None, fps=None,
             format_str=None, cookies=None):
    """Download a YouTube video using yt-dlp.

    Args:
        url: YouTube URL (video or playlist).
        output_dir: Output directory. Default: trainingdata/raw_videos/
        resolution: Max resolution cap (e.g. 1080, 720). None = native.
        fps: Max FPS cap. None = native.
        format_str: yt-dlp format string override.
        cookies: Path to cookies file for age-restricted content.

    Returns:
        List of downloaded file paths.
    """
    output_dir = output_dir or DEFAULT_OUTPUT
    os.makedirs(output_dir, exist_ok=True)

    cmd = [sys.executable, "-m", "yt_dlp"]

    # Format selection
    if format_str:
        cmd += ["-f", format_str]
    elif resolution:
        cmd += ["-f", f"bestvideo[height<={resolution}]+bestaudio/best[height<={resolution}]/best"]
    else:
        cmd += ["-f", "bestvideo+bestaudio/best"]

    # FPS filter (yt-dlp supports fps in format filter)
    if fps and not format_str:
        # Rebuild format with fps constraint
        if resolution:
            cmd = [c for c in cmd if c != "-f"]
            cmd = [c for c in cmd if not c.startswith("bestvideo")]
            cmd += ["-f", f"bestvideo[height<={resolution}][fps<={fps}]+bestaudio/best"]
        else:
            cmd = [c for c in cmd if c != "-f"]
            cmd = [c for c in cmd if not c.startswith("bestvideo")]
            cmd += ["-f", f"bestvideo[fps<={fps}]+bestaudio/best"]

    # Output template
    cmd += [
        "--merge-output-format", "mp4",
        "-o", os.path.join(output_dir, "%(title)s.%(ext)s"),
        "--no-playlist" if "list=" not in url else "--yes-playlist",
        "--print-to-file", "after_move:filepath",
        os.path.join(output_dir, ".last_download.txt"),
    ]

    if cookies:
        cmd += ["--cookies", cookies]

    # Write info json for metadata
    cmd += ["--write-info-json", "--no-write-comments"]

    cmd.append(url)

    print(f"Downloading: {url}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"Cmd: {' '.join(cmd)}", flush=True)
    print(flush=True)

    proc = subprocess.run(cmd, text=True)

    if proc.returncode != 0:
        print(f"yt-dlp exited with code {proc.returncode}", flush=True)
        return []

    # Read downloaded file paths
    paths_file = os.path.join(output_dir, ".last_download.txt")
    paths = []
    if os.path.exists(paths_file):
        with open(paths_file) as f:
            paths = [line.strip() for line in f if line.strip()]
        os.remove(paths_file)

    print(f"\nDownloaded {len(paths)} file(s)", flush=True)
    for p in paths:
        size_mb = os.path.getsize(p) / 1e6 if os.path.exists(p) else 0
        print(f"  {os.path.basename(p)} ({size_mb:.1f} MB)", flush=True)

    return paths


def main():
    p = argparse.ArgumentParser(description="Download YouTube videos for training")
    p.add_argument("--url", required=True, help="YouTube URL (video or playlist)")
    p.add_argument("--output", default=None,
                   help=f"Output directory (default: {DEFAULT_OUTPUT})")
    p.add_argument("--resolution", type=int, default=None,
                   help="Max resolution cap (e.g. 1080, 720). Default: native")
    p.add_argument("--fps", type=int, default=None,
                   help="Max FPS cap. Default: native")
    p.add_argument("--format", default=None, dest="format_str",
                   help="yt-dlp format string override")
    p.add_argument("--cookies", default=None,
                   help="Path to cookies file for age-restricted content")

    # Preprocessing flags (forwarded to preprocess.py)
    p.add_argument("--preprocess", action="store_true",
                   help="Run preprocessing after download")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--target-fps", type=int, default=None)
    p.add_argument("--scale-method", default="lanczos",
                   choices=["lanczos", "spline", "ewa_lanczos",
                            "cascade_lanczos", "bicubic"])
    p.add_argument("--extract-frames", action="store_true")
    p.add_argument("--quality", type=int, default=100)
    p.add_argument("--seq-len", type=int, default=32)

    args = p.parse_args()

    paths = download(
        args.url,
        output_dir=args.output,
        resolution=args.resolution,
        fps=args.fps,
        format_str=args.format_str,
        cookies=args.cookies,
    )

    if args.preprocess and paths:
        from . import preprocess as pp
        for path in paths:
            print(f"\nPreprocessing: {path}", flush=True)
            pp.preprocess_video(
                input_path=path,
                output_video_dir=os.path.join(PROJECT_ROOT, "trainingdata", "preprocessed"),
                output_frames_dir=os.path.join(PROJECT_ROOT, "trainingdata", "frames"),
                height=args.height,
                width=args.width,
                fps=args.target_fps,
                scale_method=args.scale_method,
                extract_frames=args.extract_frames,
                quality=args.quality,
                seq_len=args.seq_len,
            )


if __name__ == "__main__":
    main()
