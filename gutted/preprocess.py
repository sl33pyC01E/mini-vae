#!/usr/bin/env python3
"""Video preprocessing via ffmpeg.

Downscales, resamples FPS, and extracts frames from video files.
All scaling done through ffmpeg with explicit filter selection for quality.

Scaling methods:
  lanczos         -- sinc-windowed sinc, best general quality (default)
  spline          -- natural cubic spline, less ringing than lanczos
  ewa_lanczos     -- GPU-accelerated jinc-jinc via libplacebo (highest quality)
  cascade_lanczos -- two-pass downscale via intermediate resolution
  bicubic         -- fast, decent quality

FPS methods:
  drop   -- frame dropping (default, no blending artifacts)
  blend  -- frame blending via tblend

Usage:
    python -m scraper.preprocess --input video.mp4 --height 360 --width 640
    python -m scraper.preprocess --input videos/ --scale-method spline --extract-frames
    python -m scraper.preprocess --input video.mp4 --height 720 --width 1280 --fps 30 --extract-frames --seq-len 32
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_VIDEO_OUT = os.path.join(PROJECT_ROOT, "trainingdata", "preprocessed")
DEFAULT_FRAMES_OUT = os.path.join(PROJECT_ROOT, "trainingdata", "frames")

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"}


def probe_video(path):
    """Get video metadata via ffprobe.

    Returns dict with: width, height, fps, duration, codec, frames.
    """
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ffprobe failed: {result.stderr}", flush=True)
        return None

    data = json.loads(result.stdout)
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            w = int(stream.get("width", 0))
            h = int(stream.get("height", 0))
            # Parse FPS from r_frame_rate (e.g. "30/1" or "30000/1001")
            fps_str = stream.get("r_frame_rate", "30/1")
            num, den = map(int, fps_str.split("/"))
            fps = num / den if den else 30.0
            duration = float(data.get("format", {}).get("duration", 0))
            nb_frames = int(stream.get("nb_frames", 0))
            if nb_frames == 0 and duration > 0:
                nb_frames = int(duration * fps)
            return {
                "width": w, "height": h, "fps": round(fps, 3),
                "duration": duration, "codec": stream.get("codec_name", ""),
                "frames": nb_frames, "path": path,
            }
    return None


def _check_gpu_available():
    """Check if CUDA hardware accel is available in ffmpeg."""
    try:
        r = subprocess.run(["ffmpeg", "-hwaccels"], capture_output=True, text=True, timeout=5)
        return "cuda" in r.stdout
    except Exception:
        return False


def _build_scale_filter(width, height, method, lanczos_taps=5, gpu=False):
    """Build ffmpeg scale filter string for the given method."""
    if gpu and method in ("lanczos", "bicubic"):
        # scale_cuda: GPU-accelerated, supports lanczos and bicubic
        interp = "lanczos" if method == "lanczos" else "bicubic"
        return f"scale_cuda={width}:{height}:interp_algo={interp}"
    if method == "lanczos":
        return (f"scale={width}:{height}:"
                f"flags=lanczos:param0={lanczos_taps}:"
                f"sws_flags=lanczos+full_chroma_int+accurate_rnd+full_chroma_inp")
    elif method == "spline":
        return (f"scale={width}:{height}:"
                f"flags=spline:"
                f"sws_flags=spline+full_chroma_int+accurate_rnd+full_chroma_inp")
    elif method == "bicubic":
        return (f"scale={width}:{height}:"
                f"flags=bicubic:"
                f"sws_flags=bicubic+full_chroma_int+accurate_rnd")
    elif method == "ewa_lanczos":
        # libplacebo GPU-based EWA Lanczos
        return f"libplacebo=w={width}:h={height}:upscaler=ewa_lanczos:downscaler=ewa_lanczos"
    elif method == "cascade_lanczos":
        # Two-pass: first to 2x target, then to target
        mid_w = width * 2
        mid_h = height * 2
        return (f"scale={mid_w}:{mid_h}:"
                f"flags=lanczos:param0={lanczos_taps}:"
                f"sws_flags=lanczos+full_chroma_int+accurate_rnd,"
                f"scale={width}:{height}:"
                f"flags=lanczos:param0={lanczos_taps}:"
                f"sws_flags=lanczos+full_chroma_int+accurate_rnd+full_chroma_inp")
    else:
        raise ValueError(f"Unknown scale method: {method}")


def _build_fps_filter(fps, method):
    """Build ffmpeg FPS filter string."""
    if method == "drop":
        return f"fps={fps}"
    elif method == "blend":
        return f"fps={fps},tblend=all_mode=average"
    else:
        raise ValueError(f"Unknown FPS method: {method}")


def preprocess_video(input_path, output_video_dir=None, output_frames_dir=None,
                     height=None, width=None, fps=None,
                     scale_method="lanczos", lanczos_taps=5,
                     fps_method="drop",
                     extract_frames=False, quality=100, seq_len=32,
                     codec="h264", crf=18):
    """Preprocess a single video file.

    Args:
        input_path: Path to input video.
        output_video_dir: Dir for preprocessed video. None = skip video output.
        output_frames_dir: Dir for extracted frames. None = skip frame extraction.
        height/width: Target resolution. None = native.
        fps: Target FPS. None = native.
        scale_method: Downscaling algorithm.
        lanczos_taps: Lanczos filter size (3 or 5).
        fps_method: FPS resampling method.
        extract_frames: Whether to extract frames.
        quality: WebP quality for frame output (1-100).
        seq_len: Frames per sequence directory.
        codec: Output video codec.
        crf: Output video CRF quality.
    """
    info = probe_video(input_path)
    if info is None:
        print(f"  Could not probe: {input_path}", flush=True)
        return

    basename = os.path.splitext(os.path.basename(input_path))[0]
    # Sanitize for filesystem
    safe_name = re.sub(r'[^\w\-.]', '_', basename)

    need_scale = height is not None and width is not None
    need_fps = fps is not None and fps != info["fps"]
    need_video = output_video_dir is not None and (need_scale or need_fps)

    # Auto-detect GPU
    use_gpu = _check_gpu_available()
    if use_gpu:
        print(f"  GPU acceleration: CUDA available", flush=True)

    print(f"  Source: {info['width']}x{info['height']} @ {info['fps']}fps, "
          f"{info['frames']} frames, {info['duration']:.1f}s", flush=True)
    if need_scale:
        print(f"  Target: {width}x{height}, method={scale_method}"
              f"{' (GPU)' if use_gpu else ' (CPU)'}", flush=True)
    if need_fps:
        print(f"  Target FPS: {fps}, method={fps_method}", flush=True)

    # -- Preprocessed video output --
    if need_video and output_video_dir:
        os.makedirs(output_video_dir, exist_ok=True)
        out_path = os.path.join(output_video_dir, f"{safe_name}.mp4")

        if os.path.exists(out_path):
            print(f"  SKIP (exists): {out_path}", flush=True)
        else:
            # Build filter chain
            scale_filter = None
            if need_scale:
                if scale_method == "ewa_lanczos":
                    test = subprocess.run(
                        ["ffmpeg", "-filters"], capture_output=True, text=True)
                    if "libplacebo" not in test.stdout:
                        print("  WARNING: libplacebo not available, "
                              "falling back to lanczos", flush=True)
                        scale_method = "lanczos"
                scale_filter = _build_scale_filter(
                    width, height, scale_method, lanczos_taps, gpu=use_gpu)

            # Build command
            if use_gpu and scale_method not in ("ewa_lanczos", "spline", "cascade_lanczos"):
                # Full GPU pipeline: CUDA decode -> scale_cuda -> NVENC
                # FPS handled via -r flag (no CPU round-trip)
                cmd = ["ffmpeg", "-y",
                       "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                       "-i", input_path]
                if scale_filter:
                    cmd += ["-vf", scale_filter]
                if need_fps:
                    if fps_method == "drop":
                        cmd += ["-r", str(fps)]
                    else:
                        # blend needs CPU filter, fall through to CPU path
                        pass

                # NVENC encoder
                if codec == "h264":
                    cmd += ["-c:v", "h264_nvenc", "-cq", str(crf),
                            "-preset", "p7"]
                elif codec == "h265":
                    cmd += ["-c:v", "hevc_nvenc", "-cq", str(crf),
                            "-preset", "p7"]
                elif codec == "copy":
                    cmd += ["-c:v", "copy"]
            else:
                # CPU pipeline
                filters = []
                if need_fps:
                    filters.append(_build_fps_filter(fps, fps_method))
                if scale_filter:
                    filters.append(scale_filter)
                vf = ",".join(filters) if filters else None
                cmd = ["ffmpeg", "-y", "-i", input_path]
                if vf:
                    if scale_method == "ewa_lanczos":
                        cmd = ["ffmpeg", "-y",
                               "-init_hw_device", "vulkan",
                               "-i", input_path]
                    cmd += ["-vf", vf]

                if codec == "h264":
                    cmd += ["-c:v", "libx264", "-crf", str(crf),
                            "-preset", "slow", "-pix_fmt", "yuv420p"]
                elif codec == "h265":
                    cmd += ["-c:v", "libx265", "-crf", str(crf),
                            "-preset", "slow", "-pix_fmt", "yuv420p"]
                elif codec == "copy":
                    cmd += ["-c:v", "copy"]

            cmd += ["-c:a", "aac", "-b:a", "128k", out_path]

            print(f"  Encoding: {out_path}", flush=True)
            print(f"  CMD: {' '.join(cmd)}", flush=True)
            proc = subprocess.Popen(
                cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1)
            # Stream ffmpeg progress from stderr
            _last_print = time.time()
            _stderr_buf = ""
            for line in proc.stderr:
                _stderr_buf += line
                if "frame=" in line and time.time() - _last_print > 2.0:
                    # Parse progress: "frame=  1234 fps= 45 ..."
                    parts = line.strip()
                    print(f"  {parts}", flush=True)
                    _last_print = time.time()
            proc.wait()
            if proc.returncode != 0:
                # Fall back to CPU if GPU fails
                if use_gpu:
                    print(f"  GPU encode failed, falling back to CPU...", flush=True)
                    cmd = ["ffmpeg", "-y", "-i", input_path]
                    vf_cpu = []
                    if need_fps:
                        vf_cpu.append(_build_fps_filter(fps, fps_method))
                    if need_scale:
                        vf_cpu.append(_build_scale_filter(
                            width, height, scale_method, lanczos_taps, gpu=False))
                    if vf_cpu:
                        cmd += ["-vf", ",".join(vf_cpu)]
                    cmd += ["-c:v", "libx264", "-crf", str(crf),
                            "-preset", "slow", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "128k", out_path]
                    proc = subprocess.Popen(
                        cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
                        text=True, bufsize=1)
                    _stderr_buf = ""
                    for line in proc.stderr:
                        _stderr_buf += line
                        if "frame=" in line:
                            print(f"  {line.strip()}", flush=True)
                    proc.wait()
                if proc.returncode != 0:
                    print(f"  ffmpeg error: {_stderr_buf[-500:]}", flush=True)
                    return
            size_mb = os.path.getsize(out_path) / 1e6
            print(f"  Done: {size_mb:.1f} MB", flush=True)

    # -- Segment extraction (split into seq_len-frame video clips) --
    if extract_frames and output_frames_dir:
        src = input_path
        if need_video and output_video_dir:
            candidate = os.path.join(output_video_dir, f"{safe_name}.mp4")
            if os.path.exists(candidate):
                src = candidate

        src_info = probe_video(src) if src != input_path else info
        if src_info is None:
            src_info = info

        os.makedirs(output_frames_dir, exist_ok=True)

        out_fps = fps if fps else src_info["fps"]
        total_frames = int(src_info["duration"] * out_fps)
        seg_duration = seq_len / out_fps
        n_seqs = max(1, math.ceil(total_frames / seq_len))

        print(f"  Splitting into ~{n_seqs} clips of {seq_len} frames "
              f"({seg_duration:.2f}s each)", flush=True)

        # Find next available seq index
        existing = [f for f in os.listdir(output_frames_dir)
                    if f.startswith("seq_") and f.endswith(".mp4")]
        if existing:
            max_idx = max(int(f.split("_")[1].split(".")[0]) for f in existing)
            seq_start = max_idx + 1
        else:
            seq_start = 0

        # Build filter chain for segments (scale only, fps via -r)
        seg_scale = None
        seg_fps_flag = None  # -r value for output fps
        seg_fps_vf = None    # CPU vf filter for blend mode

        if fps and not need_video:
            if fps_method == "drop":
                seg_fps_flag = str(fps)
            else:
                seg_fps_vf = _build_fps_filter(fps, fps_method)
        if need_scale and not need_video:
            seg_scale = _build_scale_filter(
                width, height, scale_method, lanczos_taps,
                gpu=(use_gpu and scale_method not in ("ewa_lanczos", "spline", "cascade_lanczos")))

        seg_pattern = os.path.join(output_frames_dir, f"seq_%05d.mp4")
        kf_interval = int(seq_len)

        if use_gpu and not seg_fps_vf:
            # Full GPU: decode -> optional scale_cuda -> -r fps -> NVENC
            cmd = ["ffmpeg", "-y",
                   "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                   "-i", src]
            if seg_scale:
                cmd += ["-vf", seg_scale]
            if seg_fps_flag:
                cmd += ["-r", seg_fps_flag]
            cmd += ["-c:v", "h264_nvenc", "-cq", str(max(crf, 12)),
                    "-preset", "p4",
                    "-g", str(kf_interval),
                    "-an",
                    "-f", "segment",
                    "-segment_time", str(seg_duration),
                    "-segment_start_number", str(seq_start),
                    "-reset_timestamps", "1",
                    seg_pattern]
        else:
            # CPU fallback (blend mode or no GPU)
            filters = []
            if seg_fps_vf:
                filters.append(seg_fps_vf)
            if seg_scale:
                filters.append(seg_scale)
            vf = ",".join(filters) if filters else None
            cmd = ["ffmpeg", "-y", "-i", src]
            if vf:
                cmd += ["-vf", vf]
            if seg_fps_flag:
                cmd += ["-r", seg_fps_flag]
            cmd += ["-c:v", "libx264", "-crf", str(max(crf, 12)),
                    "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-g", str(kf_interval),
                    "-an",
                    "-f", "segment",
                    "-segment_time", str(seg_duration),
                    "-segment_start_number", str(seq_start),
                    "-reset_timestamps", "1",
                    seg_pattern]

        print(f"  CMD: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(
            cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1)
        _stderr_buf = ""
        _last_seg_print = time.time()
        for line in proc.stderr:
            _stderr_buf += line
            if "frame=" in line and time.time() - _last_seg_print > 2.0:
                print(f"  {line.strip()}", flush=True)
                _last_seg_print = time.time()
        proc.wait()

        if proc.returncode != 0:
            # GPU fallback
            if use_gpu:
                print(f"  GPU segment failed, falling back to CPU...", flush=True)
                vf = ",".join(seg_filters) if seg_filters else None
                cmd = ["ffmpeg", "-y", "-i", src]
                if vf:
                    cmd += ["-vf", vf]
                cmd += ["-c:v", "libx264", "-crf", str(max(crf, 12)),
                        "-preset", "fast", "-pix_fmt", "yuv420p",
                        "-an",
                        "-f", "segment",
                        "-segment_time", str(seg_duration),
                        "-segment_start_number", str(seq_start),
                        "-reset_timestamps", "1",
                        seg_pattern]
                proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"  ffmpeg error: {proc.stderr[-500:]}", flush=True)
                return

        # Count created segments
        new_segs = sorted(f for f in os.listdir(output_frames_dir)
                          if f.startswith("seq_") and f.endswith(".mp4"))
        n_new = len(new_segs) - len(existing)
        total_seg_size = sum(
            os.path.getsize(os.path.join(output_frames_dir, f))
            for f in new_segs) / 1e6
        print(f"  Created {n_new} segments ({total_seg_size:.1f} MB total)",
              flush=True)

        # Verify a segment
        if new_segs:
            test_seg = os.path.join(output_frames_dir, new_segs[-1])
            test_info = probe_video(test_seg)
            if test_info:
                print(f"  Verify: {test_info['width']}x{test_info['height']} "
                      f"@ {test_info['fps']}fps, {test_info['frames']} frames",
                      flush=True)


def play_segment(path, loop=False):
    """Play a video segment using ffplay."""
    cmd = ["ffplay", "-autoexit"]
    if loop:
        cmd += ["-loop", "0"]
    cmd.append(str(path))
    print(f"Playing: {path}", flush=True)
    subprocess.run(cmd)


def list_segments(segments_dir):
    """List all video segments with info."""
    segs = sorted(f for f in os.listdir(segments_dir)
                  if f.startswith("seq_") and f.endswith(".mp4"))
    print(f"Found {len(segs)} segments in {segments_dir}")
    total_size = 0
    for s in segs:
        p = os.path.join(segments_dir, s)
        sz = os.path.getsize(p)
        total_size += sz
        info = probe_video(p)
        if info:
            print(f"  {s}: {info['width']}x{info['height']} "
                  f"@ {info['fps']}fps, {info['frames']}f, "
                  f"{sz/1e6:.1f}MB")
    print(f"Total: {total_size/1e6:.1f} MB")
    return segs


def preprocess_directory(input_dir, **kwargs):
    """Preprocess all videos in a directory."""
    videos = sorted(
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in VIDEO_EXTS)

    if not videos:
        print(f"No videos found in {input_dir}", flush=True)
        return

    print(f"Found {len(videos)} videos in {input_dir}", flush=True)
    for i, vname in enumerate(videos):
        vpath = os.path.join(input_dir, vname)
        print(f"\n[{i+1}/{len(videos)}] {vname}", flush=True)
        preprocess_video(input_path=vpath, **kwargs)


def main():
    p = argparse.ArgumentParser(
        description="Preprocess videos via ffmpeg for training")

    # Input
    p.add_argument("--input", required=True,
                   help="Input video file or directory of videos")

    # Output
    p.add_argument("--output-video", default=DEFAULT_VIDEO_OUT,
                   help=f"Preprocessed video output dir (default: {DEFAULT_VIDEO_OUT})")
    p.add_argument("--output-frames", default=DEFAULT_FRAMES_OUT,
                   help=f"Frame output dir (default: {DEFAULT_FRAMES_OUT})")

    # Resolution
    p.add_argument("--height", type=int, default=None,
                   help="Target height. Default: native (no downscale)")
    p.add_argument("--width", type=int, default=None,
                   help="Target width. Default: native (no downscale)")

    # FPS
    p.add_argument("--fps", type=int, default=None,
                   help="Target FPS. Default: native")

    # Scaling
    p.add_argument("--scale-method", default="lanczos",
                   choices=["lanczos", "spline", "ewa_lanczos",
                            "cascade_lanczos", "bicubic"],
                   help="Downscaling algorithm (default: lanczos)")
    p.add_argument("--lanczos-taps", type=int, default=5,
                   choices=[3, 5],
                   help="Lanczos filter size (default: 5)")

    # FPS method
    p.add_argument("--fps-method", default="drop",
                   choices=["drop", "blend"],
                   help="FPS resampling method (default: drop)")

    # Frame extraction
    p.add_argument("--extract-frames", action="store_true",
                   help="Extract frames to output-frames dir")
    p.add_argument("--quality", type=int, default=100,
                   help="WebP quality for frames, 1-100 (default: 100)")
    p.add_argument("--seq-len", type=int, default=48,
                   help="Frames per sequence directory (default: 48)")

    # Video encoding
    p.add_argument("--codec", default="h264",
                   choices=["h264", "h265", "copy"],
                   help="Output video codec (default: h264)")
    p.add_argument("--crf", type=int, default=18,
                   help="Video encoding CRF quality (default: 18, lower=better)")

    # Flags
    p.add_argument("--no-video", action="store_true",
                   help="Skip preprocessed video output (frames only)")

    args = p.parse_args()

    kwargs = dict(
        output_video_dir=None if args.no_video else args.output_video,
        output_frames_dir=args.output_frames,
        height=args.height,
        width=args.width,
        fps=args.fps,
        scale_method=args.scale_method,
        lanczos_taps=args.lanczos_taps,
        fps_method=args.fps_method,
        extract_frames=args.extract_frames,
        quality=args.quality,
        seq_len=args.seq_len,
        codec=args.codec,
        crf=args.crf,
    )

    if os.path.isdir(args.input):
        preprocess_directory(args.input, **kwargs)
    elif os.path.isfile(args.input):
        preprocess_video(input_path=args.input, **kwargs)
    else:
        print(f"Input not found: {args.input}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
