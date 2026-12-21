"""Source timestamps and synchronized grayscale frames from FFmpeg."""

import json
import subprocess
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np

_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def probe(video):
    """Read presentation times including the exclusive endpoint."""
    fields = (
        "stream=r_frame_rate,avg_frame_rate,time_base,start_pts,duration_ts:"
        "frame=best_effort_timestamp,pkt_duration,duration"
    )
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", fields]
    data = json.loads(subprocess.check_output([*cmd, "-of", "json", video]))
    stream, frames = data["streams"][0], data["frames"]
    pts = [int(frame["best_effort_timestamp"]) for frame in frames]
    if not pts or any(a >= b for a, b in pairwise(pts)):
        raise ValueError(f"Expected strictly increasing display-frame PTS in {video}")
    last = frames[-1]
    duration = int(last.get("duration", last.get("pkt_duration", 0)))
    end = (
        pts[-1] + duration
        if duration > 0
        else int(stream.get("start_pts", pts[0])) + int(stream["duration_ts"])
    )
    if end <= pts[-1]:
        raise ValueError(f"Unknown end time for {video}")
    for key in ("r_frame_rate", "avg_frame_rate"):
        try:
            fps = float(Fraction(stream[key]))
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        if fps > 0:
            return fps, (np.array([*pts, end], np.int64) - pts[0]) * float(
                Fraction(stream["time_base"])
            )
    raise ValueError(f"Missing positive nominal frame rate in {video}")


def decoder(video):
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        video,
        "-map",
        "0:v:0",
        "-an",
        "-vsync",
        "0",
        "-enc_time_base",
        "-1",
    ]


def frames(video, *, tracking=False):
    """Use smaller RGB thumbnails for appearance and grayscale frames for tracking."""
    width, height, pixels = (320, 180, "gray") if tracking else (64, 64, "rgb24")
    cmd = [
        *decoder(video),
        "-vf",
        f"scale={width}:{height}:flags=area",
        "-pix_fmt",
        pixels,
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]
    size = width * height * (1 if tracking else 3)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            while buf := proc.stdout.read(size):
                if len(buf) != size:
                    raise ValueError(f"Incomplete frame in {video}")
                frame = np.frombuffer(buf, np.uint8)
                if tracking:
                    yield frame.reshape(height, width)
                else:
                    rgb = frame.reshape(height, width, 3)
                    yield np.rint(np.einsum("hwc,c->hw", rgb, _LUMA)).astype(np.uint8)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            if proc.poll() is None:
                proc.kill()


def read_video(video):
    path = Path(video).resolve()
    fps, clock = probe(path)
    gray = np.stack(list(frames(path)))
    if len(gray) != len(clock) - 1:
        raise ValueError(f"Decoded frames and timestamps differ in {video}")
    return fps, clock, gray
