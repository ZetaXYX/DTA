"""DTA v2 adapts the time scale and checks for sustained motion between slowdowns."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from dta.motion import motion_fields, track_corner_motion
from dta.segmentation import motion_restarts, partition, segment_keyframes
from dta.signals import align_motion, confirmed_valleys, mean_pairwise_distance
from dta.video import frames, read_video


def extract(video):
    cv2.setNumThreads(1)
    path = Path(video).resolve()
    _, clock, gray = read_video(path)
    if len(gray) == 1:
        return {"version": "v2", **partition(clock, [], [[0]])}

    with closing(frames(path, tracking=True)) as stream:
        steps = track_corner_motion(stream, len(gray))
    layout, appearance, flow = motion_fields(gray)
    signals = align_motion(clock, layout, appearance, flow, steps)

    amplitude = np.sqrt(signals.activity)
    threshold = mean_pairwise_distance(amplitude)
    valleys = list(confirmed_valleys(amplitude, threshold))
    events = motion_restarts(signals, valleys, min_support=0.5)
    last_valley = valleys[-1][1] if valleys else None
    cuts, groups = segment_keyframes(clock, signals.source, events, last_valley)
    return {"version": "v2", **partition(clock, cuts, groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.video), allow_nan=False))
