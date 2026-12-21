"""DTA v1 locates shared boundaries on a smoothed frame-difference curve."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from dta.motion import frame_differences
from dta.segmentation import partition, shared_keyframes
from dta.signals import local_extrema, moving_average
from dta.video import read_video


def extract(video):
    cv2.setNumThreads(1)
    fps, clock, gray = read_video(video)
    activity = moving_average(frame_differences(gray), width=20)
    radius = max(1, round(0.055 * fps))
    threshold = np.percentile(activity, 95) * 20 / 100
    extrema = local_extrema(activity, radius, threshold)
    groups = shared_keyframes(activity, extrema, beta=0.2)
    cuts = [group[0] for group in groups[1:]]
    return {"version": "v1", **partition(clock, cuts, groups)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.video), allow_nan=False))
