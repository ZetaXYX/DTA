"""Locate boundaries, select representative frames and form complete partitions."""

import math
from itertools import pairwise

import numpy as np

from .signals import MotionSignals


def partition(clock, cuts, groups):
    """Cuts mark the first frame of the following segment."""
    edges = [0, *cuts, len(clock) - 1]
    if len(edges) != len(groups) + 1 or any(a >= b for a, b in pairwise(edges)):
        raise ValueError("Expected ordered, nonempty segments")
    return {
        "length": edges[-1],
        "cuts": cuts,
        "segments": list(pairwise(edges)),
        "groups": groups,
        "boundary_pts": clock[edges].tolist(),
    }


def _rising_boundary(energy, valley: int, peak: int, beta: float) -> int:
    if beta == 0:
        return peak
    target = float(energy[peak] - beta * (energy[peak] - energy[valley]))
    if beta == 1:
        target = float(energy[valley])
    # Search backwards to choose the rising crossing closest to this peak.
    for left in range(peak - 1, valley - 1, -1):
        low, high = energy[left], energy[left + 1]
        if low <= target <= high and high > low:
            position = left + (target - low) / (high - low)
            return min(peak, max(valley + 1, math.floor(float(position) + 0.5)))
    raise ValueError(f"No rising crossing between valley {valley} and peak {peak}")


def shared_keyframes(energy, extrema, beta):
    """Group consecutive peaks around a trough. Share the rising boundary frame."""
    last = len(energy) - 1
    # A complete segment joins two peaks separated by at least one valley.
    labels = {}
    segments = []
    start = None
    for i, frame in enumerate(extrema):
        peak = (i == 0 or energy[frame] >= energy[extrema[i - 1]]) and (
            i + 1 == len(extrema) or energy[frame] >= energy[extrema[i + 1]]
        )
        labels[frame] = "peak" if peak else "valley"
        if peak and (start is None or labels[extrema[i - 1]] == "valley"):
            if start is not None:
                segments.append(extrema[start : i + 1])
            start = i

    if not segments:
        segments = [extrema.copy() if len(extrema) > 1 else sorted({0, last})]
    for before, after in zip(segments, segments[1:]):
        before[-1] = after[0] = _rising_boundary(energy, before[-2], before[-1], beta)
    segments[0][0], segments[-1][-1] = 0, last
    return segments


def _pattern_residual(vectors, speed):
    """Fraction of energy unexplained by a single spatial pattern."""
    total = speed @ speed
    if total == 0:
        return 0.0
    pattern = (speed @ vectors) / total
    return max(0.0, 1.0 - float(pattern @ pattern))


def _recovery_boundary(activity, low, start, peak, width):
    """Bisect the interval until recovery fills one peak-equivalent window."""
    excess = activity[start : peak + 1] - activity[low]
    area = np.cumsum((excess[1:] + excess[:-1]) / 2)
    end = min(peak, start + 1 + int(np.searchsorted(area, width * excess[-1])))
    return (start + end + 1) // 2


def motion_restarts(signals: MotionSignals, valleys, min_support):
    """Return trough, transfer peak and cut for each sustained motion restart."""
    activity = signals.activity
    tracked = signals.corner_speed
    travel = signals.displacement
    scale = float(travel.mean())
    events = []
    for (left, low, start), (peak, next_low, _) in pairwise(valleys):
        error = _pattern_residual(signals.vectors[left:peak], signals.speed[left:peak])
        # Measure displacement over the upper half of the rise and fall.
        first = low + int(
            np.argmax(activity[low : peak + 1] > (activity[low] + activity[peak]) / 2)
        )
        end = peak + int(
            np.argmax(activity[peak : next_low + 1] <= (activity[next_low] + activity[peak]) / 2)
        )
        support = float(travel[first : max(peak + 1, end)].mean()) / scale if scale > 0 else 0.0
        contrast = 1 - activity[low] / activity[peak]
        motion = 1 - tracked[low] / tracked[peak] if tracked[peak] > 0 else 0.0
        if min(contrast, motion) * error * min(1.0, support) > min_support:
            cut = _recovery_boundary(activity, low, start, peak, signals.window)
            events.append((low, peak, cut))
    return events


def segment_keyframes(clock, source, events, last_valley):
    """Map cuts to source frames and select up to three frames within each segment."""
    cuts = {int(source[k]): (a, b) for a, b, k in events if 0 < source[k] < len(source)}
    edges = [0, *cuts, len(source)]
    segments = list(pairwise(edges))
    groups = []
    incoming = None
    for left, right in segments:
        low, peak = cuts.get(right, (last_valley, None))
        if right - left <= 3:
            groups.append(list(range(left, right)))
        else:
            pre = left if incoming is None else min(int(source[incoming]), right - 3)
            if low is None:
                times = clock[pre:right]
                mid = pre + int(np.argmin(abs(2 * times - times[0] - times[-1])))
            else:
                mid = int(source[low])
            groups.append([pre, min(right - 2, max(pre + 1, mid)), right - 1])
        incoming = peak
    return list(cuts), groups
