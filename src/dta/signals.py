"""Temporal sampling, filtering and extrema detection on motion curves."""

from typing import NamedTuple

import numpy as np


def moving_average(values, width):
    """Use whole frames. At even widths the extra frame comes from the left."""
    padding = (width // 2, (width - 1) // 2)
    return np.convolve(np.pad(values, padding, mode="edge"), np.ones(width) / width, "valid")


def estimate_window(layout):
    """Estimate typical layout distance from a stratified grid of frame pairs."""
    n = len(layout)
    if n < 3:
        return 1
    t = np.arange(n) - (n - 1) / 2
    z = layout - np.outer(t, t @ layout / (t @ t))
    step = np.linalg.norm(np.diff(z, axis=0), axis=1).mean()
    if not step:
        return 1
    m = int(np.ceil(np.sqrt(n)))
    i = np.floor((np.arange(m * m) + 0.5) * n / (m * m)).astype(int)
    j = np.rot90(i.reshape(m, m)).ravel()
    return max(1, round(float(np.linalg.norm(z[i] - z[j], axis=1).mean() / step)))


def centered_average(values, width):
    """Center the window with fractional weights at its endpoints."""
    h = int((width - 1) // 2)
    f = (width - 1) / 2 - h
    pad = np.pad(values, h + 1, mode="edge")
    sums = np.r_[0.0, pad.cumsum()]
    inside = sums[2 * h + 2 : -1] - sums[1 : -2 * h - 2]
    return (inside + f * (pad[: len(values)] + pad[-len(values) :])) / width


def step_to_frame(x):
    """Move a step measurement to the adjacent frame centers."""
    return np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]


def net_displacement(relative, w):
    """Average signed displacement before taking the grid norm, then convert pixels to cells."""
    h = w // 2
    pad = np.pad(relative, ((h, h), (0, 0), (0, 0)), mode="edge")
    cum = np.concatenate((np.zeros_like(pad[:1]), pad.cumsum(0)))
    avg = (cum[w:] - cum[:-w]) / w
    if w % 2 == 0:
        avg = (avg[:-1] + avg[1:]) / 2
    d = np.linalg.norm(avg, axis=(1, 2)) / 4
    return step_to_frame(d)


class MotionSignals(NamedTuple):
    """Time-aligned observations with a mapping back to source frames."""

    source: np.ndarray
    vectors: np.ndarray
    speed: np.ndarray
    window: int
    activity: np.ndarray
    displacement: np.ndarray
    corner_speed: np.ndarray


def align_motion(clock, layout, appearance, flow, corner_steps):
    """Align motion to uniform time steps before estimating the smoothing window."""
    n = len(layout)
    step = (clock[-2] - clock[0]) / (n - 1)
    t = np.rint((clock - clock[0]) / step * 2**20)
    if np.any(np.diff(t) <= 0):
        t = clock - clock[0]
    src = np.arange(n)
    if n > 2 and np.ptp(np.diff(t[:-1])):
        pos = np.interp(np.linspace(0, t[-2], n), t[:-1], src)
        i = np.minimum(pos.astype(int), n - 2)
        u = (pos - i)[:, None]
        layout = layout[i] + u * (layout[i + 1] - layout[i])

        def resample(y, fraction):
            path = np.concatenate((np.zeros_like(y[:1]), y.cumsum(0)))
            return np.diff(path[i] + fraction * y[i], axis=0)

        appearance = resample(appearance, u)
        flow = resample(flow, u[:, :, None])
        src = np.ceil(pos).astype(int)
    speed = np.linalg.norm(appearance, axis=1)
    window = estimate_window(layout)
    activity = centered_average(np.sqrt(step_to_frame(speed**2)), window).clip(min=0)
    grid = np.linspace(t[0], t[-2], n)
    path = np.r_[0.0, corner_steps.cumsum()]
    corner_speed = centered_average(step_to_frame(np.diff(np.interp(grid, t[:-1], path))), window)
    return MotionSignals(
        src, appearance, speed, window, activity, net_displacement(flow, window), corner_speed
    )


def local_extrema(values, radius, min_change):
    """Merge nearby peaks and troughs whose amplitudes differ by at most min_change."""
    median = np.median(values)
    extrema = []
    for i, value in enumerate(values):
        left = max(0, i - radius)
        window = values[left : i + radius + 1]
        if i - left not in (window.argmax(), window.argmin()):
            continue
        if not extrema or abs(float(value) - float(values[extrema[-1]])) > min_change:
            extrema.append(i)
        elif abs(value - median) > abs(values[extrema[-1]] - median):
            extrema[-1] = i
    return extrema


def mean_pairwise_distance(values):
    """Mean absolute difference over all pairs of samples, including self-pairs."""
    n = len(values)
    i = np.arange(1, n, dtype=float)
    return float(2 * (i * (n - i)) @ np.diff(np.sort(values)) / n**2)


def confirmed_valleys(values, min_change):
    """Yield the incoming peak, trough and first recovery after two sufficient changes."""
    rising = True
    extreme = 0
    for t, value in enumerate(values):
        if rising:
            if value > values[extreme]:
                extreme = t
            elif values[extreme] - value > min_change:
                left, extreme, rising = extreme, t, False
        elif value < values[extreme]:
            extreme = t
        elif value - values[extreme] > min_change:
            yield left, extreme, t
            extreme, rising = t, True
