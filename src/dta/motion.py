"""Camera-compensated changes and forward-backward corner tracking."""

from itertools import pairwise

import cv2
import numpy as np

_GRID = 4 * (np.arange(16) - 7.5)
_X, _Y = np.meshgrid(_GRID, _GRID)
_XY = np.column_stack((_X.ravel(), _Y.ravel()))
_LK = {
    "winSize": (15, 15),
    "maxLevel": 2,
    "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.01),
}


def _camera_motion(a, b):
    """Estimate half the camera displacement from opposite 16×16 flow cells."""
    dense = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 9, 3, 5, 1.1, 0)
    f = cv2.resize(dense, (16, 16), interpolation=cv2.INTER_AREA).astype(float)
    dx = (f - f[:, ::-1]) / (2 * _X[..., None])
    dy = (f - f[::-1]) / (2 * _Y[..., None])
    linear = np.column_stack([np.median(d.reshape(-1, 2), axis=0) for d in (dx, dy)])
    corrected = f.reshape(-1, 2) - _XY @ linear.T
    shift = np.median(corrected, axis=0)
    return np.column_stack([linear, shift - linear @ [31.5, 31.5]]) / 2, corrected, shift


def _registered_changes(gray, values):
    """Register adjacent images halfway, then measure squared pixel differences."""
    identity = np.eye(2, 3)
    for i, (a, b) in enumerate(pairwise(gray)):
        half, corrected, shift = _camera_motion(a, b)
        left = cv2.warpAffine(values[i], identity + half, (64, 64), borderMode=cv2.BORDER_REPLICATE)
        right = cv2.warpAffine(
            values[i + 1], identity - half, (64, 64), borderMode=cv2.BORDER_REPLICATE
        )
        yield np.square(left - right), corrected, shift


def track_corner_motion(frames, n):
    """Accumulate the residual motion of up to 256 tracked corners per step."""
    result = np.zeros(n - 1)
    xy = np.empty((0, 2), np.float32)
    previous = None
    count = 0
    for count, current in enumerate(frames, 1):
        if current.shape != (180, 320) or current.dtype != np.uint8 or count > n:
            raise ValueError("Expected matching 320×180 grayscale frames")
        if previous is None:
            previous = current
            continue
        if len(xy) < 256:
            mask = np.full(previous.shape, 255, np.uint8)
            for point in np.rint(xy).astype(int):
                cv2.circle(mask, tuple(point), 7, 0, -1)
            new = cv2.goodFeaturesToTrack(previous, 256 - len(xy), 0.01, 8, mask=mask)
            if new is not None:
                xy = np.vstack((xy, new.reshape(-1, 2)))
        if len(xy):
            q, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, xy, None, **_LK)
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None, **_LK)
            good = (forward[:, 0] & reverse[:, 0]).astype(bool)
            good &= np.linalg.norm(back - xy, axis=1) <= 1
            good &= (q >= 0).all(1) & (q < [320, 180]).all(1)
            step = q[good] - xy[good]
            xy = q[good]
            if len(step):
                residual = (step - np.median(step, axis=0)).astype(float)
                # Accumulate in track order to match the reference's grouped sum.
                result[count - 2] = np.sqrt(np.cumsum((residual * residual).sum(1))[-1])
        previous = current
    if count != n:
        raise ValueError(f"Expected {n} tracking frames, decoded {count}")
    return result


def frame_differences(gray):
    """Measure the L2 change per frame after camera compensation. Repeat the first step."""
    energy = np.zeros(len(gray))
    for i, (power, _, _) in enumerate(_registered_changes(gray, gray.astype(float)), 1):
        energy[i] = power.sum()
    if len(gray) > 1:
        energy[0] = energy[1]
    return np.sqrt(energy)


def motion_fields(gray):
    """Return coarse layouts, signed appearance changes and relative flow on a 16×16 grid."""
    z = gray.astype(float)
    std = z.std((1, 2), keepdims=True)
    z -= z.mean((1, 2), keepdims=True)
    z /= np.where(std == 0, 1, std)
    layout = z.reshape(-1, 16, 4, 16, 4).mean((2, 4)).reshape(-1, 256)
    power = np.empty((len(gray) - 1, 256))
    field = np.empty((*power.shape, 2))
    shift = np.empty((len(power), 2))
    for i, (squared, flow, displacement) in enumerate(_registered_changes(gray, z)):
        field[i], shift[i] = flow, displacement
        power[i] = squared.reshape(16, 4, 16, 4).mean((1, 3)).ravel()
    flow = field.reshape(-1, 16, 16, 2)
    divergence = np.gradient(flow[..., 0], axis=2) + np.gradient(flow[..., 1], axis=1)
    appearance = np.sqrt(power) * np.sign(divergence).reshape(-1, 256)
    return layout, appearance, field - shift[:, None]
