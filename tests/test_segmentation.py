import numpy as np
import pytest
import run_dta_v1
import run_dta_v2
from dta.segmentation import segment_keyframes, shared_keyframes
from dta.signals import centered_average, local_extrema, moving_average


@pytest.mark.parametrize("method", [run_dta_v1, run_dta_v2])
@pytest.mark.parametrize("n", [1, 25])
def test_static_video_covers_all_frames(monkeypatch, method, n):
    gray = np.zeros((n, 64, 64), dtype=np.uint8)
    clock = np.arange(n + 1) / 30
    monkeypatch.setattr(method, "read_video", lambda path: (30, clock, gray))
    if method is run_dta_v2:
        tracking = np.zeros((180, 320), dtype=np.uint8)
        monkeypatch.setattr(method, "frames", lambda *a, **kw: (tracking for _ in range(n)))
    output = method.extract("static.mp4")
    assert output["segments"] == [(0, n)]
    assert output["boundary_pts"] == [0, n / 30]
    assert output["cuts"] == []
    assert output["groups"][0][0] == 0
    assert output["groups"][0][-1] == n - 1


def test_even_window_alignment():
    impulse = np.array([0.0, 4.0, 0.0])
    np.testing.assert_array_equal(moving_average(impulse, 2), [0, 2, 2])
    np.testing.assert_array_equal(centered_average(impulse, 2), [1, 2, 1])


def test_shared_keyframes_use_the_rising_boundary():
    curve = np.array([0, 10, 0, 4, 8, 10, 0, 10, 0])
    extrema = local_extrema(curve, radius=1, min_change=2)
    assert shared_keyframes(curve, extrema, beta=0.2) == [[0, 2, 4], [4, 6, 8]]


def test_segment_keyframes_map_back_to_source_frames():
    source = np.array([0, 1, 2, 4, 5, 6, 7, 7, 8])
    cuts, groups = segment_keyframes(np.arange(10), source, [(2, 4, 3)], last_valley=5)
    assert cuts == [4]
    assert groups == [[0, 2, 3], [5, 6, 8]]
