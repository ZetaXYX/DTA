"""Segment F1 with dataset-specific tIoU thresholds and RoboAtom's temporal matcher."""

import json
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from roboatom.evaluation.segments import match_temporal_segments

TIOU = {"roboatom": 0.70, "wgo": 0.75}


def counts(predicted, gold, *, dataset):
    """Return matches and the sum of predicted and annotated segment counts."""
    pred = [{"start": a, "end": b} for a, b in predicted]
    ref = [{"start": a, "end": b} for a, b in gold]
    matches = match_temporal_segments(pred, ref, tiou_threshold=TIOU[dataset])
    return len(matches), len(pred) + len(ref)


def micro_f1(rows):
    hits, total = zip(*rows)
    return Decimal(200 * sum(hits)) / sum(total)


def _manifest(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    index = {row["benchmark_id"]: row for row in rows}
    if len(index) != len(rows) or len(index) != 500:
        raise ValueError(f"Expected 500 distinct trajectories in {path}")
    return index


def evaluate_roboatom(data, extract):
    """Score the designated primary view in source-frame coordinates."""
    root = Path(data) / "RoboAtom-Bench"
    videos = _manifest(root / "benchmark.jsonl")
    labels = _manifest(root / "gt.jsonl")
    if videos.keys() != labels.keys():
        raise ValueError("Mismatched RoboAtom input and annotation IDs")

    rows = []
    for uid, video in videos.items():
        result = extract(root / video["views"][video["model_view_key"]])
        if result["length"] != video["length"]:
            raise ValueError(f"Unexpected frame count for {uid}")
        # RoboAtom includes the end frame. DTA uses half-open intervals.
        gold = [(s["start_frame"], s["end_frame"] + 1) for s in labels[uid]["action_config"]]
        rows.append(counts(result["segments"], gold, dataset="roboatom"))
    return micro_f1(rows)


def wgo_counts(boundary_pts, annotations):
    """Snap only the outer endpoints. Collapsed predictions still count."""
    gold = [(s["start_sec"], s["end_sec"]) for s in annotations]
    edges = [gold[0][0], *boundary_pts[1:-1], gold[-1][1]]
    return counts(pairwise(edges), gold, dataset="wgo")


def wgo_f1(sources):
    """Round each source percentage before averaging with equal weights."""

    def rounded(value):
        return value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)

    return rounded(sum(rounded(micro_f1(rows)) for rows in sources.values()) / 3)


def evaluate_wgo(data, extract):
    """Read each embedded video separately and score in seconds."""
    import pyarrow.parquet as pq

    path = Path(data) / "WGO-Bench/data/annotations.parquet"
    columns = ["id", "video", "metadata", "segments"]
    sources = defaultdict(list)
    seen = set()
    with TemporaryDirectory() as tmp, pq.ParquetFile(path) as table:
        for batch in table.iter_batches(batch_size=1, columns=columns):
            row = batch.to_pylist()[0]
            uid = row["id"]
            if uid in seen or not uid.replace("_", "").isalnum():
                raise ValueError(f"Invalid or duplicate WGO ID: {uid}")
            seen.add(uid)
            video = Path(tmp) / f"{uid}.mp4"
            video.write_bytes(row["video"])
            result = extract(video)
            video.unlink()
            source = json.loads(row["metadata"])["source_family"]
            sources[source].append(wgo_counts(result["boundary_pts"], row["segments"]))
    if {s: len(rows) for s, rows in sources.items()} != {"homer": 25, "droid": 50, "galaxea": 25}:
        raise ValueError("Expected 25 HomER, 50 DROID and 25 Galaxea videos")
    return wgo_f1(sources)
