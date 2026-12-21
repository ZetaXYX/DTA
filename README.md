# **GTA**: **D**ynamics-Guided **T**emporal **A**bstraction for Atomic Action Segmentation in Manipulation Videos

DTA estimates the number of atomic actions and their boundaries from a single video without training.

| Version | How it finds boundaries |
| --- | --- |
| [v1](scripts/run_dta_v1.py) | Smooth camera-compensated frame differences over 20 frames and locate the rise between adjacent slowdowns. |
| [v2](scripts/run_dta_v2.py) | Adapt the window to the video and check each rise against corner motion and sustained displacement. |

### Documentation in Chinese

- [Experiment report](docs/DTA_experience.pdf) compares DTA_v1 and DTA_v2 on RoboAtom-Bench and WGO-Bench on page 1. Pages 2–4 show the original human demonstration.
- [Downstream experiment design](docs/DESIGN.md) outlines proposed tests for video compression, action descriptions, planning, failure localization and skill learning.

## Run on a video

Use Python 3.10+ with FFmpeg and ffprobe on your PATH. From the repository root, run either version.

```bash
python -m pip install -e .
python scripts/run_dta_v1.py video.mp4
python scripts/run_dta_v2.py video.mp4
```

The JSON output contains zero-based frame intervals `[start, end)`, cut frames, boundary times in seconds and keyframe groups. Adjacent v1 groups share their boundary frame. Each v2 group stays within its segment.

## Download and evaluate

Evaluation requires Git. Install the dependencies and run the download command for your benchmark.

```bash
python -m pip install -e ".[eval]"
hf download InternRobotics/RoboAtom --repo-type dataset --include 'RoboAtom-Bench/**' --local-dir data
hf download macrodata/WGO-Bench data/annotations.parquet --repo-type dataset --local-dir data/WGO-Bench
```

Choose either version for either dataset. Use `--data PATH` to point to the directory containing `RoboAtom-Bench/` or `WGO-Bench/`.

```bash
python scripts/evaluate.py --version v1 --dataset roboatom
python scripts/evaluate.py --version v2 --dataset wgo
```

The [evaluation script](scripts/evaluate.py) prints segment F1 using [RoboAtom’s temporal matcher](https://github.com/Sage-PhysicalAI/RoboAtom/tree/main/src/roboatom/evaluation) for one-to-one matching.

- [RoboAtom-Bench](https://huggingface.co/datasets/InternRobotics/RoboAtom) **F1@0.70** uses the primary view of each of 500 trajectories. We match in source frames and pool counts across videos.
- [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) **F1@0.75** uses 100 videos embedded in Parquet. We align the outer endpoints to the annotations and match in seconds. We round each source's F1 percentage to one decimal, average HomER, DROID and Galaxea equally, then round again to one decimal.

## Development

Each [run script](scripts/) defines its steps and parameters in `extract(video)`. The evaluator calls that same function. Shared video, motion, signal processing, segmentation and evaluation code lives in [src/dta](src/dta/).

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```
