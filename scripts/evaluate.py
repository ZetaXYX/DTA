"""Evaluate one DTA version on a complete benchmark."""

import argparse
from pathlib import Path

if __package__:
    from . import run_dta_v1, run_dta_v2
else:
    import run_dta_v1
    import run_dta_v2


def main():
    versions = {"v1": run_dta_v1.extract, "v2": run_dta_v2.extract}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=versions, required=True)
    parser.add_argument("--dataset", choices=("roboatom", "wgo"), required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Directory containing RoboAtom-Bench/ or WGO-Bench/ (default: data)",
    )
    args = parser.parse_args()
    try:
        from dta.evaluation import TIOU, evaluate_roboatom, evaluate_wgo

        evaluate = evaluate_roboatom if args.dataset == "roboatom" else evaluate_wgo
        score = evaluate(args.data, versions[args.version])
    except ModuleNotFoundError as exc:
        if exc.name not in {"roboatom", "pyarrow"}:
            raise
        parser.error(f'Missing {exc.name}. Run python -m pip install -e ".[eval]"')
    print(f"DTA {args.version} {args.dataset} F1@{TIOU[args.dataset]:.2f} = {score:.2f}%")


if __name__ == "__main__":
    main()
