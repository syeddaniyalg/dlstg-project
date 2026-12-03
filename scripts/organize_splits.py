import argparse
from pathlib import Path

from dlstg.data.organize import organize_all
from dlstg.data.prepare import prepare_dataset
from dlstg.experiment import DEFAULT_EXPERIMENT, assert_disjoint, load_experiment

DEFAULT_DATA_ROOT = Path("data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Move audio and labels into one folder per role and dataset.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def refresh_prepared(data_root: Path, datasets: set[str]) -> None:
    for name in sorted(datasets):
        prepare_dataset(name, data_root / "raw", data_root / "prepared", data_root)


def describe(role: str, dataset: str, recordings: list) -> str:
    hours = sum(r.duration for r in recordings) / 3600
    return f"{role:6s} {dataset:12s} {len(recordings):5d} recordings {hours:7.1f} h"


def main() -> None:
    args = parse_args()
    experiment = load_experiment(args.experiment)
    summary = organize_all(args.data_root, experiment)
    assert_disjoint(experiment)
    refresh_prepared(args.data_root, {dataset for _, dataset in summary})
    print("\n".join(describe(role, dataset, recs) for (role, dataset), recs in summary.items()))


if __name__ == "__main__":
    main()
