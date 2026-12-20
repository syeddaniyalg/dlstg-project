import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import pandas as pd

from dlstg.baselines import DEFAULT_CONFIG
from dlstg.cleaner import DEFAULT_SETTINGS, load_settings
from dlstg.cleaner.workflow import run_dev, run_test
from dlstg.experiment import DEFAULT_EXPERIMENT, assert_disjoint, load_experiment
from dlstg.variant1b import DEFAULT_SETTINGS as VARIANT1B_SETTINGS
from dlstg.variant1b.tuning import Paths
from dlstg.variant2.workflow import METRICS

STAGES = ("dev", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Online speaker cleaner (probation for new speakers): tune on dev, "
                                                 "then run the selected setting of every system once on test.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (CPU only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="dev stage only: first N recordings per dataset, for a quick trial (nothing is saved)")
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def show(table: pd.DataFrame, columns: list[str]) -> None:
    pd.set_option("display.width", 250)
    print(table[[c for c in columns if c in table.columns]].round(3).to_string(index=False))


def main() -> None:
    args = parse_args()
    seed_everything()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.stage == "test" and args.limit is not None:
        raise SystemExit("--limit is not allowed for the test stage")
    experiment = load_experiment(args.experiment)
    assert_disjoint(experiment)
    settings = load_settings(args.settings)
    paths = Paths(args.experiment, args.config, VARIANT1B_SETTINGS)
    if args.stage == "dev":
        show(run_dev(experiment, paths, settings, args.workers, args.limit),
             ["system", "name", "confirm", "mode", "expire", *METRICS])
    else:
        show(run_test(experiment, paths, settings, args.workers), ["system", "dataset", *METRICS])


if __name__ == "__main__":
    main()
