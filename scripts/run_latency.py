import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import pandas as pd

from dlstg.baselines import DEFAULT_CONFIG
from dlstg.experiment import DEFAULT_EXPERIMENT, assert_disjoint, load_experiment
from dlstg.latency.workflow import run_latency
from dlstg.variant2.workflow import METRICS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the selected systems on the test role at a lower latency.")
    parser.add_argument("latency", type=float, help="latency in seconds, between the step and the cached latency")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (CPU only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="first N recordings per dataset, only with a separate --experiment for a quick check")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.limit is not None and args.experiment.resolve() == DEFAULT_EXPERIMENT.resolve():
        raise SystemExit("--limit writes partial results; use it only with a separate --experiment")
    assert_disjoint(load_experiment(args.experiment))
    table = run_latency(args.experiment, args.config, args.latency, args.workers, args.limit)
    if not table.empty:
        pd.set_option("display.width", 250)
        print(table[["latency", "system", "dataset", *[m for m in METRICS if m in table.columns]]].round(3)
              .to_string(index=False))


if __name__ == "__main__":
    main()
