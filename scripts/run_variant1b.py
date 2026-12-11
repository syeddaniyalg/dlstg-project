import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import pandas as pd

from dlstg.baselines import DEFAULT_CONFIG
from dlstg.experiment import DEFAULT_EXPERIMENT, assert_disjoint, load_experiment
from dlstg.variant1b import DEFAULT_SETTINGS, load_settings
from dlstg.variant1b.tuning import Paths
from dlstg.variant1b.workflow import (METRICS, run_bootstrap, run_continuity, run_fairness, run_graph, run_oracle,
                                      run_error_types, run_memory, run_test, run_true_history)

STAGES = ("oracle", "continuity", "graph", "fairness", "test", "bootstrap", "truehistory", "errors", "memory")
NO_LIMIT = ("test", "bootstrap")
BOOTSTRAP_COLUMNS = ["comparison", "dataset", "files", "der_reference", "der_candidate", "der_difference",
                     "der_ci_low", "der_ci_high", "confusion_difference", "confusion_ci_low", "confusion_ci_high",
                     "share_candidate_better", "few_files"]
ERROR_COLUMNS = ["system", "der", "confusion_rate", "merge_rate", "split_rate", "swap_rate", "unexplained_rate",
                 "missing_people", "extra_labels", "speaker_count_error"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one stage of variant 1B on the cached front end.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--workers", type=int, default=1, help="systems replayed in parallel (CPU only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="dev stages only: first N recordings per dataset, for a quick trial; nothing is selected")
    parser.add_argument("--role", choices=("dev", "test"), default="test", help="bootstrap stage only")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def show(table: pd.DataFrame, columns: list[str]) -> None:
    pd.set_option("display.width", 250)
    print(table[columns].round(3).to_string(index=False))


def run_stage(args: argparse.Namespace, experiment, settings: dict, paths: Paths) -> None:
    if args.stage == "oracle":
        show(run_oracle(experiment, paths, "dev", args.limit), ["system", *METRICS])
    elif args.stage == "continuity":
        show(run_continuity(experiment, paths, settings, "dev", args.workers, args.limit),
             ["system", "continuity", "margin", *METRICS, "eligible"])
    elif args.stage == "graph":
        show(run_graph(experiment, paths, settings, "dev", args.workers, args.limit),
             ["system", "model", "graph", *METRICS, "eligible"])
    elif args.stage == "fairness":
        delta_table, table = run_fairness(experiment, paths, settings, "dev", args.workers, args.limit)
        show(delta_table, ["system", "delta", *METRICS])
        show(table, ["system", "continuity", "margin", "delta", *METRICS, "eligible"])
    elif args.stage == "test":
        show(run_test(experiment, paths, args.workers), ["system", "dataset", *METRICS])
    elif args.stage == "memory":
        comparison, grid = run_memory(experiment, paths, settings, "dev", args.workers, args.limit)
        show(comparison, list(comparison.columns))
        show(grid, ["system", "memory", "continuity", "margin", *METRICS, "eligible"])
    elif args.stage == "errors":
        show(run_error_types(experiment, paths, "dev", args.workers, args.limit), ERROR_COLUMNS)
    elif args.stage == "truehistory":
        show(run_true_history(experiment, paths, settings, "dev", args.workers, args.limit),
             ["system", "history", "continuity", "graph", "delta", *METRICS])
    else:
        show(run_bootstrap(experiment, args.role), BOOTSTRAP_COLUMNS)


def main() -> None:
    args = parse_args()
    seed_everything()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.stage in NO_LIMIT and args.limit is not None:
        raise SystemExit(f"--limit is not allowed for the {args.stage} stage")
    experiment = load_experiment(args.experiment)
    assert_disjoint(experiment)
    run_stage(args, experiment, load_settings(args.settings), Paths(args.experiment, args.config, args.settings))


if __name__ == "__main__":
    main()
