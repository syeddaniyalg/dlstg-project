import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

from dlstg.baselines import DEFAULT_CONFIG, load_config
from dlstg.baselines.evaluate import run_baselines
from dlstg.experiment import DEFAULT_EXPERIMENT, ROLES, load_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline systems on an evaluation role and score them.")
    parser.add_argument("systems", nargs="+", help="names from the systems section of the baseline config")
    parser.add_argument("--role", choices=ROLES, default="test")
    parser.add_argument("--datasets", nargs="*", default=None, help="default: every dataset of the role")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N recordings per dataset")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def describe(summary: dict) -> str:
    return (f"{summary['system']:14s} {summary['role']:5s} {summary['dataset']:12s} files {summary['files']:4d}  "
            f"DER {summary['der']:6.2f}  overlap DER {summary['overlap_der']:6.2f}  RTF {summary['rtf']:.3f}")


def main() -> None:
    args = parse_args()
    seed_everything()
    config = load_config(args.config)
    experiment = load_experiment(args.experiment)
    unknown = sorted(set(args.systems) - set(config["systems"]))
    if unknown:
        raise SystemExit(f"unknown systems: {', '.join(unknown)}")
    summaries = run_baselines(config, experiment, args.systems, args.role, args.datasets, args.limit)
    print("\n".join(describe(s) for s in summaries))


if __name__ == "__main__":
    main()
