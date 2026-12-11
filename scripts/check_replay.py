import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

from dlstg.baselines import DEFAULT_CONFIG, load_config
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate, output_dir
from dlstg.experiment import DEFAULT_EXPERIMENT, ROLES, assert_disjoint, load_experiment
from dlstg.replay import GROUP, REPLAY_NAME, diart_options, frontend_cache
from dlstg.replay.check import differing_outputs, reference_scores
from dlstg.replay.system import ReplaySystem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay diart from the front-end cache and check that it "
                                                 "reproduces the live diart output exactly.")
    parser.add_argument("--role", choices=ROLES, default="dev")
    parser.add_argument("--datasets", nargs="*", default=None, help="default: every dataset of the role")
    parser.add_argument("--limit", type=int, default=None, help="check only the first N recordings per dataset")
    parser.add_argument("--reference", type=Path, default=None,
                        help="optional result folder of an earlier diart run, e.g. results/variant1/v1_none_beta0.0")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def clear_outputs(out_dir: Path) -> None:
    for path in [out_dir / "timings.jsonl", out_dir / "scores.json", *out_dir.glob("rttm/*.rttm")]:
        path.unlink(missing_ok=True)


def describe(summary: dict, differing: list[str], reference: dict | None) -> str:
    line = (f"{summary['dataset']:12s} files {summary['files']:4d}  DER {summary['der']:6.2f}  "
            f"confusion {summary['confusion']:6.2f}  differing outputs {len(differing)}")
    if reference is not None:
        line += f"  reference DER {reference['der']:6.2f}"
    return line


def main() -> None:
    args = parse_args()
    seed_everything()
    config = load_config(args.config)
    experiment = load_experiment(args.experiment)
    assert_disjoint(experiment)
    options = diart_options(config, experiment)
    cache = frontend_cache(experiment, options)
    system = ReplaySystem(REPLAY_NAME, options, cache)
    failures = []
    for dataset in args.datasets or experiment.datasets(args.role):
        items = load_split(experiment, args.role, dataset, args.limit)
        missing = cache.missing(items)
        if missing:
            raise SystemExit(f"{dataset}: {len(missing)} recordings are not cached; run scripts/cache_frontend.py")
        out_dir = output_dir(experiment.results_root, GROUP, REPLAY_NAME, args.role, dataset)
        clear_outputs(out_dir)
        summary = evaluate(system, items, experiment, args.role, dataset, GROUP)
        differing = differing_outputs(items, cache, out_dir)
        reference = reference_scores(args.reference, args.role, dataset, summary) if args.reference else None
        print(describe(summary, differing, reference))
        failures += differing
        if reference is not None and abs(reference["der"] - summary["der"]) > 1e-9:
            failures.append(f"{dataset} DER")
    if failures:
        raise SystemExit(f"replay does not reproduce diart: {', '.join(failures)}")
    print("replay reproduces the live diart output exactly")


if __name__ == "__main__":
    main()
