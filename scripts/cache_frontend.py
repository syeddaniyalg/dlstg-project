import argparse
import subprocess
import sys
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

from dlstg.baselines import DEFAULT_CONFIG, load_config
from dlstg.baselines.assets import ensure_hf_models, hf_token
from dlstg.evaluation.data import EvalItem, load_split
from dlstg.experiment import DEFAULT_EXPERIMENT, ROLES, assert_disjoint, load_experiment
from dlstg.replay import FRONTEND_SYSTEM, diart_options, frontend_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run diart once per recording and cache its front-end outputs.")
    parser.add_argument("--role", choices=ROLES, default="dev")
    parser.add_argument("--datasets", nargs="*", default=None, help="default: every dataset of the role")
    parser.add_argument("--limit", type=int, default=None, help="cache only the first N recordings per dataset")
    parser.add_argument("--workers", type=int, default=1, help="parallel GPU processes, at most runtime.max_gpu_workers")
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def role_items(experiment, role: str, datasets: list[str], limit: int | None) -> list[EvalItem]:
    return [item for dataset in datasets for item in load_split(experiment, role, dataset, limit)]


def shard_items(items: list[EvalItem], shard: int, workers: int) -> list[EvalItem]:
    longest_first = sorted(items, key=lambda item: item.duration, reverse=True)
    return longest_first[shard::workers]


def worker_command(args: argparse.Namespace, datasets: list[str], shard: int) -> list[str]:
    command = [sys.executable, str(Path(__file__).resolve()), "--role", args.role, "--datasets", *datasets,
               "--workers", str(args.workers), "--shard", str(shard),
               "--config", str(args.config), "--experiment", str(args.experiment)]
    if args.limit is not None:
        command += ["--limit", str(args.limit)]
    return command


def launch_workers(args: argparse.Namespace, datasets: list[str]) -> None:
    processes = [subprocess.Popen(worker_command(args, datasets, shard)) for shard in range(args.workers)]
    failed = [shard for shard, process in enumerate(processes) if process.wait() != 0]
    if failed:
        raise SystemExit(f"cache workers failed: {failed}")


def run_shard(args: argparse.Namespace, experiment, config: dict, datasets: list[str], shard: int) -> None:
    from dlstg.replay.capture import CaptureSystem, cache_items

    options = diart_options(config, experiment)
    items = shard_items(role_items(experiment, args.role, datasets, args.limit), shard, args.workers)
    system = CaptureSystem(FRONTEND_SYSTEM, options)
    system.load(experiment.device, hf_token())
    label = f"cache {args.role} shard {shard + 1}/{args.workers}"
    cache_items(system, frontend_cache(experiment, options, args.role), items, label, position=shard)


def report_missing(args: argparse.Namespace, experiment, config: dict, datasets: list[str]) -> None:
    items = role_items(experiment, args.role, datasets, args.limit)
    missing = frontend_cache(experiment, diart_options(config, experiment), args.role).missing(items)
    if missing:
        raise SystemExit(f"{len(missing)} recordings are not cached: {', '.join(i.uri for i in missing)}")
    print(f"cached front end of {len(items)} recordings ({args.role}: {', '.join(datasets)})")


def main() -> None:
    args = parse_args()
    seed_everything()
    config = load_config(args.config)
    experiment = load_experiment(args.experiment)
    datasets = args.datasets or experiment.datasets(args.role)
    if not 1 <= args.workers <= experiment.max_gpu_workers:
        raise SystemExit(f"--workers must be between 1 and {experiment.max_gpu_workers}")
    if args.shard is not None:
        run_shard(args, experiment, config, datasets, args.shard)
        return
    assert_disjoint(experiment)
    options = diart_options(config, experiment)
    ensure_hf_models([options["segmentation"], options["embedding"]], hf_token())
    if args.workers == 1:
        run_shard(args, experiment, config, datasets, 0)
    else:
        launch_workers(args, datasets)
    report_missing(args, experiment, config, datasets)


if __name__ == "__main__":
    main()
