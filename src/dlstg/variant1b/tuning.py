from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from dlstg.baselines import load_config
from dlstg.evaluation.data import EvalItem, load_split
from dlstg.evaluation.metrics import Scorer, load_rttm, load_uem
from dlstg.evaluation.runner import assert_complete, evaluate, output_dir
from dlstg.experiment import Experiment, load_experiment
from dlstg.replay import GROUP, diart_options, frontend_cache
from dlstg.replay.system import ReplaySystem
from dlstg.settings import configure_environment, seed_everything
from dlstg.turntaking.model import load_prior
from dlstg.variant1b import load_settings, prior_path
from dlstg.variant1b.systems import HistorySpec, HistorySystem, OracleNewSpec, OracleNewSystem, OracleSystem


@dataclass(frozen=True)
class Paths:
    experiment: Path
    config: Path
    settings: Path


@dataclass(frozen=True)
class Task:
    spec: HistorySpec | OracleNewSpec | None
    role: str
    datasets: tuple[str, ...]
    limit: int | None
    paths: Paths


def build_system(spec: HistorySpec | OracleNewSpec | None, experiment: Experiment, paths: Paths) -> ReplaySystem:
    options = diart_options(load_config(paths.config), experiment)
    cache = frontend_cache(experiment, options)
    if spec is None:
        return OracleSystem(options, cache)
    if isinstance(spec, OracleNewSpec):
        return OracleNewSystem(spec, spec.apply_delta(options), cache)
    options = spec.apply_delta(options)
    if spec.graph == 0:
        return HistorySystem(spec, options, cache)
    settings = load_settings(paths.settings)
    prior = load_prior(prior_path(settings, spec.model), spec.model, settings["prior"]["hidden"])
    return HistorySystem(spec, options, cache, prior)


def role_items(experiment: Experiment, role: str, dataset: str, limit: int | None) -> list[EvalItem]:
    return load_split(experiment, role, dataset, limit)


def run_task(task: Task) -> str:
    import torch

    configure_environment()
    seed_everything()
    torch.set_num_threads(1)
    experiment = load_experiment(task.paths.experiment)
    system = build_system(task.spec, experiment, task.paths)
    for dataset in task.datasets:
        items = role_items(experiment, task.role, dataset, task.limit)
        missing = system.cache.missing(items)
        if missing:
            raise RuntimeError(f"{dataset}: {len(missing)} recordings are not cached; run scripts/cache_frontend.py")
        evaluate(system, items, experiment, task.role, dataset, GROUP)
    return system.name


def run_tasks(tasks: list[Task], workers: int) -> None:
    if workers == 1:
        for task in tqdm(tasks, desc="systems", unit="system"):
            run_task(task)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        progress = tqdm(as_completed(futures), total=len(futures), desc="systems", unit="system")
        for future in progress:
            progress.set_postfix(done=future.result())


def system_dir(experiment: Experiment, name: str, role: str, dataset: str) -> Path:
    return output_dir(experiment.results_root, GROUP, name, role, dataset)


def pooled_scores(experiment: Experiment, name: str, role: str, datasets: list[str], limit: int | None) -> dict:
    scoring = experiment.scoring
    scorer = Scorer(scoring["collar"], scoring["skip_overlap"], scoring["use_uem"])
    for dataset in datasets:
        items = role_items(experiment, role, dataset, limit)
        out_dir = system_dir(experiment, name, role, dataset)
        assert_complete(items, out_dir)
        for item in items:
            hypothesis = load_rttm(out_dir / "rttm" / f"{item.uri}.rttm", item.uri)
            scorer.add(load_rttm(item.rttm, item.uri), hypothesis, load_uem(item.uem, item.uri))
    return scorer.summary()
