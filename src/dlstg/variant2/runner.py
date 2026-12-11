from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from dlstg.baselines import load_config
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate
from dlstg.experiment import load_experiment
from dlstg.replay import diart_options, frontend_cache
from dlstg.settings import configure_environment, seed_everything
from dlstg.variant1b.tuning import Paths
from dlstg.variant2 import GROUP
from dlstg.variant2.model import load_scorer
from dlstg.variant2.system import LearnedSystem


@dataclass(frozen=True)
class Job:
    name: str
    policy: str
    scorer: str | None
    role: str
    delta: float
    paths: Paths
    settings: Path
    limit: int | None = None
    record_every: int | None = None
    samples: str | None = None
    dataset: str | None = None
    uri: str | None = None
    new_offset: float = 0.0


def prepare_process() -> None:
    import torch

    configure_environment()
    seed_everything()
    torch.set_num_threads(1)


def make_system(job: Job, experiment) -> LearnedSystem:
    frontend = diart_options(load_config(job.paths.config), experiment)
    cache = frontend_cache(experiment, frontend, job.role)
    scorer = load_scorer(job.scorer) if job.scorer else None
    options = {**frontend, "delta_new": job.delta}
    return LearnedSystem(job.name, options, cache, job.policy, scorer, job.record_every, job.new_offset)


def collect_job(job: Job) -> str:
    prepare_process()
    path = Path(job.samples) / f"{job.dataset}__{job.uri}.npz"
    if path.exists():
        return job.uri
    experiment = load_experiment(job.paths.experiment)
    item = next(i for i in load_split(experiment, job.role, job.dataset) if i.uri == job.uri)
    make_system(job, experiment).collect(item, path)
    return job.uri


def evaluate_job(job: Job) -> str:
    prepare_process()
    experiment = load_experiment(job.paths.experiment)
    system = make_system(job, experiment)
    for dataset in experiment.datasets(job.role):
        items = load_split(experiment, job.role, dataset, job.limit)
        missing = system.cache.missing(items)
        if missing:
            raise RuntimeError(f"{dataset}: {len(missing)} recordings are not cached; run scripts/cache_frontend.py")
        evaluate(system, items, experiment, job.role, dataset, GROUP)
    return job.name


def run_jobs(function, jobs: list[Job], workers: int, label: str) -> None:
    if workers == 1:
        for job in tqdm(jobs, desc=label, unit="job"):
            function(job)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        progress = tqdm(as_completed(futures), total=len(futures), desc=label, unit="job")
        for future in progress:
            progress.set_postfix(done=future.result())
