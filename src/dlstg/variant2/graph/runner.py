from pathlib import Path

from dlstg.baselines import load_config
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate
from dlstg.experiment import load_experiment
from dlstg.replay import diart_options, frontend_cache
from dlstg.variant2.graph import load_settings, results_group, true_turn_taking
from dlstg.variant2.graph.model import load_graph_scorer
from dlstg.variant2.graph.system import GraphSystem
from dlstg.variant2.runner import Job, prepare_process


def make_system(job: Job, experiment) -> GraphSystem:
    frontend = diart_options(load_config(job.paths.config), experiment)
    cache = frontend_cache(experiment, frontend, job.role)
    scorer = load_graph_scorer(job.scorer) if job.scorer else None
    options = {**frontend, "delta_new": job.delta}
    return GraphSystem(job.name, options, cache, job.policy, scorer, job.record_every, job.new_offset,
                       true_turn_taking(load_settings(job.settings)))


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
        evaluate(system, items, experiment, job.role, dataset, results_group(load_settings(job.settings)))
    return job.name
