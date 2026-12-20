from dataclasses import dataclass

from dlstg.baselines import load_config
from dlstg.cleaner import GROUP
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate
from dlstg.experiment import load_experiment
from dlstg.replay import diart_options, frontend_cache
from dlstg.replay.system import ReplaySystem
from dlstg.variant1b.tuning import Paths
from dlstg.variant2.clustering import MODEL
from dlstg.variant2.runner import prepare_process

DIART_KIND, STEP2_KIND, GRAPH_KIND = "diart", "step2", "graph"
KINDS = (DIART_KIND, STEP2_KIND, GRAPH_KIND)


@dataclass(frozen=True)
class CleanJob:
    name: str
    kind: str
    role: str
    delta: float
    paths: Paths
    confirm: float
    mode: str
    expire: float
    scorer: str | None = None
    new_offset: float = 0.0
    limit: int | None = None

    def cleaner(self) -> dict:
        return {"confirm": self.confirm, "mode": self.mode, "expire": self.expire}


def make_system(job: CleanJob, experiment) -> ReplaySystem:
    frontend = diart_options(load_config(job.paths.config), experiment)
    cache = frontend_cache(experiment, frontend, job.role)
    options = {**frontend, "delta_new": job.delta}
    if job.kind == DIART_KIND:
        return ReplaySystem(job.name, options, cache, job.cleaner())
    if job.kind == STEP2_KIND:
        from dlstg.variant2.model import load_scorer
        from dlstg.variant2.system import LearnedSystem

        return LearnedSystem(job.name, options, cache, MODEL, load_scorer(job.scorer), None, job.new_offset,
                             job.cleaner())
    if job.kind == GRAPH_KIND:
        from dlstg.variant2.graph.model import load_graph_scorer
        from dlstg.variant2.graph.system import GraphSystem

        return GraphSystem(job.name, options, cache, MODEL, load_graph_scorer(job.scorer), None, job.new_offset,
                           job.cleaner())
    raise ValueError(f"kind must be one of {KINDS}")


def evaluate_job(job: CleanJob) -> str:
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
