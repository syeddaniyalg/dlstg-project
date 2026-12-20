import copy
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dlstg import variant2
from dlstg.baselines import load_config
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate
from dlstg.experiment import Experiment, load_experiment
from dlstg.latency import GROUP
from dlstg.latency.cache import LatencyCache
from dlstg.replay import diart_options, frontend_cache
from dlstg.variant2 import workflow as step2
from dlstg.variant2.clustering import DIART, MODEL, ORACLE
from dlstg.variant2.graph import GROUP as GRAPH_GROUP
from dlstg.variant2.graph.model import load_graph_scorer
from dlstg.variant2.graph.system import GraphSystem
from dlstg.variant2.graph.workflow import comparison, dataset_scores
from dlstg.variant2.model import load_scorer
from dlstg.variant2.runner import prepare_process, run_jobs
from dlstg.variant2.system import LearnedSystem

ROLE = "test"
COMPARISONS = [("graph noturn", "tuned diart"), ("graph noturn", "diart"), ("graph noturn", "step 2 scorer"),
               ("graph turn", "tuned diart"), ("graph turn", "step 2 scorer"), ("graph turn", "graph noturn")]


@dataclass(frozen=True)
class LatencyJob:
    label: str
    name: str
    graph: bool
    policy: str
    scorer: str | None
    delta: float
    offset: float
    latency: float
    experiment: Path
    config: Path
    limit: int | None


def with_latency(experiment: Experiment, latency: float) -> Experiment:
    settings = copy.deepcopy(experiment.settings)
    settings["frontend"]["latency"] = latency
    return Experiment(settings)


def latency_tag(latency: float) -> str:
    return f"l{latency:g}"


def read_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing; the 5 s results are needed first")
    return json.loads(path.read_text())


def base_delta(config: Path) -> float:
    return float(load_config(config)["systems"]["diart"]["delta_new"])


def job_specs(experiment: Experiment, config: Path) -> list[tuple]:
    tuned = step2.tuned_delta(experiment)
    step2_choice = read_json(experiment.results_root / variant2.GROUP / step2.SELECTION_FILE)
    graph_choice = read_json(experiment.results_root / GRAPH_GROUP / step2.SELECTION_FILE)
    specs = [("diart", True, DIART, None, base_delta(config), 0.0),
             ("tuned diart", True, DIART, None, tuned, 0.0),
             ("step 2 scorer", False, MODEL, experiment.results_root / variant2.GROUP / "models" / step2_choice["scorer"],
              tuned, step2_choice["offset"])]
    for version in ("turn", "noturn"):
        chosen = graph_choice[version]
        specs.append((f"graph {version}", True, MODEL, experiment.results_root / GRAPH_GROUP / "models" / chosen["scorer"],
                      tuned, chosen["offset"]))
    specs.append(("expert", True, ORACLE, None, tuned, 0.0))
    return specs


def make_jobs(experiment_path: Path, config: Path, latency: float, limit: int | None) -> list[LatencyJob]:
    experiment = load_experiment(experiment_path)
    jobs = []
    for label, graph, policy, scorer, delta, offset in job_specs(experiment, config):
        if scorer is not None and not Path(scorer).exists():
            raise SystemExit(f"{scorer} is missing")
        name = f"{label.replace(' ', '_')}_{latency_tag(latency)}"
        jobs.append(LatencyJob(label, name, graph, policy, str(scorer) if scorer else None, delta, float(offset),
                               latency, experiment_path, config, limit))
    return jobs


def make_system(job: LatencyJob, experiment: Experiment) -> LearnedSystem:
    config = load_config(job.config)
    cached = diart_options(config, experiment)
    options = {**diart_options(config, with_latency(experiment, job.latency)), "delta_new": job.delta}
    cache = LatencyCache(frontend_cache(experiment, cached, ROLE), cached["latency"], job.latency, cached["step"],
                         cached["duration"])
    if job.graph:
        scorer = load_graph_scorer(job.scorer) if job.scorer else None
        return GraphSystem(job.name, options, cache, job.policy, scorer, None, job.offset)
    return LearnedSystem(job.name, options, cache, job.policy, load_scorer(job.scorer), None, job.offset)


def evaluate_job(job: LatencyJob) -> str:
    prepare_process()
    experiment = load_experiment(job.experiment)
    system = make_system(job, experiment)
    target = with_latency(experiment, job.latency)
    for dataset in experiment.datasets(ROLE):
        items = load_split(experiment, ROLE, dataset, job.limit)
        missing = system.cache.missing(items)
        if missing:
            raise RuntimeError(f"{dataset}: {len(missing)} recordings are not cached; run scripts/cache_frontend.py")
        evaluate(system, items, target, ROLE, dataset, GROUP)
    return job.name


def systems_of(jobs: list[LatencyJob]) -> dict:
    return {job.label: (job.label, GROUP, job.name) for job in jobs}


def score_table(experiment: Experiment, jobs: list[LatencyJob]) -> pd.DataFrame:
    rows = [{"latency": job.latency, **dataset_scores(experiment, (job.label, GROUP, job.name), ROLE, dataset)}
            for job in jobs for dataset in experiment.datasets(ROLE)]
    return pd.DataFrame(rows)


def bootstrap_table(experiment: Experiment, jobs: list[LatencyJob]) -> pd.DataFrame:
    systems = systems_of(jobs)
    rows = [row for candidate, reference in COMPARISONS
            for row in comparison(experiment, ROLE, systems[candidate], systems[reference], None)]
    return pd.DataFrame(rows).assign(latency=jobs[0].latency)


def run_latency(experiment_path: Path, config: Path, latency: float, workers: int,
                limit: int | None) -> pd.DataFrame:
    jobs = make_jobs(experiment_path, config, latency, limit)
    run_jobs(evaluate_job, jobs, workers, f"evaluate at latency {latency:g} s")
    if limit is not None:
        return pd.DataFrame()
    experiment = with_latency(load_experiment(experiment_path), latency)
    root = experiment.results_root / GROUP
    tag = latency_tag(latency)
    table = score_table(experiment, jobs)
    table.to_csv(root / f"test_results_{tag}.csv", index=False)
    bootstrap_table(experiment, jobs).to_csv(root / f"bootstrap_test_{tag}.csv", index=False)
    return table
