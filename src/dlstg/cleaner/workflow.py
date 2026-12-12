import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dlstg import replay, variant2
from dlstg.baselines import load_config
from dlstg.cleaner import GROUP
from dlstg.cleaner.probation import DROP
from dlstg.cleaner.runner import DIART_KIND, GRAPH_KIND, STEP2_KIND, CleanJob, evaluate_job
from dlstg.experiment import Experiment
from dlstg.replay import diart_options
from dlstg.variant1b.tuning import Paths
from dlstg.variant2 import workflow as step2
from dlstg.variant2.graph import GROUP as GRAPH_GROUP
from dlstg.variant2.graph.workflow import assert_same_outputs, comparison, dataset_scores
from dlstg.variant2.runner import run_jobs

SELECTION_FILE = "selection.json"
TARGETS = ("diart", "tuned_diart", "step2", "graph_turn", "graph_noturn")


@dataclass(frozen=True)
class Target:
    """A system to clean: how to rebuild it, and where its uncleaned outputs are."""
    key: str
    label: str
    kind: str
    group: str
    name: str
    delta: float
    scorer: str | None = None
    offset: float = 0.0

    def reference(self) -> tuple[str, str, str]:
        return self.label, self.group, self.name


def group_root(experiment: Experiment) -> Path:
    return experiment.results_root / GROUP


def read_json(path: Path, stage: str) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing; run {stage} first")
    return json.loads(path.read_text())


def make_target(experiment: Experiment, paths: Paths, key: str) -> Target:
    if key == "diart":
        delta = float(diart_options(load_config(paths.config), experiment)["delta_new"])
        return Target(key, "diart", DIART_KIND, replay.GROUP, replay.REPLAY_NAME, delta)
    if key == "tuned_diart":
        return Target(key, "tuned diart", DIART_KIND, replay.GROUP, step2.tuned_diart_name(experiment),
                      step2.tuned_delta(experiment))
    if key == "step2":
        root = experiment.results_root / variant2.GROUP
        chosen = read_json(root / step2.SELECTION_FILE, "the variant 2 dev stage")
        return Target(key, "step 2 scorer", STEP2_KIND, variant2.GROUP, chosen["model"], step2.tuned_delta(experiment),
                      str(root / "models" / chosen["scorer"]), float(chosen["offset"]))
    if key.startswith("graph_"):
        version = key.removeprefix("graph_")
        root = experiment.results_root / GRAPH_GROUP
        selection = read_json(root / SELECTION_FILE, "the variant 2 graph dev stage")
        if version not in selection:
            raise SystemExit(f"no graph model '{version}' was selected on dev")
        chosen = selection[version]
        return Target(key, f"graph {version}", GRAPH_KIND, GRAPH_GROUP, chosen["model"], step2.tuned_delta(experiment),
                      str(root / "models" / chosen["scorer"]), float(chosen["offset"]))
    raise SystemExit(f"unknown system '{key}'; choose from {TARGETS}")


def targets_of(experiment: Experiment, paths: Paths, settings: dict) -> list[Target]:
    return [make_target(experiment, paths, key) for key in settings["systems"]]


def identity_name(target: Target) -> str:
    return f"{target.key}_identity"


def clean_name(target: Target, confirm: float, mode: str, expire: float) -> str:
    return f"{target.key}_c{confirm}_{mode}_e{expire}"


def job_for(target: Target, name: str, role: str, paths: Paths, confirm: float, mode: str, expire: float,
            limit: int | None) -> CleanJob:
    return CleanJob(name, target.kind, role, target.delta, paths, confirm, mode, expire, target.scorer, target.offset,
                    limit)


def dev_jobs(targets: list[Target], settings: dict, paths: Paths, limit: int | None) -> list[CleanJob]:
    jobs = []
    for target in targets:
        jobs.append(job_for(target, identity_name(target), "dev", paths, 0.0, DROP, settings["expire_grid"][0], limit))
        for confirm, mode, expire in itertools.product(settings["confirm_grid"], settings["modes"],
                                                       settings["expire_grid"]):
            jobs.append(job_for(target, clean_name(target, confirm, mode, expire), "dev", paths, confirm, mode, expire,
                                limit))
    return jobs


def job_row(experiment: Experiment, target: Target, job: CleanJob, role: str, limit: int | None) -> dict:
    confirm = job.confirm if job.confirm > 0 else 0.0
    return {"system": target.label, "target": target.key, "name": job.name, "confirm": confirm,
            "mode": job.mode if job.confirm > 0 else "-", "expire": job.expire,
            **step2.pooled(experiment, GROUP, job.name, role, limit)}


def select(table: pd.DataFrame, max_der_increase: float) -> dict:
    """Per system: the lowest speaker-count error among settings that cost at most `max_der_increase` DER points,
    ties broken by DER. The identity setting is a candidate, so "no cleaning" wins when nothing helps."""
    selection = {}
    for key, rows in table.groupby("target", sort=False):
        uncleaned = rows[rows["name"] == "uncleaned"].iloc[0]
        candidates = rows[(rows["name"] != "uncleaned") & (rows["der"] <= uncleaned["der"] + max_der_increase + 1e-9)]
        if not len(candidates):
            continue
        best = candidates.sort_values(["speaker_count_error", "der", "name"], kind="stable").iloc[0]
        selection[key] = {"name": best["name"], "confirm": float(best["confirm"]),
                          "mode": DROP if best["mode"] == "-" else best["mode"], "expire": float(best["expire"])}
    return selection


def save(experiment: Experiment, table: pd.DataFrame, name: str) -> None:
    group_root(experiment).mkdir(parents=True, exist_ok=True)
    table.to_csv(group_root(experiment) / name, index=False)


def cleaned(target: Target, chosen: dict) -> tuple[str, str, str]:
    return f"{target.label} cleaned", GROUP, chosen["name"]


def run_dev(experiment: Experiment, paths: Paths, settings: dict, workers: int, limit: int | None) -> pd.DataFrame:
    step2.require_cache(experiment, paths, "dev", limit)
    targets = targets_of(experiment, paths, settings)
    jobs = dev_jobs(targets, settings, paths, limit)
    run_jobs(evaluate_job, jobs, workers, "cleaner on dev")
    for target in targets:
        assert_same_outputs(experiment, "dev", limit, (GROUP, identity_name(target)), target.reference()[1:],
                            f"the cleaner with confirm = 0 does not reproduce {target.label}")
    rows = []
    for target in targets:
        rows.append({"system": target.label, "target": target.key, "name": "uncleaned", "confirm": None, "mode": "-",
                     "expire": None, **step2.pooled(experiment, target.group, target.name, "dev", limit)})
        rows += [job_row(experiment, target, job, "dev", limit) for job in jobs if job.name.startswith(f"{target.key}_")]
    table = pd.DataFrame(rows)
    if limit is not None:
        return table
    save(experiment, table, "dev.csv")
    selection = select(table, settings["max_der_increase"])
    (group_root(experiment) / SELECTION_FILE).write_text(json.dumps(selection, indent=1))
    chosen = [t for t in targets if t.key in selection]
    save(experiment, pd.DataFrame([row for t in chosen for row in comparison(
        experiment, "dev", cleaned(t, selection[t.key]), t.reference(), None)]), "bootstrap_dev.csv")
    return table


def run_test(experiment: Experiment, paths: Paths, settings: dict, workers: int) -> pd.DataFrame:
    selection = read_json(group_root(experiment) / SELECTION_FILE, "the cleaner dev stage")
    targets = [t for t in targets_of(experiment, paths, settings) if t.key in selection]
    step2.require_cache(experiment, paths, "test", None)
    jobs = [job_for(t, selection[t.key]["name"], "test", paths, selection[t.key]["confirm"], selection[t.key]["mode"],
                    selection[t.key]["expire"], None) for t in targets]
    run_jobs(evaluate_job, jobs, workers, "cleaner on test")
    systems = [system for t in targets for system in (t.reference(), cleaned(t, selection[t.key]))]
    table = pd.DataFrame([dataset_scores(experiment, system, "test", dataset)
                          for system in systems for dataset in experiment.datasets("test")])
    save(experiment, table, "test_results.csv")
    rows = [row for t in targets for row in comparison(experiment, "test", cleaned(t, selection[t.key]),
                                                       t.reference(), None)]
    by_key = {t.key: t for t in targets}
    if "tuned_diart" in by_key:
        base = cleaned(by_key["tuned_diart"], selection["tuned_diart"])
        for key in ("graph_turn", "graph_noturn"):
            if key in by_key:
                rows += comparison(experiment, "test", cleaned(by_key[key], selection[key]), base, None)
    save(experiment, pd.DataFrame(rows), "bootstrap_test.csv")
    return table
