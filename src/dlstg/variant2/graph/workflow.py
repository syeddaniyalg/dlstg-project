import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dlstg import variant2
from dlstg.evaluation.bootstrap import paired_bootstrap, system_components
from dlstg.evaluation.data import load_split
from dlstg.evaluation.error_types import system_breakdown
from dlstg.evaluation.metrics import Scorer as DerScorer, load_rttm, load_uem
from dlstg.evaluation.runner import assert_complete
from dlstg.experiment import Experiment
from dlstg.variant1b import workflow as variant1b
from dlstg.variant1b.tuning import Paths
from dlstg.variant2 import workflow as step2
from dlstg.variant2.clustering import DIART, MODEL, ORACLE
from dlstg.variant2.graph import load_settings, results_group
from dlstg.variant2.graph.model import save_graph_scorer
from dlstg.variant2.graph.runner import collect_job, evaluate_job
from dlstg.variant2.graph.training import load_graph_samples, train_graph_scorer
from dlstg.variant2.runner import Job, run_jobs

DIART_NAME, ORACLE_NAME = "g_diart", "g_oracle"
SELECTION_FILE = "selection.json"
EXPERT_ROUND = 1
STEP2_LABEL = "step 2 scorer"


def group_root(experiment: Experiment, settings: dict) -> Path:
    return experiment.results_root / results_group(settings)


def expert_root(experiment: Experiment, settings: dict) -> Path:
    key = "expert_samples_root" if "expert_samples_root" in settings else "samples_root"
    return step2.samples_root(experiment, {"samples_root": settings[key]})


def samples_dir(experiment: Experiment, settings: dict, version: str, round_index: int) -> Path:
    if round_index == EXPERT_ROUND:
        return expert_root(experiment, settings) / f"round{round_index}"
    return step2.samples_root(experiment, settings) / version / f"round{round_index}"


def model_path(experiment: Experiment, settings: dict, version: str, round_index: int) -> Path:
    return group_root(experiment, settings) / "models" / f"{version}_round{round_index}.pt"


def system_name(version: str, round_index: int, offset: float) -> str:
    return f"g_{version}_round{round_index}_o{offset}"


def graph_label(version: str) -> str:
    return f"graph {version}"


def collection_policy(experiment: Experiment, settings: dict, version: str,
                      round_index: int) -> tuple[str, str | None]:
    if round_index == EXPERT_ROUND:
        return ORACLE, None
    return MODEL, str(model_path(experiment, settings, version, round_index - 1))


def collect_round(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, version: str,
                  round_index: int, delta: float, workers: int, limit: int | None) -> None:
    policy, scorer = collection_policy(experiment, settings, version, round_index)
    target = samples_dir(experiment, settings, version, round_index)
    label = "expert round" if round_index == EXPERT_ROUND else f"{version} round {round_index}"
    jobs = [Job(f"collect {label}", policy, scorer, "train", delta, paths, settings_path,
                record_every=settings["record_every"], samples=str(target), dataset=item.dataset, uri=item.uri,
                new_offset=settings["collection_offset"])
            for item in step2.items_of(experiment, "train", limit)]
    run_jobs(collect_job, jobs, workers, f"collect {label}")
    missing = [job.uri for job in jobs if not (target / f"{job.dataset}__{job.uri}.npz").exists()]
    if missing:
        raise SystemExit(f"{label}: no samples for {', '.join(missing)}")


def train_round(experiment: Experiment, settings: dict, version: str, turn_taking: bool,
                round_index: int) -> pd.DataFrame:
    path = model_path(experiment, settings, version, round_index)
    history_path = path.with_suffix(".csv")
    if path.exists() and history_path.exists():
        return pd.read_csv(history_path)
    meetings = load_graph_samples([samples_dir(experiment, settings, version, k) for k in range(1, round_index + 1)])
    device = torch.device(experiment.device if torch.cuda.is_available() else "cpu")
    model, history = train_graph_scorer(meetings, settings, turn_taking, device, f"{version} round {round_index}")
    table = pd.DataFrame(history).assign(version=version, round=round_index)
    save_graph_scorer(model, path)
    table.to_csv(history_path, index=False)
    return table


def run_training(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, workers: int,
                 limit: int | None) -> pd.DataFrame:
    step2.require_cache(experiment, paths, "train", limit)
    delta = step2.tuned_delta(experiment)
    versions = settings["versions"]
    collect_round(experiment, paths, settings_path, settings, next(iter(versions)), EXPERT_ROUND, delta, workers, limit)
    histories = []
    for version, turn_taking in versions.items():
        for round_index in range(1, settings["rounds"] + 1):
            if round_index > EXPERT_ROUND:
                collect_round(experiment, paths, settings_path, settings, version, round_index, delta, workers, limit)
            histories.append(train_round(experiment, settings, version, turn_taking, round_index))
    return pd.concat(histories, ignore_index=True)


def candidate_jobs(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, role: str,
                   limit: int | None) -> list[Job]:
    delta = step2.tuned_delta(experiment)
    jobs = [Job(DIART_NAME, DIART, None, role, delta, paths, settings_path, limit),
            Job(ORACLE_NAME, ORACLE, None, role, delta, paths, settings_path, limit)]
    for version in settings["versions"]:
        for round_index in range(1, settings["rounds"] + 1):
            path = model_path(experiment, settings, version, round_index)
            if not path.exists():
                raise SystemExit(f"{path} is missing; run the train stage first")
            jobs += [Job(system_name(version, round_index, offset), MODEL, str(path), role, delta, paths,
                         settings_path, limit, new_offset=offset) for offset in settings["offset_grid"]]
    return jobs


def tuned_diart(experiment: Experiment) -> tuple[str, str, str]:
    return "tuned diart", variant1b.GROUP, step2.tuned_diart_name(experiment)


def step2_system(experiment: Experiment) -> tuple[str, str, str]:
    path = experiment.results_root / variant2.GROUP / step2.SELECTION_FILE
    if not path.exists():
        raise SystemExit(f"{path} is missing; run the variant 2 dev stage first")
    return STEP2_LABEL, variant2.GROUP, json.loads(path.read_text())["model"]


def assert_same_outputs(experiment: Experiment, role: str, limit: int | None, mine: tuple, theirs: tuple,
                        message: str) -> None:
    differing = []
    for dataset in experiment.datasets(role):
        for item in load_split(experiment, role, dataset, limit):
            first = step2.folder(experiment, *mine, role, dataset) / "rttm" / f"{item.uri}.rttm"
            second = step2.folder(experiment, *theirs, role, dataset) / "rttm" / f"{item.uri}.rttm"
            if not second.exists() or first.read_text() != second.read_text():
                differing.append(item.uri)
    if differing:
        raise SystemExit(f"{message}: {', '.join(differing)}")


def comparison(experiment: Experiment, role: str, candidate: tuple, reference: tuple, limit: int | None) -> list[dict]:
    rows, parts_ref, parts_cand, strata = [], [], [], []
    name = f"{candidate[0]} vs {reference[0]}"
    for index, dataset in enumerate(experiment.datasets(role)):
        items = load_split(experiment, role, dataset, limit)
        ref_dir = step2.folder(experiment, *reference[1:], role, dataset)
        cand_dir = step2.folder(experiment, *candidate[1:], role, dataset)
        assert_complete(items, ref_dir)
        assert_complete(items, cand_dir)
        ref = system_components(items, ref_dir / "rttm", experiment.scoring, f"{reference[0]} {dataset}")
        cand = system_components(items, cand_dir / "rttm", experiment.scoring, f"{candidate[0]} {dataset}")
        rows.append({"comparison": name, "dataset": dataset, **paired_bootstrap(ref, cand, np.zeros(len(items)))})
        parts_ref.append(ref)
        parts_cand.append(cand)
        strata.append(np.full(len(items), index))
    rows.append({"comparison": name, "dataset": "all",
                 **paired_bootstrap(np.concatenate(parts_ref), np.concatenate(parts_cand), np.concatenate(strata))})
    return rows


def comparisons(experiment: Experiment, role: str, graphs: list[tuple], references: list[tuple],
                limit: int | None) -> pd.DataFrame:
    rows = [row for graph in graphs for reference in references
            for row in comparison(experiment, role, graph, reference, limit)]
    for index, first in enumerate(graphs):
        for second in graphs[index + 1:]:
            rows += comparison(experiment, role, first, second, limit)
    return pd.DataFrame(rows)


def selected_graphs(experiment: Experiment, settings: dict) -> list[tuple]:
    path = group_root(experiment, settings) / SELECTION_FILE
    if not path.exists():
        raise SystemExit("no model selected yet; run the dev stage first")
    selection = json.loads(path.read_text())
    if not selection:
        raise SystemExit("no graph model was eligible on dev")
    return [(graph_label(version), results_group(settings), chosen["model"]) for version, chosen in selection.items()]


def select(table: pd.DataFrame, jobs: list[Job], versions: dict) -> dict:
    selection = {}
    for version in versions:
        models = table[table["name"].str.startswith(f"g_{version}_round") & table["eligible"]]
        if len(models):
            best = models.sort_values(["der", "name"], kind="stable").iloc[0]["name"]
            job = next(j for j in jobs if j.name == best)
            selection[version] = {"model": best, "scorer": Path(job.scorer).name, "offset": job.new_offset}
    return selection


def save(experiment: Experiment, settings: dict, table: pd.DataFrame, name: str) -> None:
    group_root(experiment, settings).mkdir(parents=True, exist_ok=True)
    table.to_csv(group_root(experiment, settings) / name, index=False)


def error_types(experiment: Experiment, role: str, systems: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame([{"system": label, **system_breakdown(step2.outputs_of(experiment, group, name, role, None),
                                                              experiment.scoring, label)}
                         for label, group, name in systems])


def run_dev(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, workers: int,
            limit: int | None) -> pd.DataFrame:
    step2.require_cache(experiment, paths, "dev", limit)
    group = results_group(settings)
    reference, scorer = tuned_diart(experiment), step2_system(experiment)
    jobs = candidate_jobs(experiment, paths, settings_path, settings, "dev", limit)
    run_jobs(evaluate_job, jobs, workers, "evaluate on dev")
    assert_same_outputs(experiment, "dev", limit, (group, DIART_NAME), reference[1:],
                        "the diart policy does not reproduce tuned diart")
    assert_same_outputs(experiment, "dev", limit, (group, ORACLE_NAME), (variant2.GROUP, step2.ORACLE_NAME),
                        "the expert policy does not reproduce the expert of step 2")
    fixed = [reference, scorer] if limit is None else [reference]
    rows = [{"system": label, "name": name, **step2.pooled(experiment, group, name, "dev", limit)}
            for label, group, name in fixed]
    rows += [{"system": job.name, "name": job.name, **step2.pooled(experiment, group, job.name, "dev", limit)}
             for job in jobs]
    table = pd.DataFrame(rows)
    limit_error = table.iloc[0]["speaker_count_error"] + settings["max_extra_speaker_error"]
    table = table.assign(eligible=table["speaker_count_error"] <= limit_error + 1e-9)
    if limit is not None:
        return table
    save(experiment, settings, table, "dev.csv")
    selection = select(table, jobs, settings["versions"])
    (group_root(experiment, settings) / SELECTION_FILE).write_text(json.dumps(selection, indent=1))
    if selection:
        graphs = selected_graphs(experiment, settings)
        save(experiment, settings, comparisons(experiment, "dev", graphs, [reference, scorer], None),
             "bootstrap_dev.csv")
        systems = [reference, scorer, *graphs, ("expert", group, ORACLE_NAME)]
        save(experiment, settings, error_types(experiment, "dev", systems), "error_types_dev.csv")
    return table


def dataset_scores(experiment: Experiment, system: tuple, role: str, dataset: str) -> dict:
    label, group, name = system
    items = load_split(experiment, role, dataset)
    scoring = experiment.scoring
    scorer = DerScorer(scoring["collar"], scoring["skip_overlap"], scoring["use_uem"])
    place = step2.folder(experiment, group, name, role, dataset)
    assert_complete(items, place)
    for item in items:
        scorer.add(load_rttm(item.rttm, item.uri), load_rttm(place / "rttm" / f"{item.uri}.rttm", item.uri),
                   load_uem(item.uem, item.uri))
    return {"system": label, "dataset": dataset, **scorer.summary()}


def run_test(experiment: Experiment, paths: Paths, settings_path: Path, workers: int) -> pd.DataFrame:
    settings = load_settings(settings_path)
    graphs = selected_graphs(experiment, settings)
    selection = json.loads((group_root(experiment, settings) / SELECTION_FILE).read_text())
    step2.require_cache(experiment, paths, "test", None)
    delta = step2.tuned_delta(experiment)
    jobs = [Job(chosen["model"], MODEL, str(group_root(experiment, settings) / "models" / chosen["scorer"]), "test", delta,
                paths, settings_path, new_offset=chosen["offset"]) for chosen in selection.values()]
    run_jobs(evaluate_job, jobs, workers, "evaluate on test")
    diart = ("diart", variant1b.BASELINE_GROUP, variant1b.BASELINE_SYSTEM)
    references = [tuned_diart(experiment), diart, step2_system(experiment)]
    table = pd.DataFrame([dataset_scores(experiment, system, "test", dataset)
                          for system in references + graphs for dataset in experiment.datasets("test")])
    save(experiment, settings, table, "test_results.csv")
    save(experiment, settings, comparisons(experiment, "test", graphs, references, None), "bootstrap_test.csv")
    return table
