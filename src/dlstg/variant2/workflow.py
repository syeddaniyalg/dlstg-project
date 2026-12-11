import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dlstg.baselines import load_config
from dlstg.evaluation.bootstrap import paired_bootstrap, system_components
from dlstg.evaluation.data import load_split
from dlstg.evaluation.error_types import system_breakdown
from dlstg.evaluation.metrics import Scorer as DerScorer, load_rttm, load_uem
from dlstg.evaluation.runner import assert_complete
from dlstg.experiment import Experiment
from dlstg.replay import diart_options, frontend_cache
from dlstg.settings import PROJECT_ROOT
from dlstg.variant1b import workflow as variant1b
from dlstg.variant1b.systems import history_spec
from dlstg.variant1b.tuning import Paths
from dlstg.variant2 import GROUP
from dlstg.variant2.clustering import DIART, MODEL, ORACLE
from dlstg.variant2.model import save_scorer
from dlstg.variant2.runner import Job, collect_job, evaluate_job, run_jobs
from dlstg.variant2.training import load_samples, train_scorer

DIART_NAME, ORACLE_NAME = "v2_diart", "v2_oracle"
SELECTION_FILE = "selection.json"
METRICS = ["der", "false_alarm", "missed", "confusion", "overlap_der", "speaker_count_error"]


def group_root(experiment: Experiment) -> Path:
    return experiment.results_root / GROUP


def samples_root(experiment: Experiment, settings: dict) -> Path:
    root = Path(settings["samples_root"])
    return root if root.is_absolute() else PROJECT_ROOT / root


def samples_dir(experiment: Experiment, settings: dict, round_index: int) -> Path:
    return samples_root(experiment, settings) / f"round{round_index}"


def model_path(experiment: Experiment, round_index: int) -> Path:
    return group_root(experiment) / "models" / f"scorer_round{round_index}.pt"


def round_name(round_index: int, offset: float) -> str:
    return f"v2_round{round_index}_o{offset}"


def tuned_delta(experiment: Experiment) -> float:
    fair = variant1b.read_selection(experiment, variant1b.FAIR_SELECTION_FILE)
    if "delta" not in fair:
        raise SystemExit("the tuned threshold is not selected yet; run the variant 1B fairness stage first")
    return float(fair["delta"])


def tuned_diart_name(experiment: Experiment) -> str:
    return history_spec(0.0, delta=tuned_delta(experiment)).name


def folder(experiment: Experiment, group: str, name: str, role: str, dataset: str) -> Path:
    return experiment.results_root / group / name / role / dataset


def reference_folders(experiment: Experiment, role: str) -> dict:
    references = {"tuned diart": (variant1b.GROUP, tuned_diart_name(experiment))}
    if role == "test":
        references["diart"] = (variant1b.BASELINE_GROUP, variant1b.BASELINE_SYSTEM)
    return references


def items_of(experiment: Experiment, role: str, limit: int | None) -> list:
    return [item for dataset in experiment.datasets(role) for item in load_split(experiment, role, dataset, limit)]


def outputs_of(experiment: Experiment, group: str, name: str, role: str, limit: int | None) -> list[tuple]:
    outputs = []
    for dataset in experiment.datasets(role):
        items = load_split(experiment, role, dataset, limit)
        place = folder(experiment, group, name, role, dataset)
        assert_complete(items, place)
        outputs += [(item, place / "rttm") for item in items]
    return outputs


def pooled(experiment: Experiment, group: str, name: str, role: str, limit: int | None) -> dict:
    scoring = experiment.scoring
    scorer = DerScorer(scoring["collar"], scoring["skip_overlap"], scoring["use_uem"])
    for item, rttm_dir in outputs_of(experiment, group, name, role, limit):
        scorer.add(load_rttm(item.rttm, item.uri), load_rttm(rttm_dir / f"{item.uri}.rttm", item.uri),
                   load_uem(item.uem, item.uri))
    return scorer.summary()


def require_cache(experiment: Experiment, paths: Paths, role: str, limit: int | None) -> None:
    cache = frontend_cache(experiment, diart_options(load_config(paths.config), experiment), role)
    missing = cache.missing(items_of(experiment, role, limit))
    if missing:
        raise SystemExit(f"{len(missing)} {role} recordings are not cached; run scripts/cache_frontend.py --role {role}")


def collection_policy(experiment: Experiment, round_index: int) -> tuple[str, str | None]:
    if round_index == 1:
        return ORACLE, None
    return MODEL, str(model_path(experiment, round_index - 1))


def collect_round(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, round_index: int,
                  delta: float, workers: int, limit: int | None) -> None:
    policy, scorer = collection_policy(experiment, round_index)
    target = samples_dir(experiment, settings, round_index)
    jobs = [Job(f"collect_round{round_index}", policy, scorer, "train", delta, paths, settings_path,
                record_every=settings["record_every"], samples=str(target), dataset=item.dataset, uri=item.uri,
                new_offset=settings["collection_offset"])
            for item in items_of(experiment, "train", limit)]
    run_jobs(collect_job, jobs, workers, f"collect round {round_index}")
    missing = [job.uri for job in jobs if not (target / f"{job.dataset}__{job.uri}.npz").exists()]
    if missing:
        raise SystemExit(f"round {round_index}: no samples for {', '.join(missing)}")


def train_round(experiment: Experiment, settings: dict, round_index: int) -> pd.DataFrame:
    path = model_path(experiment, round_index)
    history_path = path.with_suffix(".csv")
    if path.exists() and history_path.exists():
        return pd.read_csv(history_path)
    meetings = load_samples([samples_dir(experiment, settings, k) for k in range(1, round_index + 1)])
    device = torch.device(experiment.device if torch.cuda.is_available() else "cpu")
    model, history = train_scorer(meetings, settings["hidden"], settings["epochs"], settings["learning_rate"],
                                  settings["batch_size"], settings["validation_share"], device, f"round {round_index}")
    table = pd.DataFrame(history).assign(round=round_index)
    save_scorer(model, path)
    table.to_csv(history_path, index=False)
    return table


def run_training(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, workers: int,
                 limit: int | None) -> pd.DataFrame:
    require_cache(experiment, paths, "train", limit)
    delta = tuned_delta(experiment)
    histories = []
    for round_index in range(1, settings["rounds"] + 1):
        collect_round(experiment, paths, settings_path, settings, round_index, delta, workers, limit)
        histories.append(train_round(experiment, settings, round_index))
    return pd.concat(histories, ignore_index=True)


def candidate_jobs(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, role: str,
                   limit: int | None) -> list[Job]:
    delta = tuned_delta(experiment)
    jobs = [Job(DIART_NAME, DIART, None, role, delta, paths, settings_path, limit),
            Job(ORACLE_NAME, ORACLE, None, role, delta, paths, settings_path, limit)]
    for round_index in range(1, settings["rounds"] + 1):
        path = model_path(experiment, round_index)
        if not path.exists():
            raise SystemExit(f"{path} is missing; run the train stage first")
        jobs += [Job(round_name(round_index, offset), MODEL, str(path), role, delta, paths, settings_path, limit,
                     new_offset=offset) for offset in settings["offset_grid"]]
    return jobs


def assert_diart_policy(experiment: Experiment, role: str, limit: int | None) -> None:
    differing = []
    for dataset in experiment.datasets(role):
        for item in load_split(experiment, role, dataset, limit):
            mine = folder(experiment, GROUP, DIART_NAME, role, dataset) / "rttm" / f"{item.uri}.rttm"
            theirs = folder(experiment, variant1b.GROUP, tuned_diart_name(experiment), role, dataset) / "rttm" / f"{item.uri}.rttm"
            if mine.read_text() != theirs.read_text():
                differing.append(item.uri)
    if differing:
        raise SystemExit(f"the diart policy does not reproduce tuned diart: {', '.join(differing)}")


def bootstrap_table(experiment: Experiment, role: str, candidate: str, references: dict, limit: int | None) -> pd.DataFrame:
    rows = []
    for label, (group, name) in references.items():
        parts_ref, parts_cand, strata = [], [], []
        for index, dataset in enumerate(experiment.datasets(role)):
            items = load_split(experiment, role, dataset, limit)
            ref_dir, cand_dir = folder(experiment, group, name, role, dataset), folder(experiment, GROUP, candidate, role, dataset)
            assert_complete(items, ref_dir)
            assert_complete(items, cand_dir)
            ref = system_components(items, ref_dir / "rttm", experiment.scoring, f"{label} {dataset}")
            cand = system_components(items, cand_dir / "rttm", experiment.scoring, f"{candidate} {dataset}")
            rows.append({"comparison": f"{candidate} vs {label}", "dataset": dataset,
                         **paired_bootstrap(ref, cand, np.zeros(len(items)))})
            parts_ref.append(ref)
            parts_cand.append(cand)
            strata.append(np.full(len(items), index))
        rows.append({"comparison": f"{candidate} vs {label}", "dataset": "all",
                     **paired_bootstrap(np.concatenate(parts_ref), np.concatenate(parts_cand), np.concatenate(strata))})
    return pd.DataFrame(rows)


def save(experiment: Experiment, table: pd.DataFrame, name: str, limit: int | None) -> None:
    if limit is None:
        group_root(experiment).mkdir(parents=True, exist_ok=True)
        table.to_csv(group_root(experiment) / name, index=False)


def run_dev(experiment: Experiment, paths: Paths, settings_path: Path, settings: dict, workers: int,
            limit: int | None) -> pd.DataFrame:
    require_cache(experiment, paths, "dev", limit)
    jobs = candidate_jobs(experiment, paths, settings_path, settings, "dev", limit)
    run_jobs(evaluate_job, jobs, workers, "evaluate on dev")
    assert_diart_policy(experiment, "dev", limit)
    reference = tuned_diart_name(experiment)
    rows = [{"system": "tuned diart", "name": reference, **pooled(experiment, variant1b.GROUP, reference, "dev", limit)}]
    rows += [{"system": job.name, "name": job.name, **pooled(experiment, GROUP, job.name, "dev", limit)} for job in jobs]
    table = pd.DataFrame(rows)
    limit_error = table.iloc[0]["speaker_count_error"] + settings["max_extra_speaker_error"]
    table = table.assign(eligible=table["speaker_count_error"] <= limit_error + 1e-9)
    models = table[table["name"].str.startswith("v2_round") & table["eligible"]]
    save(experiment, table, "dev.csv", limit)
    if limit is None and len(models):
        best = models.sort_values(["der", "name"], kind="stable").iloc[0]["name"]
        job = next(j for j in jobs if j.name == best)
        selection = {"model": best, "scorer": Path(job.scorer).name, "offset": job.new_offset}
        (group_root(experiment) / SELECTION_FILE).write_text(json.dumps(selection, indent=1))
        save(experiment, bootstrap_table(experiment, "dev", best, reference_folders(experiment, "dev"), None),
             "bootstrap_dev.csv", None)
        save(experiment, error_types(experiment, "dev", [best, ORACLE_NAME]), "error_types_dev.csv", None)
    return table


def error_types(experiment: Experiment, role: str, names: list[str]) -> pd.DataFrame:
    rows = []
    reference = tuned_diart_name(experiment)
    for label, group, name in [("tuned diart", variant1b.GROUP, reference)] + [(n, GROUP, n) for n in names]:
        rows.append({"system": label, **system_breakdown(outputs_of(experiment, group, name, role, None),
                                                         experiment.scoring, label)})
    return pd.DataFrame(rows)


def run_test(experiment: Experiment, paths: Paths, settings_path: Path, workers: int) -> pd.DataFrame:
    path = group_root(experiment) / SELECTION_FILE
    if not path.exists():
        raise SystemExit("no model selected yet; run the dev stage first")
    selection = json.loads(path.read_text())
    name = selection["model"]
    require_cache(experiment, paths, "test", None)
    job = Job(name, MODEL, str(group_root(experiment) / "models" / selection["scorer"]), "test",
              tuned_delta(experiment), paths, settings_path, new_offset=selection["offset"])
    run_jobs(evaluate_job, [job], workers, "evaluate on test")
    rows = []
    for label, (group, system) in {**reference_folders(experiment, "test"), name: (GROUP, name)}.items():
        for dataset in experiment.datasets("test"):
            items = load_split(experiment, "test", dataset)
            scoring = experiment.scoring
            scorer = DerScorer(scoring["collar"], scoring["skip_overlap"], scoring["use_uem"])
            place = folder(experiment, group, system, "test", dataset)
            assert_complete(items, place)
            for item in items:
                scorer.add(load_rttm(item.rttm, item.uri), load_rttm(place / "rttm" / f"{item.uri}.rttm", item.uri),
                           load_uem(item.uem, item.uri))
            rows.append({"system": label, "dataset": dataset, **scorer.summary()})
    table = pd.DataFrame(rows)
    save(experiment, table, "test_results.csv", None)
    save(experiment, bootstrap_table(experiment, "test", name, reference_folders(experiment, "test"), None),
         "bootstrap_test.csv", None)
    return table
