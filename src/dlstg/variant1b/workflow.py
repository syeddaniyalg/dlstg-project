import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from dlstg.baselines import load_config
from dlstg.evaluation.bootstrap import paired_bootstrap, system_components
from dlstg.evaluation.data import load_split
from dlstg.evaluation.error_types import system_breakdown
from dlstg.evaluation.report import assert_comparable, collect_scores
from dlstg.evaluation.runner import assert_complete
from dlstg.experiment import Experiment
from dlstg.replay import GROUP, REPLAY_NAME, diart_options, frontend_cache
from dlstg.replay.check import differing_outputs
from dlstg.variant1b.clustering import PREVIOUS
from dlstg.variant1b.systems import (HISTORY_PREFIX, ORACLE_NAME, PREDICTED, TINY_WEIGHT, TRUE, HistorySpec,
                                    OracleNewSpec, history_spec)
from dlstg.variant1b.tuning import Paths, Task, pooled_scores, run_tasks, system_dir

SELECTION_FILE = "selection.json"
FAIR_SELECTION_FILE = "selection_fair.json"
BASELINE_GROUP = "baselines"
BASELINE_SYSTEM = "diart"
METRICS = ["der", "false_alarm", "missed", "confusion", "overlap_der", "speaker_count_error"]


def group_root(experiment: Experiment) -> Path:
    return experiment.results_root / GROUP


def tasks_for(specs: list, role: str, datasets: list[str], limit: int | None, paths: Paths) -> list[Task]:
    return [Task(spec, role, tuple(datasets), limit, paths) for spec in specs]


def score_row(experiment: Experiment, name: str, role: str, datasets: list[str], limit: int | None,
              **params) -> dict:
    scores = pooled_scores(experiment, name, role, datasets, limit)
    return {"system": name, **params, **{key: scores[key] for key in METRICS}}


def spec_row(experiment: Experiment, spec: HistorySpec, role: str, datasets: list[str], limit: int | None) -> dict:
    return score_row(experiment, spec.name, role, datasets, limit, continuity=spec.continuity,
                     margin=spec.margin, graph=spec.graph, model=spec.model or "-", delta=spec.delta,
                     history=spec.history)


def best_row(table: pd.DataFrame) -> pd.Series:
    return table.sort_values(["der", "continuity", "graph"], kind="stable").iloc[0]


def save_table(experiment: Experiment, table: pd.DataFrame, name: str, limit: int | None) -> None:
    if limit is None:
        group_root(experiment).mkdir(parents=True, exist_ok=True)
        table.to_csv(group_root(experiment) / name, index=False)


def read_selection(experiment: Experiment, file_name: str = SELECTION_FILE) -> dict:
    path = group_root(experiment) / file_name
    selection = json.loads(path.read_text()) if path.exists() else {}
    return selection if selection.get("version") == HISTORY_PREFIX else {}


def write_selection(experiment: Experiment, selection: dict, limit: int | None,
                    file_name: str = SELECTION_FILE) -> None:
    if limit is None:
        (group_root(experiment) / file_name).write_text(json.dumps(selection, indent=1))


def require_replay_check(experiment: Experiment, role: str, datasets: list[str]) -> None:
    missing = [d for d in datasets if not (system_dir(experiment, REPLAY_NAME, role, d) / "scores.json").exists()]
    if missing:
        raise SystemExit(f"no replay check for {role} ({', '.join(missing)}); run scripts/check_replay.py --role {role}")


def differing_from_system(experiment: Experiment, items: list, name: str, reference: str, role: str,
                          dataset: str) -> list[str]:
    folder, reference_folder = (system_dir(experiment, n, role, dataset) / "rttm" for n in (name, reference))
    return [item.uri for item in items
            if (folder / f"{item.uri}.rttm").read_text() != (reference_folder / f"{item.uri}.rttm").read_text()]


def assert_same_outputs(experiment: Experiment, paths: Paths, role: str, datasets: list[str], limit: int | None,
                        name: str, reference: str | None) -> None:
    cache = frontend_cache(experiment, diart_options(load_config(paths.config), experiment))
    for dataset in datasets:
        items = load_split(experiment, role, dataset, limit)
        if reference is None:
            differing = differing_outputs(items, cache, system_dir(experiment, name, role, dataset))
        else:
            differing = differing_from_system(experiment, items, name, reference, role, dataset)
        if differing:
            target = reference or "diart"
            raise SystemExit(f"{name} does not reproduce {target} on {dataset}: {', '.join(differing)}")


def reference_name(continuity: float, margin: float) -> str | None:
    return history_spec(continuity, margin=margin).name if continuity > 0 else None


def run_oracle(experiment: Experiment, paths: Paths, role: str, limit: int | None) -> pd.DataFrame:
    datasets = experiment.datasets(role)
    require_replay_check(experiment, role, datasets)
    run_tasks(tasks_for([None], role, datasets, limit, paths), workers=1)
    rows = [score_row(experiment, name, role, datasets, limit) for name in (REPLAY_NAME, ORACLE_NAME)]
    table = pd.DataFrame(rows)
    save_table(experiment, table, f"oracle_{role}.csv", limit)
    return table


def continuity_specs(settings: dict, delta: float | None = None) -> list[HistorySpec]:
    if 0.0 not in settings["continuity_grid"]:
        raise SystemExit("continuity_grid must contain 0.0, the diart reference")
    history = [history_spec(weight, margin=margin, delta=delta) for margin in settings["margin_grid"]
               for weight in settings["continuity_grid"] if weight > 0]
    return [history_spec(0.0, delta=delta)] + history


def mark_eligible(table: pd.DataFrame, speaker_error_limit: float) -> pd.DataFrame:
    return table.assign(eligible=table["speaker_count_error"] <= speaker_error_limit + 1e-9)


def continuity_selection(table: pd.DataFrame, speaker_error_limit: float) -> dict:
    eligible = table[table["eligible"]]
    best = best_row(eligible)
    history = table[table["continuity"] > 0]
    eligible_history = history[history["eligible"]]
    margin_source = best if best["continuity"] > 0 else best_row(eligible_history if len(eligible_history) else history)
    return {"version": HISTORY_PREFIX, "continuity": float(best["continuity"]),
            "margin": float(margin_source["margin"]), "speaker_error_limit": speaker_error_limit}


def tune_continuity(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
                    limit: int | None, delta: float | None = None) -> tuple[pd.DataFrame, dict]:
    datasets = experiment.datasets(role)
    specs = continuity_specs(settings, delta)
    tiny = history_spec(TINY_WEIGHT, margin=max(settings["margin_grid"]), delta=delta)
    run_tasks(tasks_for(specs + [tiny], role, datasets, limit, paths), workers)
    diart_name = specs[0].name
    if delta is None:
        assert_same_outputs(experiment, paths, role, datasets, limit, diart_name, None)
    assert_same_outputs(experiment, paths, role, datasets, limit, tiny.name, None if delta is None else diart_name)
    table = pd.DataFrame([spec_row(experiment, spec, role, datasets, limit) for spec in specs])
    diart_error = float(table.loc[table["continuity"] == 0, "speaker_count_error"].iloc[0])
    speaker_error_limit = diart_error + settings["max_extra_speaker_error"]
    table = mark_eligible(table, speaker_error_limit)
    return table, continuity_selection(table, speaker_error_limit)


def run_continuity(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
                   limit: int | None) -> pd.DataFrame:
    table, selection = tune_continuity(experiment, paths, settings, role, workers, limit)
    save_table(experiment, table, "continuity.csv", limit)
    write_selection(experiment, selection, limit)
    return table


def default_delta(experiment: Experiment, paths: Paths) -> float:
    return float(diart_options(load_config(paths.config), experiment)["delta_new"])


def grid_default(grid: list[float], default: float) -> float:
    matches = [value for value in grid if math.isclose(value, default)]
    if not matches:
        raise SystemExit(f"delta_grid must contain diart's default threshold {default}")
    return matches[0]


def tuned_delta(table: pd.DataFrame, default: float) -> float:
    ranked = table.assign(distance=(table["delta"] - default).abs()).sort_values(["der", "distance"], kind="stable")
    return float(ranked.iloc[0]["delta"])


def run_fairness(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
                 limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    datasets = experiment.datasets(role)
    default = default_delta(experiment, paths)
    specs = [history_spec(0.0, delta=delta) for delta in settings["delta_grid"]]
    run_tasks(tasks_for(specs, role, datasets, limit, paths), workers)
    default_spec = history_spec(0.0, delta=grid_default(settings["delta_grid"], default))
    assert_same_outputs(experiment, paths, role, datasets, limit, default_spec.name, None)
    delta_table = pd.DataFrame([spec_row(experiment, spec, role, datasets, limit) for spec in specs])
    save_table(experiment, delta_table, "fairness_delta.csv", limit)
    delta = tuned_delta(delta_table, default)
    table, selection = tune_continuity(experiment, paths, settings, role, workers, limit, delta)
    save_table(experiment, table, "fairness_continuity.csv", limit)
    write_selection(experiment, {**selection, "delta": delta}, limit, FAIR_SELECTION_FILE)
    return delta_table, table


def graph_specs(settings: dict, continuity: float, margin: float) -> list[HistorySpec]:
    specs = [history_spec(continuity, weight, model, margin)
             for model in settings["prior"]["models"] for weight in settings["graph_grid"]]
    return list(dict.fromkeys(specs))


def best_graph_weights(table: pd.DataFrame, models: list[str]) -> dict:
    reference = table[table["graph"] == 0]
    eligible = table[table["eligible"]]
    return {model: float(best_row(pd.concat([reference, eligible[eligible["model"] == model]]))["graph"])
            for model in models}


def run_graph(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
              limit: int | None) -> pd.DataFrame:
    selection = read_selection(experiment)
    if "speaker_error_limit" not in selection:
        raise SystemExit("no continuity weight and margin selected yet; run the continuity stage first")
    datasets = experiment.datasets(role)
    continuity, margin = selection["continuity"], selection["margin"]
    specs = graph_specs(settings, continuity, margin)
    tiny = [history_spec(continuity, TINY_WEIGHT, model, margin) for model in settings["prior"]["models"]]
    run_tasks(tasks_for(specs + tiny, role, datasets, limit, paths), workers)
    for spec in tiny:
        assert_same_outputs(experiment, paths, role, datasets, limit, spec.name, reference_name(continuity, margin))
    table = pd.DataFrame([spec_row(experiment, spec, role, datasets, limit) for spec in specs])
    table = mark_eligible(table, selection["speaker_error_limit"])
    save_table(experiment, table, "graph.csv", limit)
    selection["graph"] = best_graph_weights(table, list(settings["prior"]["models"]))
    write_selection(experiment, selection, limit)
    return table


def final_specs(selection: dict) -> list[HistorySpec]:
    continuity, margin = selection["continuity"], selection["margin"]
    specs = [history_spec(continuity, margin=margin)] + [history_spec(continuity, weight, model, margin)
                                                         for model, weight in selection["graph"].items()]
    return list(dict.fromkeys(specs))


def require_test_cache(experiment: Experiment, paths: Paths, datasets: list[str]) -> None:
    cache = frontend_cache(experiment, diart_options(load_config(paths.config), experiment))
    missing = [d for d in datasets if cache.missing(load_split(experiment, "test", d))]
    if missing:
        raise SystemExit(f"test front end is not cached for {', '.join(missing)}; "
                         f"run scripts/cache_frontend.py --role test --workers 1")


def fair_specs(fair: dict) -> list[HistorySpec]:
    delta = fair["delta"]
    specs = [history_spec(0.0, delta=delta), history_spec(fair["continuity"], margin=fair["margin"], delta=delta)]
    return list(dict.fromkeys(specs))


def read_selections(experiment: Experiment) -> tuple[dict, dict]:
    selection = read_selection(experiment)
    fair = read_selection(experiment, FAIR_SELECTION_FILE)
    if "graph" not in selection:
        raise SystemExit("weights are not fully selected yet; run the continuity and graph stages first")
    if "delta" not in fair:
        raise SystemExit("the tuned threshold is not selected yet; run the fairness stage first")
    return selection, fair


def run_test(experiment: Experiment, paths: Paths, workers: int) -> pd.DataFrame:
    selection, fair = read_selections(experiment)
    datasets = experiment.datasets("test")
    require_test_cache(experiment, paths, datasets)
    require_replay_check(experiment, "test", datasets)
    specs = list(dict.fromkeys(final_specs(selection) + fair_specs(fair)))
    run_tasks(tasks_for(specs, "test", datasets, None, paths), workers)
    ours = collect_scores(group_root(experiment))
    ours = ours[(ours["role"] == "test") & ours["system"].isin([spec.name for spec in specs])]
    baseline = collect_scores(experiment.results_root / BASELINE_GROUP)
    baseline = baseline[(baseline["role"] == "test") & (baseline["system"] == BASELINE_SYSTEM)]
    table = pd.concat([baseline, ours], ignore_index=True)
    assert_comparable(table)
    save_table(experiment, table, "test_results.csv", None)
    return table


def comparison_pairs(selection: dict, fair: dict) -> list[tuple[str, str | None, str]]:
    diart_tuned = history_spec(0.0, delta=fair["delta"]).name
    pairs = [(f"{spec.name} vs diart", None, spec.name) for spec in final_specs(selection) if spec.uses_history()]
    pairs.append(("tuned diart vs diart", None, diart_tuned))
    tuned = history_spec(fair["continuity"], margin=fair["margin"], delta=fair["delta"])
    if tuned.uses_history():
        pairs.append((f"{tuned.name} vs tuned diart", diart_tuned, tuned.name))
    return pairs


def output_folder(experiment: Experiment, name: str | None, role: str, dataset: str) -> Path:
    if name is not None:
        return system_dir(experiment, name, role, dataset)
    if role == "test":
        return experiment.results_root / BASELINE_GROUP / BASELINE_SYSTEM / role / dataset
    return system_dir(experiment, history_spec(0.0).name, role, dataset)


def components_of(experiment: Experiment, name: str | None, role: str, dataset: str, items: list,
                  store: dict) -> np.ndarray:
    folder = output_folder(experiment, name, role, dataset)
    if folder not in store:
        assert_complete(items, folder)
        store[folder] = system_components(items, folder / "rttm", experiment.scoring, f"{name or 'diart'} {dataset}")
    return store[folder]


def bootstrap_rows(experiment: Experiment, role: str, label: str, reference: str | None, candidate: str,
                   store: dict) -> list[dict]:
    rows, all_reference, all_candidate, strata = [], [], [], []
    for index, dataset in enumerate(experiment.datasets(role)):
        items = load_split(experiment, role, dataset)
        ref = components_of(experiment, reference, role, dataset, items, store)
        cand = components_of(experiment, candidate, role, dataset, items, store)
        rows.append({"comparison": label, "dataset": dataset, **paired_bootstrap(ref, cand, np.zeros(len(items)))})
        all_reference.append(ref)
        all_candidate.append(cand)
        strata.append(np.full(len(items), index))
    pooled = paired_bootstrap(np.concatenate(all_reference), np.concatenate(all_candidate), np.concatenate(strata))
    return rows + [{"comparison": label, "dataset": "all", **pooled}]


def run_bootstrap(experiment: Experiment, role: str) -> pd.DataFrame:
    selection, fair = read_selections(experiment)
    store = {}
    rows = [row for label, reference, candidate in comparison_pairs(selection, fair)
            for row in bootstrap_rows(experiment, role, label, reference, candidate, store)]
    table = pd.DataFrame(rows)
    save_table(experiment, table, f"bootstrap_{role}.csv", None)
    return table


def true_history_settings(settings: dict, delta: float | None, history: str) -> list[HistorySpec]:
    config = settings["true_history"]
    margin, model = config["margin"], config["model"]
    continuity = [history_spec(weight, margin=margin, delta=delta, history=history) for weight in config["continuity"]]
    graph = [history_spec(0.0, weight, model, margin, delta, history) for weight in config["graph"]]
    return continuity + graph


def true_history_checks(settings: dict, delta: float | None) -> list[HistorySpec]:
    config = settings["true_history"]
    margin, model = config["margin"], config["model"]
    return [history_spec(TINY_WEIGHT, margin=margin, delta=delta, history=TRUE),
            history_spec(0.0, TINY_WEIGHT, model, margin, delta, TRUE)]


def true_history_pairs(settings: dict, delta: float | None) -> list[tuple[str, str, str]]:
    diart = history_spec(0.0, delta=delta).name
    pairs = []
    for predicted, true in zip(true_history_settings(settings, delta, PREDICTED),
                               true_history_settings(settings, delta, TRUE)):
        pairs.append((f"{true.name} vs {predicted.name}", predicted.name, true.name))
        pairs.append((f"{true.name} vs diart", diart, true.name))
    return pairs


def run_true_history(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
                     limit: int | None) -> pd.DataFrame:
    fair = read_selection(experiment, FAIR_SELECTION_FILE)
    if "delta" not in fair:
        raise SystemExit("the tuned threshold is not selected yet; run the fairness stage first")
    datasets = experiment.datasets(role)
    deltas = [None, fair["delta"]]
    systems = [spec for delta in deltas for history in (PREDICTED, TRUE)
               for spec in true_history_settings(settings, delta, history)]
    diarts = [history_spec(0.0, delta=delta) for delta in deltas]
    checks = [spec for delta in deltas for spec in true_history_checks(settings, delta)]
    run_tasks(tasks_for(diarts + systems + checks, role, datasets, limit, paths), workers)
    for delta in deltas:
        reference = None if delta is None else history_spec(0.0, delta=delta).name
        for spec in true_history_checks(settings, delta):
            assert_same_outputs(experiment, paths, role, datasets, limit, spec.name, reference)
    table = pd.DataFrame([spec_row(experiment, spec, role, datasets, limit) for spec in diarts + systems])
    save_table(experiment, table, "true_history.csv", limit)
    if limit is None:
        store = {}
        rows = [row for delta in deltas for label, reference, candidate in true_history_pairs(settings, delta)
                for row in bootstrap_rows(experiment, role, label, reference, candidate, store)]
        save_table(experiment, pd.DataFrame(rows), "true_history_bootstrap.csv", None)
    return table


def error_systems(selection: dict, fair: dict) -> list[tuple[str, object]]:
    delta = fair["delta"]
    return [("diart", history_spec(0.0)),
            ("1B", history_spec(selection["continuity"], margin=selection["margin"])),
            ("oracle new speaker", OracleNewSpec()),
            ("tuned diart", history_spec(0.0, delta=delta)),
            ("tuned 1B", history_spec(fair["continuity"], margin=fair["margin"], delta=delta)),
            ("oracle new speaker, tuned", OracleNewSpec(delta)),
            ("oracle assignment", None)]


def system_name(spec) -> str:
    return ORACLE_NAME if spec is None else spec.name


def system_outputs(experiment: Experiment, name: str, role: str, datasets: list[str],
                   limit: int | None) -> list[tuple]:
    outputs = []
    for dataset in datasets:
        items = load_split(experiment, role, dataset, limit)
        folder = system_dir(experiment, name, role, dataset)
        assert_complete(items, folder)
        outputs += [(item, folder / "rttm") for item in items]
    return outputs


def run_error_types(experiment: Experiment, paths: Paths, role: str, workers: int, limit: int | None) -> pd.DataFrame:
    selection, fair = read_selections(experiment)
    datasets = experiment.datasets(role)
    systems = error_systems(selection, fair)
    specs = list(dict.fromkeys(spec for _, spec in systems))
    run_tasks(tasks_for(specs, role, datasets, limit, paths), workers)
    rows = []
    for label, spec in systems:
        name = system_name(spec)
        outputs = system_outputs(experiment, name, role, datasets, limit)
        breakdown = system_breakdown(outputs, experiment.scoring, label)
        scores = pooled_scores(experiment, name, role, datasets, limit)
        rows.append({"system": label, "name": name, "der": scores["der"], **breakdown,
                     "speaker_count_error": scores["speaker_count_error"]})
    table = pd.DataFrame(rows)
    save_table(experiment, table, f"error_types_{role}.csv", limit)
    return table


def memory_specs(settings: dict, weights: list[float], margins: list[float], delta: float | None,
                 mode: str) -> list[HistorySpec]:
    return [history_spec(weight, margin=margin, delta=delta, memory=mode) for margin in margins for weight in weights]


def comparison_rows(experiment: Experiment, settings: dict, deltas: list, role: str, datasets: list[str],
                    limit: int | None) -> list[dict]:
    margin, rows = settings["true_history"]["margin"], []
    for delta in deltas:
        for weight in settings["true_history"]["continuity"]:
            versions = {mode: history_spec(weight, margin=margin, delta=delta, memory=mode)
                        for mode in [PREVIOUS] + settings["memory"]["modes"]}
            versions[TRUE] = history_spec(weight, margin=margin, delta=delta, history=TRUE)
            der = {key: pooled_scores(experiment, spec.name, role, datasets, limit)["der"] for key, spec in versions.items()}
            row = {"continuity": weight, "delta": delta, **{f"der_{key}": value for key, value in der.items()}}
            gap = der[PREVIOUS] - der[TRUE]
            for mode in settings["memory"]["modes"]:
                row[f"gap_closed_{mode}"] = 100 * (der[PREVIOUS] - der[mode]) / gap if gap > 0 else float("nan")
            rows.append(row)
    return rows


def run_memory(experiment: Experiment, paths: Paths, settings: dict, role: str, workers: int,
               limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    fair = read_selection(experiment, FAIR_SELECTION_FILE)
    if "delta" not in fair:
        raise SystemExit("the tuned threshold is not selected yet; run the fairness stage first")
    datasets = experiment.datasets(role)
    deltas, tuned, modes = [None, fair["delta"]], fair["delta"], settings["memory"]["modes"]
    margin, weights = settings["true_history"]["margin"], settings["true_history"]["continuity"]
    comparison = [spec for delta in deltas for mode in [PREVIOUS] + modes
                  for spec in memory_specs(settings, weights, [margin], delta, mode)]
    comparison += [history_spec(w, margin=margin, delta=d, history=TRUE) for d in deltas for w in weights]
    positive = [w for w in settings["continuity_grid"] if w > 0]
    grid = {mode: memory_specs(settings, positive, settings["margin_grid"], tuned, mode) for mode in modes}
    checks = {delta: [history_spec(TINY_WEIGHT, margin=max(settings["margin_grid"]), delta=delta, memory=mode)
                      for mode in modes] for delta in deltas}
    diarts = [history_spec(0.0, delta=delta) for delta in deltas]
    everything = diarts + comparison + [s for specs in grid.values() for s in specs] + \
        [s for specs in checks.values() for s in specs]
    run_tasks(tasks_for(list(dict.fromkeys(everything)), role, datasets, limit, paths), workers)
    for delta, specs in checks.items():
        reference = None if delta is None else history_spec(0.0, delta=delta).name
        for spec in specs:
            assert_same_outputs(experiment, paths, role, datasets, limit, spec.name, reference)
    comparison_table = pd.DataFrame(comparison_rows(experiment, settings, deltas, role, datasets, limit))
    tuned_diart = history_spec(0.0, delta=tuned)
    rows = [spec_row(experiment, spec, role, datasets, limit) for spec in [tuned_diart] + sum(grid.values(), [])]
    grid_table = pd.DataFrame(rows).assign(memory=[PREVIOUS] + [s.memory for s in sum(grid.values(), [])])
    diart_error = float(grid_table.iloc[0]["speaker_count_error"])
    grid_table = mark_eligible(grid_table, diart_error + settings["max_extra_speaker_error"])
    save_table(experiment, comparison_table, "memory_comparison.csv", limit)
    save_table(experiment, grid_table, "memory_grid.csv", limit)
    if limit is None:
        save_table(experiment, memory_bootstrap(experiment, role, grid_table, tuned_diart.name), "memory_bootstrap.csv", None)
    return comparison_table, grid_table


def memory_bootstrap(experiment: Experiment, role: str, grid_table: pd.DataFrame, reference: str) -> pd.DataFrame:
    store, rows = {}, []
    for mode, part in grid_table[grid_table["continuity"] > 0].groupby("memory"):
        eligible = part[part["eligible"]]
        if len(eligible):
            best = best_row(eligible)["system"]
            rows += bootstrap_rows(experiment, role, f"{best} vs tuned diart", reference, best, store)
    return pd.DataFrame(rows)
