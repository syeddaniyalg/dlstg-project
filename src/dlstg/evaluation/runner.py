import json
import time
from pathlib import Path

from tqdm import tqdm

from dlstg.evaluation.data import EvalItem, total_hours
from dlstg.evaluation.metrics import Scorer, load_rttm, load_uem, write_rttm
from dlstg.experiment import Experiment, fingerprint


def output_dir(results_root: Path, group: str, system: str, role: str, dataset: str) -> Path:
    return Path(results_root) / group / system / role / dataset


def check_fingerprint(out_dir: Path, expected: dict) -> None:
    path = out_dir / "fingerprint.json"
    if path.exists():
        found = json.loads(path.read_text())
        if found != expected:
            raise ValueError(f"{out_dir} was produced under different settings: {found} != {expected}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=1))


def read_timings(path: Path) -> dict:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {r["uri"]: r for r in records}


def append_timing(path: Path, uri: str, seconds: float, duration: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        handle.write(json.dumps({"uri": uri, "seconds": seconds, "duration": duration}) + "\n")


def running_rtf(timings: dict) -> float:
    seconds = sum(t["seconds"] for t in timings.values())
    audio = sum(t["duration"] for t in timings.values())
    return seconds / audio if audio else float("nan")


def diarize_items(system, items: list[EvalItem], out_dir: Path, label: str) -> dict:
    timing_path = out_dir / "timings.jsonl"
    timings = read_timings(timing_path)
    progress = tqdm(items, desc=label, unit="file")
    for item in progress:
        rttm_path = out_dir / "rttm" / f"{item.uri}.rttm"
        if rttm_path.exists() and item.uri in timings:
            continue
        start = time.perf_counter()
        annotation = system.diarize_item(item)
        seconds = time.perf_counter() - start
        write_rttm(annotation, item.uri, rttm_path)
        append_timing(timing_path, item.uri, seconds, item.duration)
        timings[item.uri] = {"uri": item.uri, "seconds": seconds, "duration": item.duration}
        progress.set_postfix(rtf=f"{running_rtf(timings):.3f}", hours=f"{total_hours(items):.1f}")
    return timings


def assert_complete(items: list[EvalItem], out_dir: Path) -> None:
    timings = read_timings(out_dir / "timings.jsonl")
    missing = [item.uri for item in items
               if item.uri not in timings or not (out_dir / "rttm" / f"{item.uri}.rttm").exists()]
    if missing:
        raise RuntimeError(f"{out_dir} has no complete output for {len(missing)} recordings: {', '.join(missing)}")


def score_items(items: list[EvalItem], out_dir: Path, label: str, scoring: dict) -> dict:
    assert_complete(items, out_dir)
    scorer = Scorer(scoring["collar"], scoring["skip_overlap"], scoring["use_uem"])
    progress = tqdm(items, desc=f"score {label}", unit="file")
    for item in progress:
        hypothesis_path = out_dir / "rttm" / f"{item.uri}.rttm"
        reference = load_rttm(item.rttm, item.uri)
        hypothesis = load_rttm(hypothesis_path, item.uri)
        value = scorer.add(reference, hypothesis, load_uem(item.uem, item.uri))
        progress.set_postfix(file_der=f"{100 * value:.1f}")
    return scorer.summary()


def evaluate(system, items: list[EvalItem], experiment: Experiment, role: str, dataset: str,
             group: str) -> dict:
    out_dir = output_dir(experiment.results_root, group, system.name, role, dataset)
    stamp = fingerprint(experiment, role, dataset)
    check_fingerprint(out_dir, stamp)
    label = f"{system.name}/{role}/{dataset}"
    timings = diarize_items(system, items, out_dir, label)
    summary = score_items(items, out_dir, label, experiment.scoring)
    summary.update(system=system.name, role=role, dataset=dataset,
                   hours=total_hours(items), rtf=running_rtf(timings), **stamp)
    (out_dir / "scores.json").write_text(json.dumps(summary, indent=1))
    return summary
