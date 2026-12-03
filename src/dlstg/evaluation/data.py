import json
from dataclasses import dataclass
from pathlib import Path

from dlstg.experiment import Experiment

DEVICE_POLICIES = ("first", "all")


@dataclass(frozen=True)
class EvalItem:
    dataset: str
    uri: str
    group: str
    audio: Path
    rttm: Path
    uem: Path
    duration: float


def meeting_of(dataset: str, uri: str) -> str:
    if dataset == "notsofar":
        return "_".join(uri.split("_")[:2])
    return uri


def read_items(folder: Path, dataset: str) -> list[EvalItem]:
    lines = (folder / "manifest.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines if line]
    return [
        EvalItem(
            dataset=dataset,
            uri=r["uri"],
            group=meeting_of(dataset, r["uri"]),
            audio=folder / r["audio"],
            rttm=folder / r["rttm"],
            uem=folder / r["uem"],
            duration=r["duration"],
        )
        for r in records
    ]


def first_per_group(items: list[EvalItem]) -> list[EvalItem]:
    chosen = {}
    for item in sorted(items, key=lambda i: i.uri):
        chosen.setdefault(item.group, item)
    return sorted(chosen.values(), key=lambda i: i.uri)


def load_split(experiment: Experiment, role: str, dataset: str, limit: int | None = None) -> list[EvalItem]:
    if dataset not in experiment.datasets(role):
        raise ValueError(f"{dataset} is not part of the {role} role in the experiment config")
    policy = experiment.notsofar_devices
    if policy not in DEVICE_POLICIES:
        raise ValueError(f"notsofar_devices must be one of {DEVICE_POLICIES}")
    items = read_items(experiment.splits_root / role / dataset, dataset)
    if policy == "first":
        items = first_per_group(items)
    return items[:limit] if limit else items


def total_hours(items: list[EvalItem]) -> float:
    return sum(item.duration for item in items) / 3600
