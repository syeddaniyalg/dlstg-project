from pathlib import Path

from pyannote.core import Annotation, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from pyannote.metrics.matcher import MATCH_CONFUSION, LabelMatcher
from tqdm import tqdm

from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm, load_uem, scoring_region

KINDS = ("merge", "split", "swap")
COUNTS = ("missing_people", "extra_labels")


def confusion_kind(reference_label, hypothesis_label, mapped_people: set) -> str:
    if reference_label not in mapped_people:
        return "merge"
    if hypothesis_label not in mapped_people:
        return "split"
    return "swap"


def confusion_breakdown(reference: Annotation, hypothesis: Annotation, uem: Timeline, scoring: dict) -> dict:
    metric = DiarizationErrorRate(collar=scoring["collar"], skip_overlap=scoring["skip_overlap"])
    region = scoring_region(reference, hypothesis, uem, scoring["use_uem"])
    cropped_reference, cropped_hypothesis, cropped_uem = metric.uemify(
        reference, hypothesis, uem=region, collar=metric.collar, skip_overlap=metric.skip_overlap, returns_uem=True)
    people = cropped_reference.rename_labels(generator="string")
    labels = cropped_hypothesis.rename_labels(generator="int")
    mapping = metric.optimal_mapping(people, labels)
    mapped = labels.rename_labels(mapping=mapping)
    mapped_people = set(mapping.values())
    people, mapped, timeline = metric.uemify(people, mapped, uem=cropped_uem, collar=0.0, skip_overlap=False,
                                             returns_timeline=True)
    seconds = dict.fromkeys(KINDS, 0.0)
    matcher = LabelMatcher()
    for segment in timeline:
        _, details = matcher(people.get_labels(segment, unique=False), mapped.get_labels(segment, unique=False))
        for reference_label, hypothesis_label in details[MATCH_CONFUSION]:
            seconds[confusion_kind(reference_label, hypothesis_label, mapped_people)] += segment.duration
    return {**seconds,
            "missing_people": len(set(people.labels()) - mapped_people),
            "extra_labels": len(set(labels.labels()) - set(mapping))}


def file_breakdown(item: EvalItem, rttm_dir: Path, scoring: dict) -> dict:
    reference = load_rttm(item.rttm, item.uri)
    hypothesis = load_rttm(Path(rttm_dir) / f"{item.uri}.rttm", item.uri)
    uem = load_uem(item.uem, item.uri)
    metric = DiarizationErrorRate(collar=scoring["collar"], skip_overlap=scoring["skip_overlap"])
    detail = metric(reference, hypothesis, uem=scoring_region(reference, hypothesis, uem, scoring["use_uem"]),
                    detailed=True)
    return {**confusion_breakdown(reference, hypothesis, uem, scoring),
            "confusion": detail["confusion"], "total": detail["total"]}


def system_breakdown(outputs: list[tuple[EvalItem, Path]], scoring: dict, label: str) -> dict:
    sums = dict.fromkeys(KINDS + COUNTS + ("confusion", "total"), 0.0)
    for item, rttm_dir in tqdm(outputs, desc=label, unit="file"):
        for key, value in file_breakdown(item, rttm_dir, scoring).items():
            sums[key] += value
    total = max(sums["total"], 1e-9)
    shares = {f"{kind}_rate": 100 * sums[kind] / total for kind in KINDS}
    return {"files": len(outputs), "confusion_rate": 100 * sums["confusion"] / total, **shares,
            "unexplained_rate": 100 * (sums["confusion"] - sum(sums[kind] for kind in KINDS)) / total,
            "missing_people": int(sums["missing_people"]), "extra_labels": int(sums["extra_labels"])}
