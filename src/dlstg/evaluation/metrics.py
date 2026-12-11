import os
from pathlib import Path

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


def load_rttm(path: Path, uri: str) -> Annotation:
    annotation = Annotation(uri=uri)
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            continue
        start, duration = float(fields[3]), float(fields[4])
        annotation[Segment(start, start + duration)] = fields[7]
    return annotation


def write_rttm(annotation: Annotation, uri: str, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    annotation = annotation.rename_labels(generator="string")
    lines = [
        f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> {label} <NA> <NA>\n"
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(lines))
    os.replace(temporary, path)


def load_uem(path: Path, uri: str) -> Timeline:
    fields = Path(path).read_text().split()
    return Timeline([Segment(float(fields[2]), float(fields[3]))], uri=uri)


def overlap_region(reference: Annotation, uem: Timeline) -> Timeline:
    return reference.get_overlap().crop(uem, mode="intersection")


def full_region(reference: Annotation, hypothesis: Annotation) -> Timeline:
    extent = (reference.get_timeline() | hypothesis.get_timeline()).extent()
    return Timeline([extent], uri=reference.uri)


def scoring_region(reference: Annotation, hypothesis: Annotation, uem: Timeline, use_uem: bool) -> Timeline:
    return uem if use_uem else full_region(reference, hypothesis)


class Scorer:
    def __init__(self, collar: float, skip_overlap: bool, use_uem: bool):
        self.der = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
        self.overlap_der = DiarizationErrorRate(collar=collar, skip_overlap=False)
        self.use_uem = use_uem
        self.count_errors = []

    def add(self, reference: Annotation, hypothesis: Annotation, uem: Timeline) -> float:
        region = scoring_region(reference, hypothesis, uem, self.use_uem)
        value = self.der(reference, hypothesis, uem=region)
        overlap = overlap_region(reference, region)
        if overlap:
            self.overlap_der(reference, hypothesis, uem=overlap)
        self.count_errors.append(abs(len(hypothesis.labels()) - len(reference.labels())))
        return value

    def summary(self) -> dict:
        components = self.der[:]
        total = max(components["total"], 1e-9)
        overlap_total = self.overlap_der[:]["total"]
        return {
            "files": len(self.count_errors),
            "der": 100 * abs(self.der),
            "false_alarm": 100 * components["false alarm"] / total,
            "missed": 100 * components["missed detection"] / total,
            "confusion": 100 * components["confusion"] / total,
            "overlap_der": 100 * abs(self.overlap_der) if overlap_total > 0 else float("nan"),
            "speaker_count_error": sum(self.count_errors) / max(len(self.count_errors), 1),
        }
