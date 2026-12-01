from dataclasses import dataclass
from pathlib import Path

RTTM_LINE = "SPEAKER {uri} 1 {start:.3f} {duration:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
UEM_LINE = "{uri} 1 {start:.3f} {end:.3f}\n"


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def read_rttm(path: Path) -> list[Segment]:
    segments = []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) < 8 or fields[0] != "SPEAKER":
            continue
        start, duration = float(fields[3]), float(fields[4])
        segments.append(Segment(start, start + duration, fields[7]))
    return segments


def read_uem(path: Path) -> tuple[float, float]:
    fields = Path(path).read_text().split()
    return float(fields[2]), float(fields[3])


def clip(segment: Segment, length: float) -> Segment:
    return Segment(max(segment.start, 0.0), min(segment.end, length), segment.speaker)


def valid_segments(segments: list[Segment], length: float) -> list[Segment]:
    kept = [c for c in (clip(s, length) for s in segments) if c.duration > 0]
    return sorted(kept, key=lambda s: (s.start, s.end, s.speaker))


def write_rttm(path: Path, uri: str, segments: list[Segment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [RTTM_LINE.format(uri=uri, start=s.start, duration=s.duration, speaker=s.speaker) for s in segments]
    path.write_text("".join(lines))


def write_uem(path: Path, uri: str, region: tuple[float, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(UEM_LINE.format(uri=uri, start=region[0], end=region[1]))
