import json
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

from dlstg.data.prepare.annotations import Segment


@dataclass(frozen=True)
class Item:
    uri: str
    audio: Path
    segments: list[Segment]
    uem: tuple[float, float] | None = None


@dataclass(frozen=True)
class Recording:
    uri: str
    dataset: str
    split: str
    audio: str
    rttm: str
    uem: str
    duration: float
    sample_rate: int
    num_speakers: int
    num_segments: int


def audio_info(path: Path) -> tuple[float, int]:
    with wave.open(str(path)) as reader:
        rate = reader.getframerate()
        return reader.getnframes() / rate, rate


def relative(path: Path, data_root: Path) -> str:
    return Path(path).resolve().relative_to(Path(data_root).resolve()).as_posix()


def write_manifest(path: Path, recordings: list[Recording]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(r)) + "\n" for r in recordings]
    path.write_text("".join(lines))


def read_manifest(path: Path) -> list[Recording]:
    lines = Path(path).read_text().splitlines()
    return [Recording(**json.loads(line)) for line in lines if line]


def write_list(path: Path, uris: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{uri}\n" for uri in uris))
