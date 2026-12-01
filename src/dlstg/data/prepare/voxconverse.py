from pathlib import Path

from dlstg.data.prepare.annotations import read_rttm
from dlstg.data.prepare.records import Item

NAME = "voxconverse"
SPLITS = ("dev", "test")
ANNOTATIONS = "annotations/voxconverse-master"


def item(raw_dir: Path, split: str, rttm: Path) -> Item:
    return Item(
        uri=rttm.stem,
        audio=raw_dir / "audio" / split / f"{rttm.stem}.wav",
        segments=read_rttm(rttm),
    )


def items(raw_root: Path, split: str) -> list[Item]:
    raw_dir = Path(raw_root) / NAME
    rttms = sorted((raw_dir / ANNOTATIONS / split).glob("*.rttm"))
    return [item(raw_dir, split, path) for path in rttms]
