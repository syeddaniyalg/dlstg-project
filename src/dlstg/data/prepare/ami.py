from pathlib import Path

from dlstg.data.prepare.annotations import read_rttm, read_uem
from dlstg.data.prepare.records import Item

NAME = "ami"
SPLITS = ("train", "dev", "test")
SETUP = "setup/AMI-diarization-setup-main"
REFERENCE = "only_words"


def meetings(raw_dir: Path, split: str) -> list[str]:
    text = (raw_dir / SETUP / "lists" / f"{split}.meetings.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip()]


def item(raw_dir: Path, split: str, meeting: str) -> Item:
    setup = raw_dir / SETUP
    return Item(
        uri=meeting,
        audio=raw_dir / "audio" / f"{meeting}.Mix-Headset.wav",
        segments=read_rttm(setup / REFERENCE / "rttms" / split / f"{meeting}.rttm"),
        uem=read_uem(setup / "uems" / split / f"{meeting}.uem"),
    )


def items(raw_root: Path, split: str) -> list[Item]:
    raw_dir = Path(raw_root) / NAME
    return [item(raw_dir, split, m) for m in meetings(raw_dir, split)]
