import xml.etree.ElementTree as ElementTree
from pathlib import Path

from dlstg.data.prepare.annotations import Segment
from dlstg.data.prepare.records import Item
from dlstg.data.sources.icsi import SPLITS as MEETINGS

NAME = "icsi"
SPLITS = tuple(MEETINGS)
SEGMENTS_DIR = "annotations/ICSI/Segments"


def parse_segment(element: ElementTree.Element) -> Segment | None:
    start, end = element.get("starttime"), element.get("endtime")
    speaker = element.get("participant")
    if not start or not end or not speaker:
        return None
    return Segment(float(start), float(end), speaker)


def read_segments_file(path: Path) -> list[Segment]:
    root = ElementTree.parse(path).getroot()
    parsed = (parse_segment(e) for e in root.iter("segment"))
    return [s for s in parsed if s is not None]


def meeting_segments(raw_dir: Path, meeting: str) -> list[Segment]:
    files = sorted((raw_dir / SEGMENTS_DIR).glob(f"{meeting}.*.segs.xml"))
    return [segment for path in files for segment in read_segments_file(path)]


def item(raw_dir: Path, meeting: str) -> Item:
    return Item(
        uri=meeting,
        audio=raw_dir / "audio" / f"{meeting}.Mix-Headset.wav",
        segments=meeting_segments(raw_dir, meeting),
    )


def items(raw_root: Path, split: str) -> list[Item]:
    raw_dir = Path(raw_root) / NAME
    return [item(raw_dir, m) for m in MEETINGS[split]]
