import json
from pathlib import Path

from dlstg.data.prepare.annotations import Segment
from dlstg.data.prepare.records import Item

NAME = "notsofar"
SPLITS = ("test",)
SUBSET = "240825.1_eval_full_with_GT/MTG"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def utterance_segments(meeting_dir: Path) -> list[Segment]:
    utterances = read_json(meeting_dir / "gt_transcription.json")
    return [Segment(u["start_time"], u["end_time"], u["speaker_id"]) for u in utterances]


def single_channel_devices(meeting_dir: Path) -> list[dict]:
    devices = read_json(meeting_dir / "devices.json")
    return [d for d in devices if not d["is_mc"] and not d["is_close_talk"]]


def meeting_items(meeting_dir: Path) -> list[Item]:
    segments = utterance_segments(meeting_dir)
    items = []
    for device in single_channel_devices(meeting_dir):
        audio = meeting_dir / device["wav_file_names"]
        if audio.exists():
            uri = f"{meeting_dir.name}_{device['device_name']}"
            items.append(Item(uri=uri, audio=audio, segments=segments))
    return items


def items(raw_root: Path, split: str) -> list[Item]:
    subset_dir = Path(raw_root) / NAME / SUBSET
    meeting_dirs = sorted(p for p in subset_dir.iterdir() if p.is_dir())
    return [item for meeting_dir in meeting_dirs for item in meeting_items(meeting_dir)]
