from pathlib import Path

from dlstg.data.sources.base import Task, dataset_dir, hf_file_url, hf_tree_url
from dlstg.data.transfer import fetch_json_pages

NAME = "icsi"
MIRROR = "https://groups.inf.ed.ac.uk/ami"
AUDIO_URL = MIRROR + "/ICSIsignals/NXT/{meeting}.interaction.wav"
ANNOTATIONS_URL = MIRROR + "/ICSICorpusAnnotations/ICSI_core_NXT.zip"
HF_REPO = "aaronyee/icsi-meeting-corpus"
HF_AUDIO_PATH = "Signals/{meeting}/{meeting}.interaction.wav"
HF_ANNOTATIONS_PATH = "ICSI"

SPLITS = {
    "train": [
        "Bdb001", "Bed002", "Bed003", "Bed004", "Bed005", "Bed006", "Bed008", "Bed009",
        "Bed010", "Bed011", "Bed012", "Bed013", "Bed014", "Bed015", "Bed016", "Bed017",
        "Bmr001", "Bmr002", "Bmr003", "Bmr005", "Bmr006", "Bmr007", "Bmr008", "Bmr009",
        "Bmr010", "Bmr011", "Bmr012", "Bmr014", "Bmr015", "Bmr016", "Bmr019", "Bmr020",
        "Bmr022", "Bmr023", "Bmr024", "Bmr025", "Bmr026", "Bmr027", "Bmr028", "Bmr029",
        "Bmr030", "Bmr031", "Bns002", "Bns003", "Bro003", "Bro004", "Bro005", "Bro007",
        "Bro008", "Bro010", "Bro011", "Bro012", "Bro013", "Bro014", "Bro015", "Bro016",
        "Bro017", "Bro018", "Bro019", "Bro022", "Bro023", "Bro024", "Bro025", "Bro026",
        "Bro027", "Bro028", "Bsr001", "Btr001", "Btr002", "Buw001",
    ],
    "dev": ["Bmr021", "Bns001"],
    "test": ["Bmr013", "Bmr018", "Bro021"],
}


def meetings(split: str) -> list[str]:
    return list(SPLITS[split])


def annotation_task(root: Path) -> Task:
    base = dataset_dir(root, NAME)
    return Task(ANNOTATIONS_URL, base / "archives" / "ICSI_core_NXT.zip", base / "annotations")


def audio_task(root: Path, meeting: str) -> Task:
    target = dataset_dir(root, NAME) / "audio" / f"{meeting}.Mix-Headset.wav"
    mirror = hf_file_url(HF_REPO, HF_AUDIO_PATH.format(meeting=meeting))
    return Task(AUDIO_URL.format(meeting=meeting), target, mirrors=(mirror,))


def audio_tasks(root: Path) -> list[Task]:
    return [audio_task(root, m) for split in SPLITS for m in meetings(split)]


def plan(root: Path) -> list[Task]:
    return [annotation_task(root), *audio_tasks(root)]


def annotation_fallback(root: Path) -> list[Task]:
    out_dir = dataset_dir(root, NAME) / "annotations"
    entries = fetch_json_pages(hf_tree_url(HF_REPO, HF_ANNOTATIONS_PATH))
    paths = [e["path"] for e in entries if e["type"] == "file"]
    return [Task(hf_file_url(HF_REPO, p), out_dir / p) for p in paths]


def recover(root: Path, failed: list[Task]) -> list[Task]:
    if any(task.url == ANNOTATIONS_URL for task in failed):
        return annotation_fallback(root)
    return []
