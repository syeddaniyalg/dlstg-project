import os
from pathlib import Path

from dlstg.data.sources.base import Task, dataset_dir, hf_file_url, hf_tree_url
from dlstg.data.transfer import fetch_json_pages

NAME = "notsofar"
REPO = "microsoft/NOTSOFAR"
SUBSET = "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"
METADATA_FILES = ("devices.json", "gt_meeting_metadata.json", "gt_transcription.json")
DEVICE_PREFIX = "sc_"


def auth_headers() -> dict:
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def is_wanted(path: str) -> bool:
    parts = path.split("/")
    if parts[-1] in METADATA_FILES:
        return True
    return parts[-1].endswith(".wav") and parts[-2].startswith(DEVICE_PREFIX)


def remote_files(headers: dict) -> list[str]:
    entries = fetch_json_pages(hf_tree_url(REPO, SUBSET), headers)
    return [e["path"] for e in entries if e["type"] == "file" and is_wanted(e["path"])]


def plan(root: Path) -> list[Task]:
    base = dataset_dir(root, NAME)
    headers = auth_headers()
    prefix = SUBSET.rsplit("/", 2)[0] + "/"
    return [
        Task(hf_file_url(REPO, p), base / p.removeprefix(prefix), headers=headers)
        for p in remote_files(headers)
    ]
