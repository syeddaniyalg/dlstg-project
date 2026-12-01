from pathlib import Path

from dlstg.data.sources.base import Task, dataset_dir

NAME = "voxconverse"
SPLITS = ("dev", "test")
AUDIO_URL = "https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_{split}_wav.zip"
ANNOTATIONS_URL = "https://github.com/joonson/voxconverse/archive/refs/heads/master.zip"


def annotation_task(root: Path) -> Task:
    base = dataset_dir(root, NAME)
    return Task(ANNOTATIONS_URL, base / "archives" / "voxconverse-annotations.zip", base / "annotations")


def audio_task(root: Path, split: str) -> Task:
    base = dataset_dir(root, NAME)
    archive = base / "archives" / f"voxconverse_{split}_wav.zip"
    return Task(AUDIO_URL.format(split=split), archive, base / "audio" / split)


def plan(root: Path) -> list[Task]:
    return [annotation_task(root), *(audio_task(root, split) for split in SPLITS)]
