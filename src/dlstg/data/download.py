from pathlib import Path

import requests
from tqdm import tqdm

from dlstg.data.sources import REGISTRY
from dlstg.data.sources.base import Task
from dlstg.data.transfer import DownloadError, download_with_mirrors, extract_zip


def plan_dataset(name: str, root: Path) -> list[Task]:
    return REGISTRY[name].plan(Path(root))


def run_task(task: Task) -> None:
    download_with_mirrors(task.urls, task.target, task.headers)
    if task.extract_to is not None:
        extract_zip(task.target, task.extract_to)
    if task.postprocess is not None:
        task.postprocess(task.target)


def run_tasks(tasks: list[Task], label: str) -> list[Task]:
    failed = []
    for task in tqdm(tasks, desc=label, unit="file"):
        try:
            run_task(task)
        except DownloadError:
            failed.append(task)
    return failed


def recover(name: str, root: Path, failed: list[Task]) -> list[Task]:
    source = REGISTRY[name]
    if not failed or not hasattr(source, "recover"):
        return []
    try:
        tasks = source.recover(Path(root), failed)
    except requests.RequestException:
        return []
    return run_tasks(tasks, f"{name} fallback")


def download_dataset(name: str, root: Path) -> list[str]:
    failed = run_tasks(plan_dataset(name, root), name)
    failed_fallback = recover(name, root, failed)
    missing = [str(task.target) for task in failed if not is_complete(task)]
    return missing + [task.url for task in failed_fallback]


def is_complete(task: Task) -> bool:
    if task.extract_to is None:
        return task.target.exists()
    if (task.extract_to / ".extracted").exists():
        return True
    return task.extract_to.exists() and any(task.extract_to.iterdir())


def describe_plan(name: str, root: Path) -> list[str]:
    return [" | ".join(task.urls) + f" -> {task.target}" for task in plan_dataset(name, root)]
