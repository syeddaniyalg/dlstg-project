from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Task:
    url: str
    target: Path
    extract_to: Path | None = None
    headers: dict = field(default_factory=dict)
    mirrors: tuple[str, ...] = ()
    postprocess: Callable[[Path], None] | None = None

    @property
    def urls(self) -> tuple[str, ...]:
        return (self.url, *self.mirrors)


def dataset_dir(root: Path, name: str) -> Path:
    return Path(root) / name


def hf_tree_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}?recursive=true"


def hf_file_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
