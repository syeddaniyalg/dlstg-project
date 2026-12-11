from pathlib import Path

import yaml

from dlstg.settings import CONFIGS_ROOT, PROJECT_ROOT

DEFAULT_SETTINGS = CONFIGS_ROOT / "variant1b.yaml"


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict:
    return yaml.safe_load(Path(path).read_text())


def prior_root(settings: dict) -> Path:
    return PROJECT_ROOT / settings["prior"]["root"]


def prior_path(settings: dict, model: str) -> Path:
    models = settings["prior"]["models"]
    if model not in models:
        raise ValueError(f"unknown prior model {model}; choose from {', '.join(models)}")
    return prior_root(settings) / models[model]
