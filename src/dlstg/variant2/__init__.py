from pathlib import Path

import yaml

from dlstg.settings import CONFIGS_ROOT

DEFAULT_SETTINGS = CONFIGS_ROOT / "variant2.yaml"
GROUP = "variant2b"


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict:
    return yaml.safe_load(Path(path).read_text())
