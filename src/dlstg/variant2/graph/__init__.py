from pathlib import Path

import yaml

from dlstg.settings import CONFIGS_ROOT

DEFAULT_SETTINGS = CONFIGS_ROOT / "variant2_graph.yaml"
GROUP = "variant2_graph"


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict:
    return yaml.safe_load(Path(path).read_text())
