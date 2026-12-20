from pathlib import Path

import yaml

from dlstg.settings import CONFIGS_ROOT, SEED

DEFAULT_SETTINGS = CONFIGS_ROOT / "variant2_graph.yaml"
GROUP = "variant2_graph"
DEFAULT_SAMPLES = "cache/variant2_graph/samples"


def results_group(settings: dict) -> str:
    return settings.get("group", GROUP)


def training_seed(settings: dict) -> int:
    return int(settings.get("seed", SEED))


def true_turn_taking(settings: dict) -> bool:
    return bool(settings.get("true_turn_taking", False))


def check_settings(settings: dict) -> None:
    if training_seed(settings) != SEED and results_group(settings) == GROUP:
        raise ValueError(f"seed {training_seed(settings)} needs its own results group, not {GROUP}")
    if training_seed(settings) != SEED and "expert_samples_root" not in settings:
        raise ValueError("a second seed must name expert_samples_root, so that collection 1 is reused")
    if true_turn_taking(settings) and results_group(settings) == GROUP:
        raise ValueError(f"true turn-taking needs its own results group, not {GROUP}")
    if true_turn_taking(settings) and "expert_samples_root" in settings:
        raise ValueError("true turn-taking records other graph features, so collection 1 cannot be reused")
    if true_turn_taking(settings) and Path(settings["samples_root"]) == Path(DEFAULT_SAMPLES):
        raise ValueError("true turn-taking needs its own samples_root")


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict:
    settings = yaml.safe_load(Path(path).read_text())
    check_settings(settings)
    return settings
