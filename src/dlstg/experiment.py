import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dlstg.settings import CONFIGS_ROOT, PROJECT_ROOT, SEED

DEFAULT_EXPERIMENT = CONFIGS_ROOT / "experiment.yaml"
REQUIRED_SECTIONS = ("audio", "splits", "frontend", "scoring", "runtime")
ROLES = ("train", "dev", "test")


@dataclass(frozen=True)
class Experiment:
    settings: dict

    @property
    def splits_root(self) -> Path:
        return PROJECT_ROOT / self.settings["splits"]["root"]

    @property
    def results_root(self) -> Path:
        return PROJECT_ROOT / self.settings["runtime"]["results_dir"]

    @property
    def cache_root(self) -> Path:
        return PROJECT_ROOT / self.settings["runtime"]["cache_dir"]

    @property
    def compact_roles(self) -> list[str]:
        return list(self.settings["runtime"].get("compact_cache_roles", []))

    @property
    def max_gpu_workers(self) -> int:
        return int(self.settings["runtime"]["max_gpu_workers"])

    @property
    def device(self) -> str:
        return self.settings["runtime"]["device"]

    @property
    def notsofar_devices(self) -> str:
        return self.settings["splits"]["notsofar_devices"]

    @property
    def frontend(self) -> dict:
        return dict(self.settings["frontend"])

    @property
    def scoring(self) -> dict:
        return dict(self.settings["scoring"])

    def roles(self) -> dict:
        return self.settings["splits"]["roles"]

    def datasets(self, role: str) -> list[str]:
        return list(self.roles()[role])

    def source_split(self, role: str, dataset: str) -> str:
        return self.roles()[role][dataset]


def validate(settings: dict) -> None:
    missing = [s for s in REQUIRED_SECTIONS if s not in settings]
    if missing:
        raise ValueError(f"experiment config is missing sections: {', '.join(missing)}")
    unknown = sorted(set(settings["splits"]["roles"]) - set(ROLES))
    if unknown:
        raise ValueError(f"unknown roles: {', '.join(unknown)}")


def load_experiment(path: Path = DEFAULT_EXPERIMENT) -> Experiment:
    settings = yaml.safe_load(Path(path).read_text())
    validate(settings)
    return Experiment(settings)


def role_uris(experiment: Experiment, role: str, dataset: str) -> set[str]:
    path = experiment.splits_root / role / dataset / "uris.txt"
    return set(path.read_text().split()) if path.exists() else set()


def shared_recordings(experiment: Experiment) -> dict:
    found = {}
    roles = list(experiment.roles())
    for i, first in enumerate(roles):
        for second in roles[i + 1:]:
            for dataset in set(experiment.datasets(first)) & set(experiment.datasets(second)):
                common = role_uris(experiment, first, dataset) & role_uris(experiment, second, dataset)
                if common:
                    found[(first, second, dataset)] = sorted(common)
    return found


def assert_disjoint(experiment: Experiment) -> None:
    found = shared_recordings(experiment)
    if found:
        details = "; ".join(f"{d} in {a} and {b}: {len(u)}" for (a, b, d), u in found.items())
        raise ValueError(f"recordings appear in more than one role: {details}")


def split_digest(experiment: Experiment, role: str, dataset: str) -> str:
    uris = experiment.splits_root / role / dataset / "uris.txt"
    content = uris.read_bytes() if uris.exists() else b""
    return hashlib.sha256(content).hexdigest()[:12]


def fingerprint(experiment: Experiment, role: str, dataset: str) -> dict:
    shared = {key: experiment.settings[key] for key in ("audio", "frontend", "scoring")}
    shared["notsofar_devices"] = experiment.notsofar_devices
    shared["seed"] = SEED
    digest = hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()[:12]
    return {"experiment": digest, "split": split_digest(experiment, role, dataset), "seed": SEED}
