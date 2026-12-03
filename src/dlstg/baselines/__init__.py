from pathlib import Path

import yaml

from dlstg.baselines.base import BaselineSystem
from dlstg.experiment import Experiment
from dlstg.settings import CONFIGS_ROOT

KINDS = {
    "diart": ("dlstg.baselines.diart_system", "DiartSystem"),
    "pyannote": ("dlstg.baselines.pyannote_system", "PyannoteSystem"),
    "turn_spectral": ("dlstg.baselines.turn_spectral", "TurnSpectralSystem"),
    "lseend": ("dlstg.baselines.lseend_system", "LsEendSystem"),
}
DEFAULT_CONFIG = CONFIGS_ROOT / "baselines.yaml"
GROUP = "baselines"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def system_class(kind: str):
    from importlib import import_module

    module_name, class_name = KINDS[kind]
    return getattr(import_module(module_name), class_name)


def system_options(name: str, config: dict, experiment: Experiment) -> dict:
    options = dict(config["systems"][name])
    if options.pop("use_frontend", False):
        clashes = sorted(set(options) & set(experiment.frontend))
        if clashes:
            raise ValueError(f"{name} sets front-end keys that are fixed by the experiment: {', '.join(clashes)}")
        options.update(experiment.frontend)
    return options


def build_system(name: str, config: dict, experiment: Experiment) -> BaselineSystem:
    options = system_options(name, config, experiment)
    kind = options.pop("kind")
    return system_class(kind)(name, options)
