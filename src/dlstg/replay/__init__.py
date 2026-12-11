from dlstg.baselines import system_options
from dlstg.experiment import Experiment
from dlstg.replay.cache import FrontendCache

GROUP = "variant1b"
FRONTEND_SYSTEM = "diart"
REPLAY_NAME = "diart_replay"


def diart_options(config: dict, experiment: Experiment) -> dict:
    options = system_options(FRONTEND_SYSTEM, config, experiment)
    options.pop("kind")
    return options


def frontend_cache(experiment: Experiment, options: dict, role: str | None = None) -> FrontendCache:
    return FrontendCache(experiment.cache_root / "frontend", options, role in experiment.compact_roles)
