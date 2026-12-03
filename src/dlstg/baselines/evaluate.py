from dlstg.baselines import GROUP, build_system
from dlstg.baselines.assets import ensure_hf_models, hf_token
from dlstg.evaluation.data import load_split
from dlstg.evaluation.runner import evaluate
from dlstg.experiment import Experiment, assert_disjoint


def prepare_system(name: str, config: dict, experiment: Experiment, token: str | None):
    system = build_system(name, config, experiment)
    ensure_hf_models(system.required_models(), token)
    system.prepare_assets(token)
    return system


def evaluate_system(system, experiment: Experiment, role: str, datasets: list[str],
                    limit: int | None = None) -> list[dict]:
    summaries = []
    for dataset in datasets:
        items = load_split(experiment, role, dataset, limit)
        summaries.append(evaluate(system, items, experiment, role, dataset, GROUP))
    return summaries


def run_baselines(config: dict, experiment: Experiment, systems: list[str], role: str = "test",
                  datasets: list[str] | None = None, limit: int | None = None) -> list[dict]:
    assert_disjoint(experiment)
    token = hf_token()
    datasets = datasets or experiment.datasets(role)
    summaries = []
    for name in systems:
        system = prepare_system(name, config, experiment, token)
        system.load(experiment.device, token)
        summaries.extend(evaluate_system(system, experiment, role, datasets, limit))
    return summaries
