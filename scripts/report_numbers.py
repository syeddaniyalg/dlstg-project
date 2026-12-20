import argparse
import json
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import numpy as np
import pandas as pd

from dlstg.evaluation.bootstrap import paired_bootstrap, rates, system_components
from dlstg.evaluation.data import load_split
from dlstg.experiment import DEFAULT_EXPERIMENT, load_experiment

ROLE = "test"
POOLED_RUNS = {"pyannote 3.1": "baselines/pyannote", "Turn-to-Diarize style": "baselines/turn_spectral"}
LSEEND_RUN = "baselines/lseend"
GRAPH_RUNS = {"graph noturn, 1 s": "latency/graph_noturn_l1"}
LSEEND_DATASET = "ami"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute the report numbers that are not stored by the workflows: "
                                                 "pooled offline baselines and the controlled LS-EEND comparison.")
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--out", type=Path, default=Path("results/report"))
    return parser.parse_args()


def rttm_dir(experiment, run: str, dataset: str) -> Path:
    return experiment.results_root / run / ROLE / dataset / "rttm"


def read_scores(experiment, run: str, dataset: str) -> dict:
    return json.loads((experiment.results_root / run / ROLE / dataset / "scores.json").read_text())


def pooled_row(experiment, name: str, run: str) -> dict:
    datasets = experiment.datasets(ROLE)
    parts = [system_components(load_split(experiment, ROLE, d, None), rttm_dir(experiment, run, d),
                               experiment.scoring, f"{name} {d}") for d in datasets]
    der, confusion = rates(np.concatenate(parts).sum(axis=0))
    scores = [read_scores(experiment, run, d) for d in datasets]
    files = sum(s["files"] for s in scores)
    hours = sum(s["hours"] for s in scores)
    return {"system": name, "files": files, "der": float(der), "confusion": float(confusion),
            "speaker_count_error": sum(s["files"] * s["speaker_count_error"] for s in scores) / files,
            "rtf": sum(s["hours"] * s["rtf"] for s in scores) / hours}


def lseend_rows(experiment) -> list[dict]:
    items = load_split(experiment, ROLE, LSEEND_DATASET, None)
    reference = system_components(items, rttm_dir(experiment, LSEEND_RUN, LSEEND_DATASET), experiment.scoring,
                                  "LS-EEND")
    rows = []
    for name, run in GRAPH_RUNS.items():
        candidate = system_components(items, rttm_dir(experiment, run, LSEEND_DATASET), experiment.scoring, name)
        result = paired_bootstrap(reference, candidate, np.zeros(len(items)))
        rows.append({"comparison": f"{name} vs LS-EEND", "dataset": LSEEND_DATASET, **result})
    return rows


def main() -> None:
    args = parse_args()
    seed_everything()
    experiment = load_experiment(args.experiment)
    args.out.mkdir(parents=True, exist_ok=True)
    pooled = pd.DataFrame([pooled_row(experiment, name, run) for name, run in POOLED_RUNS.items()])
    pooled.to_csv(args.out / "offline_pooled_test.csv", index=False)
    comparison = pd.DataFrame(lseend_rows(experiment))
    comparison.to_csv(args.out / "lseend_bootstrap_test.csv", index=False)
    print(pooled.round(2).to_string(index=False))
    print(comparison[["comparison", "der_reference", "der_candidate", "der_difference", "der_ci_low",
                      "der_ci_high"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
