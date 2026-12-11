import argparse
from pathlib import Path

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import numpy as np
import pandas as pd
from tqdm import tqdm

from dlstg.evaluation.data import load_split
from dlstg.experiment import DEFAULT_EXPERIMENT, load_experiment
from dlstg.turntaking.graph import graph_sequence
from dlstg.turntaking.model import load_prior
from dlstg.turntaking.quality import average_precision, load_sequence
from dlstg.variant1b import DEFAULT_SETTINGS, load_settings, prior_path, prior_root

RULE = "keep talking (rule)"
TOLERANCE = 1e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check that the ported turn-taking graph and the saved prior "
                                                 "checkpoints reproduce the variant 1 results on the dev role.")
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    return parser.parse_args()


def dev_names(experiment) -> list[str]:
    return [f"{item.dataset}__{item.uri}" for dataset in experiment.datasets("dev")
            for item in load_split(experiment, "dev", dataset)]


def largest_feature_difference(root: Path, names: list[str], step: float) -> float:
    largest = 0.0
    for name in tqdm(names, desc="rebuild graph features", unit="rec"):
        rebuilt = graph_sequence(np.load(root / "activity" / f"{name}.npy"), step)
        stored = load_sequence(root / "graph" / f"{name}.npz")
        for new, old in zip(rebuilt, stored):
            if new.shape != old.shape:
                raise SystemExit(f"{name}: rebuilt features have shape {new.shape}, stored {old.shape}")
            largest = max(largest, float(np.abs(new.astype(float) - old.astype(float)).max(initial=0.0)))
    return largest


def precision_rows(settings: dict, sequences: list) -> list[dict]:
    rows = [{"Predictor": RULE, **average_precision(sequences)}]
    for model in tqdm(settings["prior"]["models"], desc="score checkpoints", unit="model"):
        prior = load_prior(prior_path(settings, model), model, settings["prior"]["hidden"])
        rows.append({"Predictor": f"graph model ({model})", **average_precision(sequences, prior)})
    return rows


def compare(found: pd.DataFrame, recorded: pd.DataFrame) -> pd.DataFrame:
    merged = found.merge(recorded, on="Predictor", suffixes=("", " recorded"))
    if len(merged) != len(found):
        raise SystemExit(f"recorded results lack some predictors: {sorted(set(found['Predictor']) - set(merged['Predictor']))}")
    for column in ("AP all", "AP changes"):
        merged[f"{column} diff"] = (merged[column] - merged[f"{column} recorded"]).abs()
    return merged


def main() -> None:
    args = parse_args()
    seed_everything()
    settings = load_settings(args.settings)
    experiment = load_experiment(args.experiment)
    root = prior_root(settings)
    names = dev_names(experiment)
    difference = largest_feature_difference(root, names, experiment.frontend["step"])
    print(f"largest difference between rebuilt and stored graph features: {difference:.2e}")
    sequences = [load_sequence(root / "graph" / f"{name}.npz") for name in names]
    found = pd.DataFrame(precision_rows(settings, sequences))
    table = compare(found, pd.read_csv(root / settings["prior"]["check"]))
    print(table.round(6).to_string(index=False))
    worst = float(table[["AP all diff", "AP changes diff"]].max().max())
    if difference > TOLERANCE or worst > TOLERANCE:
        raise SystemExit("the ported prior does not reproduce variant 1")
    print("the ported prior reproduces variant 1")


if __name__ == "__main__":
    main()
