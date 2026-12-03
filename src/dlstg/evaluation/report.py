import json
from pathlib import Path

import pandas as pd

COLUMNS = [
    "system", "role", "dataset", "files", "hours", "der", "false_alarm", "missed",
    "confusion", "overlap_der", "speaker_count_error", "rtf", "experiment", "split", "seed",
]


def collect_scores(group_root: Path) -> pd.DataFrame:
    paths = sorted(Path(group_root).glob("*/*/*/scores.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    return pd.DataFrame(rows, columns=COLUMNS)


def der_table(scores: pd.DataFrame, role: str = "test") -> pd.DataFrame:
    part = scores[scores["role"] == role]
    return part.pivot_table(index="dataset", columns="system", values="der")


def assert_comparable(scores: pd.DataFrame) -> None:
    mixed = scores.groupby(["role", "dataset"])[["experiment", "split"]].nunique()
    conflicts = mixed[(mixed > 1).any(axis=1)]
    if len(conflicts):
        raise ValueError(f"scores come from different settings or splits:\n{conflicts}")
