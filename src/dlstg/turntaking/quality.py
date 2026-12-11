from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from dlstg.turntaking.graph import NODE_FEATURES
from dlstg.turntaking.model import TurnTakingPrior


def load_sequence(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["X"], data["E"], data["M"], data["Y"]


def persistence(sequence) -> np.ndarray:
    return sequence[0][:, :, NODE_FEATURES.index("last-step activity")]


def change_steps(Y: np.ndarray) -> np.ndarray:
    change = np.zeros(len(Y), bool)
    change[1:] = (Y[1:] != Y[:-1]).any(axis=1)
    return change


def average_precision(sequences: list, model: TurnTakingPrior | None = None) -> dict:
    ys, ps, yc, pc = [], [], [], []
    for sequence in sequences:
        X, E, M, Y = sequence
        p = model.scores(X, E, M) if model is not None else persistence(sequence)
        changed = M & change_steps(Y)[:, None]
        ys.append(Y[M])
        ps.append(p[M])
        yc.append(Y[changed])
        pc.append(p[changed])
    return {"AP all": average_precision_score(np.concatenate(ys), np.concatenate(ps)),
            "AP changes": average_precision_score(np.concatenate(yc), np.concatenate(pc))}
