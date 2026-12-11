import numpy as np
from scipy.optimize import linear_sum_assignment

FORBIDDEN = 1e10
FLOOR = 1e-12


def option_costs(probabilities: np.ndarray, num_speakers: int) -> np.ndarray:
    voices = probabilities.shape[0]
    costs = np.full((voices, num_speakers + voices), FORBIDDEN)
    costs[:, :num_speakers] = -np.log(np.maximum(probabilities[:, :num_speakers], FLOOR))
    costs[np.arange(voices), num_speakers + np.arange(voices)] = -np.log(np.maximum(probabilities[:, -1], FLOOR))
    return costs


def joint_choice(probabilities: np.ndarray) -> list[int | None]:
    num_speakers = probabilities.shape[1] - 1
    rows, columns = linear_sum_assignment(option_costs(probabilities, num_speakers))
    choice = [None] * probabilities.shape[0]
    for row, column in zip(rows, columns):
        choice[row] = int(column) if column < num_speakers else None
    return choice
