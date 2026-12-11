import numpy as np
from pyannote.core import SlidingWindowFeature

from dlstg.turntaking.graph import GraphState
from dlstg.turntaking.model import TurnTakingPrior

MIN_EVIDENCE_FRAMES = 1.0


def frame_times(feature: SlidingWindowFeature) -> np.ndarray:
    window = feature.sliding_window
    return window.start + np.arange(feature.data.shape[0]) * window.step + window.duration / 2


def aligned_previous(current: SlidingWindowFeature, previous: SlidingWindowFeature) -> tuple[np.ndarray, np.ndarray]:
    window = previous.sliding_window
    index = np.floor((frame_times(current) - window.start) / window.step).astype(int)
    covered = (index >= 0) & (index < previous.data.shape[0])
    known = np.zeros((len(index), previous.data.shape[1]))
    known[covered] = previous.data[index[covered]]
    return covered, known


def scores_from_known(local: np.ndarray, covered: np.ndarray, known: np.ndarray) -> np.ndarray:
    activity = local[covered]
    weight = activity.sum(axis=0)
    agreement = activity.T @ known[covered]
    scores = agreement / np.maximum(weight, MIN_EVIDENCE_FRAMES)[:, None]
    scores[weight < MIN_EVIDENCE_FRAMES] = 0.0
    return scores


def continuity_scores(current: SlidingWindowFeature, previous: SlidingWindowFeature | None,
                      num_speakers: int) -> np.ndarray:
    if previous is None:
        return np.zeros((current.data.shape[1], num_speakers))
    covered, known = aligned_previous(current, previous)
    return scores_from_known(current.data, covered, known)


def memory_known(current: SlidingWindowFeature, memory: list) -> tuple[np.ndarray, np.ndarray]:
    total, count = None, np.zeros(current.data.shape[0])
    for output, confidence in memory:
        covered, known = aligned_previous(current, output)
        if total is None:
            total = np.zeros_like(known)
        total[covered] += known[covered] * confidence
        count[covered] += 1
    return count > 0, total / np.maximum(count, 1)[:, None]


def memory_continuity(current: SlidingWindowFeature, memory: list, num_speakers: int) -> np.ndarray:
    if not memory:
        return np.zeros((current.data.shape[1], num_speakers))
    covered, known = memory_known(current, memory)
    return scores_from_known(current.data, covered, known)


def decision_confidence(distances: np.ndarray, assignments: tuple, scale: float, num_speakers: int,
                        invalid: float) -> np.ndarray:
    confidence = np.ones(num_speakers)
    for local, speaker in zip(*assignments):
        chosen = distances[local, speaker]
        if not chosen < invalid:
            continue
        others = np.delete(distances[local], speaker)
        others = others[np.isfinite(others) & (others < invalid)]
        second = others.min() if others.size else np.inf
        confidence[speaker] = np.clip((second - chosen) / scale, 0.0, 1.0)
    return confidence


def newest_frames(num_frames: int, step: float, duration: float) -> int:
    return max(1, int(round(num_frames * step / duration)))


def recent_activity(feature: SlidingWindowFeature, step: float, duration: float) -> np.ndarray:
    data = feature.data
    return data[-newest_frames(data.shape[0], step, duration):].mean(axis=0)


class PriorTracker:
    def __init__(self, model: TurnTakingPrior, num_speakers: int, step: float, duration: float):
        self.model = model
        self.step, self.duration = step, duration
        self.graph = GraphState(num_speakers, step)
        self.hidden = None
        self.probabilities = np.zeros(num_speakers)

    def observe(self, assigned: SlidingWindowFeature) -> None:
        self.observe_activity(recent_activity(assigned, self.step, self.duration))

    def observe_activity(self, activity: np.ndarray) -> None:
        self.graph.update(activity)
        x, e, mask = self.graph.features()
        p, self.hidden = self.model.step(x, e, mask, self.hidden)
        self.probabilities = np.where(mask, p, 0.0)
