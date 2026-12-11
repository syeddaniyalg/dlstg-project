import numpy as np
from diart.blocks.clustering import OnlineSpeakerClustering
from pyannote.core import SlidingWindowFeature
from scipy.optimize import linear_sum_assignment

from dlstg.variant1b.clustering import HistoryClustering
from dlstg.variant1b.history import aligned_previous, frame_times, newest_frames, recent_activity, scores_from_known
from dlstg.variant1b.oracle import ReferenceActivity


class SpeakerMapping:
    def __init__(self, num_speakers: int, num_reference: int):
        self.overlap = np.zeros((num_speakers, num_reference))
        self.assignment = {}

    def update(self, assigned: np.ndarray, truth: np.ndarray) -> None:
        self.overlap += assigned.T @ truth
        rows = np.flatnonzero(self.overlap.sum(axis=1) > 0)
        if len(rows) == 0:
            return
        picked_rows, picked_columns = linear_sum_assignment(self.overlap[rows], maximize=True)
        self.assignment = {int(rows[r]): int(c) for r, c in zip(picked_rows, picked_columns)
                           if self.overlap[rows[r], c] > 0}

    def translate(self, truth: np.ndarray, num_speakers: int) -> np.ndarray:
        known = np.zeros((truth.shape[0], num_speakers))
        for speaker, person in self.assignment.items():
            known[:, speaker] = truth[:, person]
        return known


class TrueHistoryClustering(HistoryClustering):
    def __init__(self, reference: ReferenceActivity, timestamp_shift: float, *args):
        super().__init__(*args)
        self.reference = reference
        self.timestamp_shift = timestamp_shift
        self.mapping = SpeakerMapping(self.max_speakers, len(reference.labels))

    def truth(self, feature: SlidingWindowFeature) -> np.ndarray:
        return self.reference.at(frame_times(feature) + self.timestamp_shift).astype(float)

    def raw_bonus(self, segmentation: SlidingWindowFeature) -> np.ndarray:
        bonus = np.zeros((segmentation.data.shape[1], self.max_speakers))
        if self.continuity_weight > 0 and self.previous is not None:
            covered, _ = aligned_previous(segmentation, self.previous)
            known = self.mapping.translate(self.truth(segmentation), self.max_speakers)
            bonus += self.continuity_weight * scores_from_known(segmentation.data, covered, known)
        if self.graph_weight > 0:
            now = recent_activity(segmentation, self.step, self.duration)
            bonus += self.graph_weight * np.outer(now, self.tracker.probabilities)
        return bonus

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        assigned = OnlineSpeakerClustering.__call__(self, segmentation, embeddings)
        self.previous = assigned
        newest = newest_frames(assigned.data.shape[0], self.step, self.duration)
        truth = self.truth(assigned)[-newest:]
        self.mapping.update(assigned.data[-newest:], truth)
        if self.tracker is not None:
            self.tracker.observe_activity(self.mapping.translate(truth, self.max_speakers).mean(axis=0))
        return assigned
