import math

import numpy as np
from diart.blocks.clustering import OnlineSpeakerClustering
from diart.mapping import MaximizationObjective, SpeakerMap
from pyannote.core import Annotation, SlidingWindowFeature

from dlstg.variant1b.history import frame_times

RESOLUTION = 0.01


class ReferenceActivity:
    def __init__(self, reference: Annotation, resolution: float = RESOLUTION):
        self.labels = sorted(reference.labels())
        self.resolution = resolution
        end = reference.get_timeline().extent().end if self.labels else 0.0
        self.matrix = np.zeros((math.ceil(end / resolution) + 1, len(self.labels)), bool)
        for segment, _, label in reference.itertracks(yield_label=True):
            first = int(math.floor(segment.start / resolution))
            last = int(math.ceil(segment.end / resolution))
            self.matrix[first:last, self.labels.index(label)] = True

    def at(self, times: np.ndarray) -> np.ndarray:
        index = np.floor(times / self.resolution).astype(int)
        inside = (index >= 0) & (index < len(self.matrix))
        active = np.zeros((len(times), len(self.labels)), bool)
        active[inside] = self.matrix[index[inside]]
        return active


class OracleClustering(OnlineSpeakerClustering):
    def __init__(self, tau_active: float, max_speakers: int, reference: ReferenceActivity, timestamp_shift: float):
        if len(reference.labels) > max_speakers:
            raise ValueError(f"the reference has {len(reference.labels)} speakers, more than {max_speakers}")
        super().__init__(tau_active, 0.0, 0.0, "cosine", max_speakers)
        self.reference = reference
        self.timestamp_shift = timestamp_shift

    def identify(self, segmentation: SlidingWindowFeature, embeddings) -> SpeakerMap:
        data = segmentation.data
        truth = self.reference.at(frame_times(segmentation) + self.timestamp_shift).astype(float)
        overlap = np.zeros((data.shape[1], self.max_speakers))
        overlap[:, :truth.shape[1]] = data.T @ truth
        active = np.max(data, axis=0) >= self.tau_active
        inactive = [spk for spk in range(data.shape[1]) if not active[spk]]
        unused = list(range(truth.shape[1], self.max_speakers))
        speaker_map = SpeakerMap(overlap, MaximizationObjective()).unmap_speakers(inactive, unused)
        return speaker_map.unmap_threshold(0.0)
