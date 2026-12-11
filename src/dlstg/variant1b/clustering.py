from collections import deque

import numpy as np
from diart.blocks.clustering import OnlineSpeakerClustering
from diart.mapping import MinimizationObjective, SpeakerMap, SpeakerMapBuilder
from pyannote.core import SlidingWindowFeature

from dlstg.variant1b.history import PriorTracker, decision_confidence, memory_continuity, recent_activity

INVALID = MinimizationObjective().invalid_value
PREVIOUS, CONSENSUS, WEIGHTED = "previous", "consensus", "weighted"
MEMORY_MODES = (PREVIOUS, CONSENSUS, WEIGHTED)


def memory_size(mode: str, step: float, duration: float) -> int:
    return 1 if mode == PREVIOUS else int(round(duration / step)) - 1


class HistoryClustering(OnlineSpeakerClustering):
    def __init__(self, tau_active: float, rho_update: float, delta_new: float, max_speakers: int,
                 continuity_weight: float, graph_weight: float, voice_margin: float | None,
                 tracker: PriorTracker | None, step: float, duration: float,
                 memory_mode: str = PREVIOUS, confidence_scale: float | None = None):
        super().__init__(tau_active, rho_update, delta_new, "cosine", max_speakers)
        if graph_weight > 0 and tracker is None:
            raise ValueError("a graph weight above 0 needs a prior tracker")
        self.continuity_weight, self.graph_weight = continuity_weight, graph_weight
        if self.uses_history() and voice_margin is None:
            raise ValueError("history weights above 0 need a voice margin")
        if memory_mode not in MEMORY_MODES:
            raise ValueError(f"memory mode must be one of {MEMORY_MODES}")
        if memory_mode == WEIGHTED and not confidence_scale:
            raise ValueError("weighted memory needs a confidence scale")
        self.voice_margin = voice_margin
        self.tracker = tracker
        self.step, self.duration = step, duration
        self.memory_mode, self.confidence_scale = memory_mode, confidence_scale
        self.memory = deque(maxlen=memory_size(memory_mode, step, duration))
        self.last_confidence = np.ones(max_speakers)
        self.previous = None

    def uses_history(self) -> bool:
        return self.continuity_weight > 0 or self.graph_weight > 0

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        self.last_confidence = np.ones(self.max_speakers)
        assigned = super().__call__(segmentation, embeddings)
        self.previous = assigned
        self.memory.append((assigned, self.last_confidence))
        if self.tracker is not None:
            self.tracker.observe(assigned)
        return assigned

    def identify(self, segmentation: SlidingWindowFeature, embeddings) -> SpeakerMap:
        if self.centers is None or not self.uses_history():
            return super().identify(segmentation, embeddings)
        return self.identify_with_history(segmentation, embeddings.detach().cpu().numpy())

    def raw_bonus(self, segmentation: SlidingWindowFeature) -> np.ndarray:
        bonus = self.continuity_weight * memory_continuity(segmentation, list(self.memory), self.max_speakers)
        if self.graph_weight > 0:
            now = recent_activity(segmentation, self.step, self.duration)
            bonus = bonus + self.graph_weight * np.outer(now, self.tracker.probabilities)
        return bonus

    def bonus_allowed(self, distances: np.ndarray) -> np.ndarray:
        below = distances < self.delta_new
        best = np.min(np.where(below, distances, np.inf), axis=1)
        return below & (distances <= best[:, None] + self.voice_margin)

    def history_bonus(self, segmentation: SlidingWindowFeature, distances: np.ndarray) -> np.ndarray:
        return np.where(self.bonus_allowed(distances), self.raw_bonus(segmentation), 0.0)

    def voice_map(self, segmentation: SlidingWindowFeature, embeddings: np.ndarray,
                  active: np.ndarray) -> SpeakerMap:
        inactive = np.array([spk for spk in range(segmentation.data.shape[1]) if spk not in active])
        return SpeakerMapBuilder.dist(embeddings, self.centers, self.metric).unmap_speakers(
            inactive, self.inactive_centers)

    def match(self, segmentation: SlidingWindowFeature, voice_map: SpeakerMap) -> SpeakerMap:
        distances = voice_map.mapping_matrix
        history_map = SpeakerMap(distances - self.history_bonus(segmentation, distances), MinimizationObjective())
        rejected = [src for src, tgt in zip(*history_map.valid_assignments()) if distances[src, tgt] >= self.delta_new]
        return history_map.unmap_speakers(rejected)

    def confirmed_pairs(self, voice_map: SpeakerMap) -> set:
        return {(int(src), int(tgt)) for src, tgt in zip(*voice_map.unmap_threshold(self.delta_new).valid_assignments())}

    def identify_with_history(self, segmentation: SlidingWindowFeature, embeddings: np.ndarray) -> SpeakerMap:
        data = segmentation.data
        active = np.where(np.max(data, axis=0) >= self.tau_active)[0]
        long_voices = np.where(np.mean(data, axis=0) >= self.rho_update)[0]
        active = np.intersect1d(active, np.where(~np.isnan(embeddings).any(axis=1))[0])
        voice_map = self.voice_map(segmentation, embeddings, active)
        valid_map = self.match(segmentation, voice_map)
        missed = [spk for spk in active if not valid_map.is_source_speaker_mapped(spk)]
        new_voices = []
        for spk in missed:
            if len(new_voices) < self.num_free_centers and spk in long_voices:
                new_voices.append(spk)
                continue
            preferences = [g for g in np.argsort(voice_map.mapping_matrix[spk, :]) if g in self.active_centers]
            _, taken = valid_map.valid_assignments()
            free = [g for g in preferences if g not in taken]
            if free:
                valid_map = valid_map.set_source_speaker(spk, free[0])
        confirmed = self.confirmed_pairs(voice_map)
        to_update = [(ls, gs) for ls, gs in zip(*valid_map.valid_assignments())
                     if ls not in missed and ls in long_voices and (int(ls), int(gs)) in confirmed]
        self.update(to_update, embeddings)
        for spk in new_voices:
            valid_map = valid_map.set_source_speaker(spk, self.add_center(embeddings[spk]))
        if self.memory_mode == WEIGHTED:
            self.last_confidence = decision_confidence(voice_map.mapping_matrix, valid_map.valid_assignments(),
                                                       self.confidence_scale, self.max_speakers, INVALID)
        return valid_map
