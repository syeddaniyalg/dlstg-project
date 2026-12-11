import numpy as np
from diart.blocks.clustering import OnlineSpeakerClustering
from diart.mapping import MinimizationObjective, SpeakerMap, SpeakerMapBuilder
from pyannote.core import SlidingWindowFeature

from dlstg.variant1b.history import frame_times
from dlstg.variant1b.oracle import ReferenceActivity
from dlstg.variant1b.true_history import SpeakerMapping

INVALID = MinimizationObjective().invalid_value


class OracleNewClustering(OnlineSpeakerClustering):
    def __init__(self, tau_active: float, rho_update: float, delta_new: float, max_speakers: int,
                 reference: ReferenceActivity, timestamp_shift: float):
        super().__init__(tau_active, rho_update, delta_new, "cosine", max_speakers)
        self.reference = reference
        self.timestamp_shift = timestamp_shift
        self.mapping = SpeakerMapping(max_speakers, len(reference.labels))
        self.introduced = set()

    def truth(self, feature: SlidingWindowFeature) -> np.ndarray:
        return self.reference.at(frame_times(feature) + self.timestamp_shift).astype(float)

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        assigned = super().__call__(segmentation, embeddings)
        self.mapping.update(assigned.data, self.truth(assigned))
        return assigned

    def identify(self, segmentation: SlidingWindowFeature, embeddings) -> SpeakerMap:
        if self.centers is None:
            return super().identify(segmentation, embeddings)
        return self.identify_with_oracle(segmentation, embeddings.detach().cpu().numpy())

    def oracle_decisions(self, segmentation: SlidingWindowFeature, active: np.ndarray) -> tuple[dict, set]:
        overlap = segmentation.data.T @ self.truth(segmentation)
        known_people = set(self.mapping.assignment.values()) | self.introduced
        strongest_voice, known = {}, set()
        for voice in (int(v) for v in active):
            if overlap.shape[1] == 0 or overlap[voice].max() <= 0:
                continue
            person = int(np.argmax(overlap[voice]))
            if person in known_people:
                known.add(voice)
            elif person not in strongest_voice or overlap[voice, person] > overlap[strongest_voice[person], person]:
                strongest_voice[person] = voice
        return {voice: person for person, voice in strongest_voice.items()}, known

    def identify_with_oracle(self, segmentation: SlidingWindowFeature, embeddings: np.ndarray) -> SpeakerMap:
        data = segmentation.data
        active = np.where(np.max(data, axis=0) >= self.tau_active)[0]
        long_voices = np.where(np.mean(data, axis=0) >= self.rho_update)[0]
        active = np.intersect1d(active, np.where(~np.isnan(embeddings).any(axis=1))[0])
        inactive = np.array([spk for spk in range(data.shape[1]) if spk not in active])
        voice_map = SpeakerMapBuilder.dist(embeddings, self.centers, self.metric).unmap_speakers(
            inactive, self.inactive_centers)
        new_by_oracle, known_by_oracle = self.oracle_decisions(segmentation, active)
        matching_map = voice_map.unmap_speakers(sorted(new_by_oracle))
        distances = matching_map.mapping_matrix
        rejected = [src for src, tgt in zip(*matching_map.valid_assignments())
                    if distances[src, tgt] >= INVALID or
                    (int(src) not in known_by_oracle and distances[src, tgt] >= self.delta_new)]
        valid_map = matching_map.unmap_speakers(rejected)
        missed = [spk for spk in active if not valid_map.is_source_speaker_mapped(spk)]
        new_voices = []
        for spk in missed:
            may_be_new = int(spk) not in known_by_oracle
            if may_be_new and len(new_voices) < self.num_free_centers and spk in long_voices:
                new_voices.append(spk)
                continue
            preferences = [g for g in np.argsort(voice_map.mapping_matrix[spk, :]) if g in self.active_centers]
            _, taken = valid_map.valid_assignments()
            free = [g for g in preferences if g not in taken]
            if free:
                valid_map = valid_map.set_source_speaker(spk, free[0])
        to_update = [(ls, gs) for ls, gs in zip(*valid_map.valid_assignments())
                     if ls not in missed and ls in long_voices]
        self.update(to_update, embeddings)
        for spk in new_voices:
            valid_map = valid_map.set_source_speaker(spk, self.add_center(embeddings[spk]))
            if int(spk) in new_by_oracle:
                self.introduced.add(new_by_oracle[int(spk)])
        return valid_map
