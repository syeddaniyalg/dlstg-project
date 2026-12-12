from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from diart.blocks.clustering import OnlineSpeakerClustering
from diart.mapping import SpeakerMap, SpeakerMapBuilder
from pyannote.core import SlidingWindowFeature

from dlstg.variant1b.clustering import INVALID, WEIGHTED, memory_size
from dlstg.variant1b.history import decision_confidence, frame_times, memory_continuity, newest_frames
from dlstg.variant1b.oracle import ReferenceActivity
from dlstg.variant1b.systems import CONFIDENCE_SCALE
from dlstg.variant1b.true_history import SpeakerMapping
from dlstg.variant2.features import SpeakerState, new_features, pair_features
from dlstg.variant2.matching import joint_choice
from dlstg.variant2.model import Scorer

DIART, MODEL, ORACLE = "diart", "model", "oracle"
POLICIES = (DIART, MODEL, ORACLE)
NO_LABEL = -1


class SampleRecorder:
    def __init__(self, every: int):
        self.every = every
        self.pairs, self.news, self.targets = [], [], []

    def add(self, pair: np.ndarray, new: np.ndarray, targets: np.ndarray) -> None:
        for index in np.flatnonzero(targets != NO_LABEL):
            self.pairs.append(pair[index])
            self.news.append(new[index])
            self.targets.append(int(targets[index]))

    def arrays(self) -> dict:
        width = max(len(pair) for pair in self.pairs)
        padded = np.zeros((len(self.pairs), width, self.pairs[0].shape[1]), np.float16)
        counts = np.array([len(pair) for pair in self.pairs], np.int16)
        for row, pair in enumerate(self.pairs):
            padded[row, :len(pair)] = pair
        targets = np.array([width if t == len(p) else t for t, p in zip(self.targets, self.pairs)], np.int16)
        return {"pair": padded, "count": counts, "new": np.array(self.news, np.float16), "target": targets}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays() if self.pairs else {"pair": np.zeros((0, 1, 7), np.float16)}
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


@dataclass
class DecisionView:
    voices: np.ndarray
    long_voices: np.ndarray
    voice_map: SpeakerMap
    speakers: list[int]
    distances: np.ndarray
    pair: np.ndarray
    new: np.ndarray
    people: np.ndarray
    targets: np.ndarray


class LearnedClustering(OnlineSpeakerClustering):
    def __init__(self, tau_active: float, rho_update: float, delta_new: float, max_speakers: int, step: float,
                 duration: float, policy: str, scorer: Scorer | None = None, reference: ReferenceActivity | None = None,
                 timestamp_shift: float = 0.0, recorder: SampleRecorder | None = None, new_offset: float = 0.0):
        super().__init__(tau_active, rho_update, delta_new, "cosine", max_speakers)
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if policy == MODEL and scorer is None:
            raise ValueError("the model policy needs a scorer")
        if (policy == ORACLE or recorder is not None) and reference is None:
            raise ValueError("the oracle policy and sample recording need the reference")
        self.policy, self.scorer, self.recorder = policy, scorer, recorder
        self.reference, self.timestamp_shift = reference, timestamp_shift
        self.step, self.duration, self.new_offset = step, duration, new_offset
        self.state = SpeakerState(max_speakers, step)
        self.memory = deque(maxlen=memory_size(WEIGHTED, step, duration))
        self.mapping = SpeakerMapping(max_speakers, len(reference.labels)) if reference is not None else None
        self.introduced = set()
        self.calls = 0
        self.updated, self.confidence = [], np.ones(max_speakers)

    def truth(self, feature: SlidingWindowFeature) -> np.ndarray:
        return self.reference.at(frame_times(feature) + self.timestamp_shift).astype(float)

    def forget(self, center: int) -> None:
        self.state.forget(center)

    def update(self, assignments, embeddings: np.ndarray) -> None:
        assignments = list(assignments)
        self.updated += [int(speaker) for _, speaker in assignments]
        super().update(assignments, embeddings)

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        self.updated, self.confidence = [], np.ones(self.max_speakers)
        assigned = super().__call__(segmentation, embeddings)
        newest = newest_frames(assigned.data.shape[0], self.step, self.duration)
        self.memory.append((assigned, self.confidence))
        self.state.observe(assigned.data[-newest:].mean(axis=0), self.updated)
        if self.mapping is not None:
            self.mapping.update(assigned.data, self.truth(assigned))
        self.calls += 1
        return assigned

    def identify(self, segmentation: SlidingWindowFeature, embeddings) -> SpeakerMap:
        if self.centers is None:
            return super().identify(segmentation, embeddings)
        view = self.decision_view(segmentation, embeddings.detach().cpu().numpy())
        if self.recorder is not None and view is not None and self.calls % self.recorder.every == 0:
            self.record(view)
        before = set(self.active_centers)
        if self.policy == DIART or view is None:
            speaker_map = super().identify(segmentation, embeddings)
        else:
            speaker_map = self.apply_choice(view, self.option_probabilities(view), embeddings.detach().cpu().numpy(),
                                            segmentation.data.shape[1])
        if view is not None:
            self.confidence = decision_confidence(view.voice_map.mapping_matrix, speaker_map.valid_assignments(),
                                                  CONFIDENCE_SCALE, self.max_speakers, INVALID)
            self.note_introduced(view, speaker_map, before)
        return speaker_map

    def record(self, view: DecisionView) -> None:
        self.recorder.add(view.pair, view.new, view.targets)

    def decision_view(self, segmentation: SlidingWindowFeature, embeddings: np.ndarray) -> DecisionView | None:
        data = segmentation.data
        voices = np.where(np.max(data, axis=0) >= self.tau_active)[0]
        long_voices = np.where(np.mean(data, axis=0) >= self.rho_update)[0]
        voices = np.intersect1d(voices, np.where(~np.isnan(embeddings).any(axis=1))[0])
        speakers = sorted(self.active_centers)
        if len(voices) == 0 or len(speakers) == 0:
            return None
        inactive = np.array([spk for spk in range(data.shape[1]) if spk not in voices])
        voice_map = SpeakerMapBuilder.dist(embeddings, self.centers, self.metric).unmap_speakers(
            inactive, self.inactive_centers)
        distances = voice_map.mapping_matrix[np.ix_(voices, speakers)]
        continuity = memory_continuity(segmentation, list(self.memory), self.max_speakers)[np.ix_(voices, speakers)]
        newest = newest_frames(data.shape[0], self.step, self.duration)
        pair = pair_features(distances, continuity, self.state.features()[speakers])
        new = new_features(distances, continuity, data, voices, newest)
        people, targets = self.labels(segmentation, voices, speakers)
        return DecisionView(voices, long_voices, voice_map, speakers, distances, pair, new, people, targets)

    def labels(self, segmentation: SlidingWindowFeature, voices: np.ndarray, speakers: list[int]):
        people = np.full(len(voices), NO_LABEL)
        targets = np.full(len(voices), NO_LABEL)
        if self.reference is None or len(self.reference.labels) == 0:
            return people, targets
        overlap = segmentation.data[:, voices].T @ self.truth(segmentation)
        owner = {person: speaker for speaker, person in self.mapping.assignment.items()}
        for index in range(len(voices)):
            if overlap[index].max() <= 0:
                continue
            person = int(np.argmax(overlap[index]))
            people[index] = person
            if person in owner and owner[person] in speakers:
                targets[index] = speakers.index(owner[person])
            elif person not in owner and person not in self.introduced:
                targets[index] = len(speakers)
        return people, targets

    def option_probabilities(self, view: DecisionView) -> np.ndarray:
        if self.policy == MODEL:
            return self.scorer.probabilities(view.pair, view.new, self.new_offset)
        options = len(view.speakers) + 1
        probabilities = np.zeros((len(view.voices), options))
        for index, target in enumerate(view.targets):
            if target == NO_LABEL:
                closest = int(np.argmin(view.distances[index]))
                target = closest if view.distances[index, closest] < self.delta_new else options - 1
            probabilities[index, target] = 1.0
        return probabilities

    def apply_choice(self, view: DecisionView, probabilities: np.ndarray, embeddings: np.ndarray,
                     num_local: int) -> SpeakerMap:
        choice = joint_choice(probabilities)
        matched, new_voices, fallback = [], [], []
        for index, voice in enumerate(view.voices):
            voice = int(voice)
            if choice[index] is not None:
                matched.append((voice, view.speakers[choice[index]]))
            elif len(new_voices) < self.num_free_centers and voice in view.long_voices:
                new_voices.append(voice)
            else:
                fallback.append(voice)
        assignments = list(matched)
        taken = {speaker for _, speaker in assignments}
        for voice in fallback:
            preferences = [g for g in np.argsort(view.voice_map.mapping_matrix[voice, :]) if g in self.active_centers]
            free = [g for g in preferences if g not in taken]
            if free:
                assignments.append((voice, int(free[0])))
                taken.add(int(free[0]))
        self.update([(voice, speaker) for voice, speaker in matched if voice in view.long_voices], embeddings)
        for voice in new_voices:
            assignments.append((voice, self.add_center(embeddings[voice])))
        return SpeakerMapBuilder.hard_map((num_local, self.max_speakers), assignments, maximize=False)

    def note_introduced(self, view: DecisionView, speaker_map: SpeakerMap, before: set) -> None:
        created = set(self.active_centers) - before
        for voice, speaker in zip(*speaker_map.valid_assignments()):
            if int(speaker) in created and int(voice) in view.voices:
                person = view.people[list(view.voices).index(int(voice))]
                if person != NO_LABEL:
                    self.introduced.add(int(person))
