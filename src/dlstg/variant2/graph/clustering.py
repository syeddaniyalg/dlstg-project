from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyannote.core import SlidingWindowFeature

from dlstg.turntaking.graph import GraphState
from dlstg.variant1b.history import newest_frames
from dlstg.variant2.clustering import MODEL, NO_LABEL, DecisionView, LearnedClustering
from dlstg.variant2.graph.features import INPUTS, speaker_features, voice_pair_features

NEW_TARGET = -2


class GraphRecorder:
    def __init__(self, every: int):
        self.every = every
        self.steps = []

    def add(self, inputs: dict, targets: np.ndarray) -> None:
        if np.all(targets == NO_LABEL):
            return
        speakers = inputs["speaker"].shape[0]
        stored = np.where(targets == speakers, NEW_TARGET, targets).astype(np.int16)
        self.steps.append(({name: value.astype(np.float16) for name, value in inputs.items()}, stored))

    def arrays(self) -> dict:
        voices = max(step["voice"].shape[0] for step, _ in self.steps)
        speakers = max(step["speaker"].shape[0] for step, _ in self.steps)
        count = len(self.steps)
        shapes = {"voice": (voices,), "speaker": (speakers,), "pair": (voices, speakers),
                  "voice_pairs": (voices, voices), "speaker_pairs": (speakers, speakers)}
        arrays = {name: np.zeros((count, *shapes[name], size), np.float16) for name, size in INPUTS.items()}
        arrays["target"] = np.full((count, voices), NO_LABEL, np.int16)
        arrays["voice_count"] = np.zeros(count, np.int16)
        arrays["speaker_count"] = np.zeros(count, np.int16)
        for row, (step, targets) in enumerate(self.steps):
            for name, value in step.items():
                arrays[name][(row, *tuple(slice(0, n) for n in value.shape[:-1]))] = value
            arrays["target"][row, :len(targets)] = targets
            arrays["voice_count"][row] = step["voice"].shape[0]
            arrays["speaker_count"][row] = step["speaker"].shape[0]
        return arrays

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = self.arrays() if self.steps else {"target": np.zeros((0, 1), np.int16)}
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


@dataclass
class GraphView(DecisionView):
    speaker: np.ndarray
    voice_pairs: np.ndarray
    speaker_pairs: np.ndarray

    def inputs(self) -> dict:
        return {"voice": self.new, "speaker": self.speaker, "pair": self.pair, "voice_pairs": self.voice_pairs,
                "speaker_pairs": self.speaker_pairs}


class GraphClustering(LearnedClustering):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.graph = GraphState(self.max_speakers, self.step)

    def graph_activity(self, assigned: SlidingWindowFeature) -> np.ndarray:
        newest = newest_frames(assigned.data.shape[0], self.step, self.duration)
        return assigned.data[-newest:].mean(axis=0)

    def forget(self, center: int) -> None:
        super().forget(center)
        self.graph.forget(center)

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        assigned = super().__call__(segmentation, embeddings)
        self.graph.update(self.graph_activity(assigned))
        return assigned

    def decision_view(self, segmentation: SlidingWindowFeature, embeddings: np.ndarray) -> GraphView | None:
        view = super().decision_view(segmentation, embeddings)
        if view is None:
            return None
        speaker, speaker_pairs = speaker_features(self.state, self.graph)
        speakers = view.speakers
        return GraphView(**vars(view), speaker=speaker[speakers],
                         voice_pairs=voice_pair_features(segmentation.data, view.voices, embeddings),
                         speaker_pairs=speaker_pairs[np.ix_(speakers, speakers)])

    def record(self, view: GraphView) -> None:
        self.recorder.add(view.inputs(), view.targets)

    def option_probabilities(self, view: GraphView) -> np.ndarray:
        if self.policy == MODEL:
            return self.scorer.probabilities(view.inputs(), self.new_offset)
        return super().option_probabilities(view)


class TrueGraphClustering(GraphClustering):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mapping is None:
            raise ValueError("true turn-taking needs the reference")

    def graph_activity(self, assigned: SlidingWindowFeature) -> np.ndarray:
        newest = newest_frames(assigned.data.shape[0], self.step, self.duration)
        truth = self.truth(assigned)[-newest:]
        return self.mapping.translate(truth, self.max_speakers).mean(axis=0)
