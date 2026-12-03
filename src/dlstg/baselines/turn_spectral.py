from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyannote.core import Annotation, Segment

from dlstg.baselines.base import BaselineSystem
from dlstg.baselines.pyannote_system import load_pretrained


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    embedding: np.ndarray
    after_change: bool


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.nan_to_num(matrix)
    return matrix / (np.linalg.norm(matrix, axis=-1, keepdims=True) + 1e-9)


def change_points(distances: np.ndarray, threshold: float) -> list[int]:
    cuts = []
    for k, value in enumerate(distances):
        left = distances[k - 1] if k > 0 else 0.0
        right = distances[k + 1] if k + 1 < len(distances) else 0.0
        if value > threshold and value >= left and value >= right:
            cuts.append(k + 1)
    return cuts


def split_piece(start: float, end: float, max_turn: float) -> list[tuple[float, float]]:
    pieces = max(1, int(np.ceil((end - start) / max_turn)))
    edges = np.linspace(start, end, pieces + 1)
    return list(zip(edges[:-1], edges[1:]))


def region_turns(region, vectors, centers, threshold: float, max_turn: float) -> list[Turn]:
    index = np.where((centers >= region.start) & (centers <= region.end))[0]
    if len(index) == 0:
        index = np.array([np.argmin(np.abs(centers - region.middle))])
    distances = 1 - np.sum(vectors[index[1:]] * vectors[index[:-1]], axis=1)
    bounds = [0, *change_points(distances, threshold), len(index)]
    turns = []
    for position, (a, z) in enumerate(zip(bounds[:-1], bounds[1:])):
        start = region.start if a == 0 else centers[index[a]]
        end = region.end if z == len(index) else centers[index[z]]
        for piece, (s, e) in enumerate(split_piece(start, end, max_turn)):
            inside = index[(centers[index] >= s) & (centers[index] <= e)]
            inside = inside if len(inside) else index[a:z]
            embedding = unit_rows(vectors[inside].mean(axis=0, keepdims=True))[0]
            turns.append(Turn(s, e, embedding, position > 0 and piece == 0))
    return turns


def cannot_link(turns: list[Turn]) -> np.ndarray:
    matrix = np.zeros((len(turns), len(turns)))
    for i in range(1, len(turns)):
        if turns[i].after_change:
            matrix[i, i - 1] = matrix[i - 1, i] = -1
    return matrix


def build_clusterer(min_speakers: int, max_speakers: int):
    from spectralcluster import LaplacianType, SpectralClusterer, configs

    return SpectralClusterer(
        min_clusters=min_speakers,
        max_clusters=max_speakers,
        refinement_options=configs.turntodiarize_refinement_options,
        constraint_options=configs.turntodiarize_constraint_options,
        autotune=configs.turntodiarize_auto_tune,
        laplacian_type=LaplacianType.GraphCut,
        row_wise_renorm=True,
        custom_dist="cosine",
    )


class TurnSpectralSystem(BaselineSystem):
    def required_models(self) -> list[str]:
        return [self.options["segmentation"], self.options["embedding"]]

    def load(self, device: str, token: str | None) -> None:
        import torch
        from pyannote.audio import Inference, Model
        from pyannote.audio.pipelines import VoiceActivityDetection

        torch_device = torch.device(device)
        segmentation = load_pretrained(Model, self.options["segmentation"], token)
        embedding = load_pretrained(Model, self.options["embedding"], token)
        self.vad = VoiceActivityDetection(segmentation=segmentation)
        self.vad.instantiate({"min_duration_on": 0.0, "min_duration_off": 0.0})
        self.vad.to(torch_device)
        self.embed = Inference(
            embedding,
            window="sliding",
            duration=self.options["window"],
            step=self.options["step"],
            device=torch_device,
        )
        self.clusterer = build_clusterer(self.options["min_speakers"], self.options["max_speakers"])

    def detect_turns(self, audio: Path) -> list[Turn]:
        speech = self.vad(str(audio)).get_timeline().support()
        frames = self.embed(str(audio))
        vectors = unit_rows(frames.data)
        centers = np.array([frames.sliding_window[i].middle for i in range(len(vectors))])
        threshold, max_turn = self.options["change_threshold"], self.options["max_turn"]
        return [turn for region in speech for turn in region_turns(region, vectors, centers, threshold, max_turn)]

    def cluster(self, turns: list[Turn]) -> np.ndarray:
        if len(turns) < 3:
            return np.zeros(len(turns), dtype=int)
        embeddings = np.stack([turn.embedding for turn in turns])
        return self.clusterer.predict(embeddings, constraint_matrix=cannot_link(turns))

    def diarize(self, audio: Path) -> Annotation:
        turns = self.detect_turns(audio)
        labels = self.cluster(turns)
        annotation = Annotation()
        for turn, label in zip(turns, labels):
            annotation[Segment(turn.start, turn.end)] = f"spk{label}"
        return annotation.support()
