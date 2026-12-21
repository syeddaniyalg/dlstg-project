import json
from dataclasses import dataclass

import numpy as np
import torch
from diart import SpeakerDiarization
from pyannote.core import Annotation, SlidingWindow, SlidingWindowFeature

from dlstg.baselines import DEFAULT_CONFIG, load_config
from dlstg.baselines.assets import ensure_hf_models, hf_token
from dlstg.baselines.diart_system import DiartSystem
from dlstg.experiment import DEFAULT_EXPERIMENT, load_experiment
from dlstg.replay import FRONTEND_SYSTEM, diart_options
from dlstg.variant2.clustering import MODEL
from dlstg.variant2.graph import GROUP as GRAPH_GROUP
from dlstg.variant2.graph.clustering import GraphClustering
from dlstg.variant2.graph.model import load_graph_scorer
from dlstg.variant2.workflow import SELECTION_FILE, tuned_delta

VERSION = "noturn"
LATENCY = 1.0


@dataclass(frozen=True)
class ModelChoice:
    scorer: str
    offset: float
    delta: float


def selected_model(experiment) -> ModelChoice:
    group = experiment.results_root / GRAPH_GROUP
    chosen = json.loads((group / SELECTION_FILE).read_text())[VERSION]
    return ModelChoice(str(group / "models" / chosen["scorer"]), float(chosen["offset"]), tuned_delta(experiment))


class PaddedBatch:
    def __init__(self, block, size: int):
        self.block, self.size = block, size

    def pad(self, tensor: torch.Tensor) -> torch.Tensor:
        missing = self.size - tensor.shape[0]
        return torch.cat([tensor, tensor.new_zeros((missing, *tensor.shape[1:]))]) if missing > 0 else tensor

    def __call__(self, *tensors: torch.Tensor) -> torch.Tensor:
        count = tensors[0].shape[0]
        return self.block(*(self.pad(tensor) for tensor in tensors))[:count]


class GraphDiarization(SpeakerDiarization):
    def __init__(self, config, scorer, offset: float, batch_size: int):
        self.scorer, self.offset = scorer, offset
        super().__init__(config)
        self.segmentation = PaddedBatch(self.segmentation, batch_size)
        self.embedding = PaddedBatch(self.embedding, batch_size)

    def reset(self):
        super().reset()
        config = self.config
        self.clustering = GraphClustering(config.tau_active, config.rho_update, config.delta_new, config.max_speakers,
                                          config.step, config.duration, MODEL, self.scorer, None, 0.0, None,
                                          self.offset)


def build_pipeline(device: str | None = None, latency: float = LATENCY) -> GraphDiarization:
    experiment = load_experiment(DEFAULT_EXPERIMENT)
    choice = selected_model(experiment)
    options = {**diart_options(load_config(DEFAULT_CONFIG), experiment), "latency": latency, "delta_new": choice.delta}
    token = hf_token()
    ensure_hf_models([options["segmentation"], options["embedding"]], token)
    config = DiartSystem(FRONTEND_SYSTEM, options).build_config(device or experiment.device, token)
    return GraphDiarization(config, load_graph_scorer(choice.scorer), choice.offset, options["batch_size"])


def speaker_index(label) -> int:
    return int(str(label).removeprefix("speaker"))


def annotation_segments(annotation: Annotation) -> list[dict]:
    return [{"speaker": speaker_index(label), "start": round(segment.start, 3), "end": round(segment.end, 3)}
            for segment, _, label in annotation.itertracks(yield_label=True)]


class LiveStream:
    def __init__(self, pipeline: GraphDiarization, padding: float):
        config = pipeline.config
        self.pipeline = pipeline
        self.rate = config.sample_rate
        self.window = int(round(config.duration * self.rate))
        self.hop = int(round(config.step * self.rate))
        self.latency = config.latency
        self.reset(padding)

    def reset(self, padding: float) -> None:
        self.pipeline.reset()
        self.pipeline.set_timestamp_shift(-padding)
        self.padding = padding
        self.buffer = np.zeros(int(round(padding * self.rate)), dtype=np.float32)
        self.offset = 0
        self.next_end = self.window

    def chunk(self, end: int) -> SlidingWindowFeature:
        start = end - self.window
        data = self.buffer[start - self.offset:end - self.offset, None]
        resolution = SlidingWindow(start=start / self.rate, duration=1.0 / self.rate, step=1.0 / self.rate)
        return SlidingWindowFeature(data, resolution)

    def trim(self) -> None:
        keep_from = self.next_end - self.window
        if keep_from > self.offset:
            self.buffer = self.buffer[keep_from - self.offset:]
            self.offset = keep_from

    def decided_until(self) -> float:
        return max(0.0, (self.next_end - self.hop) / self.rate - self.latency - self.padding)

    def push(self, samples: np.ndarray) -> list[dict]:
        self.buffer = np.concatenate([self.buffer, samples.astype(np.float32)])
        segments = []
        while self.offset + len(self.buffer) >= self.next_end:
            annotation, _ = self.pipeline([self.chunk(self.next_end)])[0]
            segments.extend(annotation_segments(annotation))
            self.next_end += self.hop
        self.trim()
        return segments
