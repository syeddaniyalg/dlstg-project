import time
from pathlib import Path

import numpy as np
from diart import SpeakerDiarization
from diart.blocks.clustering import OnlineSpeakerClustering
from pyannote.core import Annotation, SlidingWindowFeature
from tqdm import tqdm

from dlstg.baselines.diart_system import DiartSystem, StreamFailure
from dlstg.evaluation.data import EvalItem
from dlstg.replay.cache import FrontendCache, FrontendRecord


class FrontendRecorder:
    def __init__(self):
        self.segmentation, self.embeddings, self.starts, self.resolutions = [], [], [], []

    def add(self, segmentation: SlidingWindowFeature, embeddings) -> None:
        window = segmentation.sliding_window
        if window.duration != window.step:
            raise ValueError("segmentation frames must not overlap")
        self.segmentation.append(np.array(segmentation.data, copy=True))
        self.embeddings.append(embeddings.detach().cpu().numpy().copy())
        self.starts.append(window.start)
        self.resolutions.append(window.step)

    def to_record(self, timestamp_shift: float, max_speakers: int) -> FrontendRecord:
        return FrontendRecord(
            segmentation=np.stack(self.segmentation),
            embeddings=np.stack(self.embeddings),
            starts=np.array(self.starts, dtype=np.float64),
            resolutions=np.array(self.resolutions, dtype=np.float64),
            timestamp_shift=timestamp_shift,
            max_speakers=max_speakers,
        )


class RecordingClustering(OnlineSpeakerClustering):
    def __init__(self, recorder: FrontendRecorder, *args):
        super().__init__(*args)
        self.recorder = recorder

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        self.recorder.add(segmentation, embeddings)
        return super().__call__(segmentation, embeddings)


class RecordingDiarization(SpeakerDiarization):
    def reset(self):
        super().reset()
        config = self.config
        self.recorder = FrontendRecorder()
        self.clustering = RecordingClustering(self.recorder, config.tau_active, config.rho_update,
                                              config.delta_new, "cosine", config.max_speakers)


class CaptureSystem(DiartSystem):
    def make_pipeline(self, config):
        return RecordingDiarization(config)

    def capture(self, audio: Path) -> tuple[Annotation, FrontendRecord]:
        live_output = self.diarize(audio)
        pipeline = self.pipeline
        record = pipeline.recorder.to_record(pipeline.timestamp_shift, pipeline.config.max_speakers)
        if record.num_steps != self.num_chunks:
            raise StreamFailure(f"recorded {record.num_steps} of {self.num_chunks} front-end steps of {audio}")
        return live_output, record


def cache_items(system: CaptureSystem, cache: FrontendCache, items: list[EvalItem], label: str,
                position: int = 0) -> None:
    todo = cache.missing(items)
    audio_seconds, run_seconds = 0.0, 0.0
    progress = tqdm(todo, desc=label, unit="file", position=position)
    for item in progress:
        start = time.perf_counter()
        live_output, record = system.capture(item.audio)
        cache.save(item, record, live_output)
        run_seconds += time.perf_counter() - start
        audio_seconds += item.duration
        progress.set_postfix(rtf=f"{run_seconds / audio_seconds:.4f}", steps=record.num_steps)
