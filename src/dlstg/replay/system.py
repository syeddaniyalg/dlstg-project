from pathlib import Path

from diart.blocks import Binarize, DelayedAggregation
from diart.blocks.clustering import OnlineSpeakerClustering
from diart.sinks import PredictionAccumulator
from pyannote.core import Annotation, Segment

from dlstg.baselines.base import BaselineSystem
from dlstg.cleaner.probation import SpeakerCleaner
from dlstg.evaluation.data import EvalItem
from dlstg.replay.cache import FrontendCache, FrontendRecord


def shift_annotation(annotation: Annotation, shift: float) -> Annotation:
    if shift == 0:
        return annotation
    shifted = Annotation(annotation.uri)
    for segment, track, speaker in annotation.itertracks(yield_label=True):
        shifted[Segment(segment.start + shift, segment.end + shift), track] = speaker
    return shifted


def replay(record: FrontendRecord, uri: str, clustering: OnlineSpeakerClustering, options: dict) -> Annotation:
    aggregation = DelayedAggregation(options["step"], options["latency"], strategy="hamming", cropping_mode="loose")
    binarize = Binarize(options["tau_active"])
    accumulator = PredictionAccumulator(uri)
    buffer = []
    for index in range(record.num_steps):
        buffer.append(clustering(*record.step(index)))
        prediction = binarize(aggregation(buffer))
        accumulator.on_next(shift_annotation(prediction, record.timestamp_shift))
        if len(buffer) == aggregation.num_overlapping_windows:
            buffer = buffer[1:]
    accumulator.on_completed()
    return accumulator.get_prediction()


class ReplaySystem(BaselineSystem):
    def __init__(self, name: str, options: dict, cache: FrontendCache, cleaner: dict | None = None):
        super().__init__(name, options)
        self.cache = cache
        self.cleaner = cleaner

    def load(self, device: str, token: str | None) -> None:
        return None

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> OnlineSpeakerClustering:
        options = self.options
        return OnlineSpeakerClustering(options["tau_active"], options["rho_update"], options["delta_new"],
                                       "cosine", record.max_speakers)

    def diarize_item(self, item: EvalItem) -> Annotation:
        record = self.cache.load(item)
        clustering = self.make_clustering(record, item)
        if self.cleaner is not None:
            clustering = SpeakerCleaner(clustering, step=self.options["step"], duration=self.options["duration"],
                                        **self.cleaner)
        return replay(record, item.uri, clustering, self.options)

    def diarize(self, audio: Path) -> Annotation:
        raise NotImplementedError("a replay system needs the evaluation item; use diarize_item")
