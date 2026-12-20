from dataclasses import replace

from dlstg.evaluation.data import EvalItem
from dlstg.replay.cache import FrontendCache, FrontendRecord

TOLERANCE = 1e-6


def dropped_steps(cached_latency: float, latency: float, step: float) -> int:
    if not step - TOLERANCE <= latency <= cached_latency + TOLERANCE:
        raise ValueError(f"latency {latency} must lie between the step {step} and the cached latency {cached_latency}")
    count = (cached_latency - latency) / step
    if abs(count - round(count)) > TOLERANCE:
        raise ValueError(f"the cached latency minus {latency} must be a multiple of the step {step}")
    return int(round(count))


def truncate(record: FrontendRecord, steps: int) -> FrontendRecord:
    if steps < 1:
        raise ValueError("a record must keep at least one step")
    return replace(record, segmentation=record.segmentation[:steps], embeddings=record.embeddings[:steps],
                   starts=record.starts[:steps], resolutions=record.resolutions[:steps])


class LatencyCache:
    def __init__(self, cache: FrontendCache, cached_latency: float, latency: float, step: float, duration: float):
        self.cache = cache
        self.latency, self.step, self.duration = latency, step, duration
        self.dropped = dropped_steps(cached_latency, latency, step)

    def missing(self, items: list[EvalItem]) -> list[EvalItem]:
        return self.cache.missing(items)

    def check_padding(self, item: EvalItem, record: FrontendRecord) -> None:
        if record.timestamp_shift != 0:
            raise ValueError(f"{item.uri} was cached with left padding, so its chunks cannot be reused")
        if item.duration + self.latency - self.step < self.duration:
            raise ValueError(f"{item.uri} is too short: diart would add left padding at latency {self.latency}")

    def load(self, item: EvalItem) -> FrontendRecord:
        record = self.cache.load(item)
        self.check_padding(item, record)
        return truncate(record, record.num_steps - self.dropped)
