import json
import os
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from pyannote.core import Annotation, SlidingWindow, SlidingWindowFeature

from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import write_rttm

CACHE_VERSION = 1
FRONTEND_KEYS = ("segmentation", "embedding", "duration", "step", "latency", "batch_size")
ARRAYS = ("segmentation", "embeddings", "starts", "resolutions")
COMPACT_ARRAYS = ("segmentation", "embeddings")


@dataclass(frozen=True)
class FrontendRecord:
    segmentation: np.ndarray
    embeddings: np.ndarray
    starts: np.ndarray
    resolutions: np.ndarray
    timestamp_shift: float
    max_speakers: int

    @property
    def num_steps(self) -> int:
        return len(self.starts)

    def step(self, index: int) -> tuple[SlidingWindowFeature, torch.Tensor]:
        resolution = float(self.resolutions[index])
        window = SlidingWindow(start=float(self.starts[index]), duration=resolution, step=resolution)
        return SlidingWindowFeature(self.segmentation[index], window), torch.from_numpy(self.embeddings[index])


def frontend_meta(options: dict, compact: bool = False) -> dict:
    meta = {key: options[key] for key in FRONTEND_KEYS}
    meta.update(version=CACHE_VERSION, diart=version("diart"))
    if compact:
        meta.update(precision="float16")
    return meta


def check_shapes(record: FrontendRecord, expected_steps: int) -> None:
    lengths = {name: len(getattr(record, name)) for name in ARRAYS}
    if set(lengths.values()) != {expected_steps}:
        raise ValueError(f"frontend record is incomplete: expected {expected_steps} steps, found {lengths}")


def save_atomic(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


class FrontendCache:
    def __init__(self, root: Path, options: dict, compact: bool = False):
        self.root = Path(root)
        self.compact = compact
        self.meta = frontend_meta(options, compact)

    def record_path(self, item: EvalItem) -> Path:
        return self.root / item.dataset / f"{item.uri}.npz"

    def output_path(self, item: EvalItem) -> Path:
        return self.root / item.dataset / f"{item.uri}.rttm"

    def stored_meta(self, path: Path) -> dict:
        with np.load(path) as data:
            return json.loads(str(data["meta"]))

    def check_meta(self, path: Path) -> None:
        found = self.stored_meta(path)
        if found != self.meta:
            raise ValueError(f"{path} was cached under other front-end settings: {found} != {self.meta}")

    def is_complete(self, item: EvalItem) -> bool:
        path = self.record_path(item)
        if not (path.exists() and self.output_path(item).exists()):
            return False
        self.check_meta(path)
        return True

    def missing(self, items: list[EvalItem]) -> list[EvalItem]:
        return [item for item in items if not self.is_complete(item)]

    def save(self, item: EvalItem, record: FrontendRecord, live_output: Annotation) -> None:
        check_shapes(record, record.num_steps)
        write_rttm(live_output, item.uri, self.output_path(item))
        save_atomic(self.record_path(item), lambda path: self.write_record(path, record))

    def stored_arrays(self, record: FrontendRecord) -> dict:
        arrays = {name: getattr(record, name) for name in ARRAYS}
        if self.compact:
            arrays.update({name: arrays[name].astype(np.float16) for name in COMPACT_ARRAYS})
        return arrays

    def write_record(self, path: Path, record: FrontendRecord) -> None:
        save = np.savez_compressed if self.compact else np.savez
        with open(path, "wb") as handle:
            save(handle, meta=np.array(json.dumps(self.meta)), num_steps=record.num_steps,
                 timestamp_shift=record.timestamp_shift, max_speakers=record.max_speakers,
                 **self.stored_arrays(record))

    def loaded_array(self, data, name: str) -> np.ndarray:
        array = data[name]
        return array.astype(np.float32) if self.compact and name in COMPACT_ARRAYS else array

    def load(self, item: EvalItem) -> FrontendRecord:
        path = self.record_path(item)
        if not path.exists():
            raise FileNotFoundError(f"no cached front end for {item.dataset}/{item.uri}; run scripts/cache_frontend.py")
        self.check_meta(path)
        with np.load(path) as data:
            record = FrontendRecord(**{name: self.loaded_array(data, name) for name in ARRAYS},
                                    timestamp_shift=float(data["timestamp_shift"]),
                                    max_speakers=int(data["max_speakers"]))
            check_shapes(record, int(data["num_steps"]))
        return record
