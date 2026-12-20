import contextlib
import importlib.util
import io
import sys
import tempfile
import types
from pathlib import Path

import hyperpyyaml
import soundfile as sf
import torch
import torchaudio
from pyannote.core import Annotation

from dlstg.baselines.assets import ensure_archive, ensure_drive_file
from dlstg.baselines.base import BaselineSystem
from dlstg.evaluation.metrics import load_rttm
from dlstg.settings import PROJECT_ROOT

SHADOWED = ("datasets", "datasets.feature")


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def local_datasets_package(code_dir: Path):
    feature = load_module("lseend_feature", code_dir / "datasets" / "feature.py")
    package = types.ModuleType("datasets")
    package.feature = feature
    saved = {name: sys.modules.get(name) for name in SHADOWED}
    sys.modules.update({"datasets": package, "datasets.feature": feature})
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_streaming(code_dir: Path) -> types.ModuleType:
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    with local_datasets_package(code_dir):
        return load_module("lseend_streaming", code_dir / "streaming_infer_dia.py")


def write_resampled(audio: Path, target: Path, sample_rate: int) -> None:
    samples, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(samples.mean(axis=1))
    resampled = torchaudio.functional.resample(waveform, rate, sample_rate)
    sf.write(str(target), resampled.numpy(), sample_rate, subtype="PCM_16")


class LsEendSystem(BaselineSystem):
    def repo_dir(self) -> Path:
        return resolve(self.options["repo_dir"])

    def code_dir(self) -> Path:
        return self.repo_dir() / self.options["code_subdir"]

    def checkpoint(self) -> Path:
        return resolve(self.options["checkpoint"])

    def prepare_assets(self, token: str | None) -> None:
        if not self.code_dir().exists():
            archive = self.repo_dir().parent / "FS-EEND.zip"
            ensure_archive(self.options["repo_archive"], archive, self.repo_dir().parent)
        ensure_drive_file(self.options["checkpoint_drive_id"], self.checkpoint())

    def load(self, device: str, token: str | None) -> None:
        self.streaming = load_streaming(self.code_dir())
        config_path = self.code_dir() / self.options["config"]
        self.configs = hyperpyyaml.load_hyperpyyaml(config_path.read_text())
        self.sample_rate = self.configs["data"]["feat"]["sample_rate"]
        self.gpu = 0 if device.startswith("cuda") else -1

    def predict(self, audio: Path, output: Path) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.streaming.predict(
                wav_path=str(audio),
                configs=self.configs,
                test_file=str(self.checkpoint()),
                gpus=self.gpu,
                output_rttm=str(output),
                compare_with_batch=False,
            )

    def diarize(self, audio: Path) -> Annotation:
        uri = Path(audio).stem
        with tempfile.TemporaryDirectory() as folder:
            resampled = Path(folder) / f"{uri}.wav"
            output = Path(folder) / "prediction.rttm"
            write_resampled(Path(audio), resampled, self.sample_rate)
            self.predict(resampled, output)
            return load_rttm(output, uri)
