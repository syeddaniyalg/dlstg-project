import subprocess
import tempfile
from pathlib import Path

from pyannote.core import Annotation

from dlstg.baselines.assets import ensure_archive, ensure_drive_file
from dlstg.baselines.base import BaselineSystem
from dlstg.evaluation.metrics import load_rttm
from dlstg.settings import PROJECT_ROOT


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


class LsEendSystem(BaselineSystem):
    def repo_dir(self) -> Path:
        return resolve(self.options["repo_dir"])

    def code_dir(self) -> Path:
        return self.repo_dir() / self.options["code_subdir"]

    def checkpoint(self) -> Path:
        return resolve(self.options["checkpoint"])

    def prepare_assets(self, token: str | None) -> None:
        archive = self.repo_dir().parent / "FS-EEND.zip"
        ensure_archive(self.options["repo_archive"], archive, self.repo_dir().parent)
        ensure_drive_file(self.options["checkpoint_drive_id"], self.checkpoint())

    def load(self, device: str, token: str | None) -> None:
        python = resolve(self.options["python"])
        if not python.exists():
            raise FileNotFoundError(f"LS-EEND python not found: {python}")
        self.python = python
        self.gpu = 0 if device.startswith("cuda") else -1

    def command(self, audio: Path, output: Path) -> list[str]:
        return [
            str(self.python), "streaming_infer_dia.py",
            "--wav_path", str(Path(audio).resolve()),
            "--configs", self.options["config"],
            "--test_from_file", str(self.checkpoint()),
            "--output_rttm", str(output),
            "--gpus", str(self.gpu),
            "--no_compare",
        ]

    def diarize(self, audio: Path) -> Annotation:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "prediction.rttm"
            subprocess.run(self.command(audio, output), cwd=self.code_dir(), check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return load_rttm(output, Path(audio).stem)
