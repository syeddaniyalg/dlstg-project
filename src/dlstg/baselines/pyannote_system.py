from pathlib import Path

from pyannote.core import Annotation

from dlstg.baselines.base import BaselineSystem


def load_pretrained(loader, name: str, token: str | None):
    try:
        return loader.from_pretrained(name, use_auth_token=token)
    except TypeError:
        return loader.from_pretrained(name, token=token)


class PyannoteSystem(BaselineSystem):
    def required_models(self) -> list[str]:
        return [self.options["pipeline"], *self.options.get("dependencies", [])]

    def load(self, device: str, token: str | None) -> None:
        import torch
        from pyannote.audio import Pipeline

        self.pipeline = load_pretrained(Pipeline, self.options["pipeline"], token)
        self.pipeline.to(torch.device(device))

    def diarize(self, audio: Path) -> Annotation:
        output = self.pipeline(str(audio))
        return output if isinstance(output, Annotation) else output.speaker_diarization
