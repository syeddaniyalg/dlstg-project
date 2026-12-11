from pathlib import Path

from pyannote.core import Annotation


class BaselineSystem:
    def __init__(self, name: str, options: dict):
        self.name = name
        self.options = options

    def required_models(self) -> list[str]:
        return []

    def prepare_assets(self, token: str | None) -> None:
        return None

    def load(self, device: str, token: str | None) -> None:
        raise NotImplementedError

    def diarize(self, audio: Path) -> Annotation:
        raise NotImplementedError

    def diarize_item(self, item) -> Annotation:
        return self.diarize(item.audio)
