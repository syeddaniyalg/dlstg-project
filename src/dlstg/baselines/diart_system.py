from pathlib import Path

from pyannote.core import Annotation

from dlstg.baselines.base import BaselineSystem


class DiartSystem(BaselineSystem):
    def required_models(self) -> list[str]:
        return [self.options["segmentation"], self.options["embedding"]]

    def build_config(self, device: str, token: str | None):
        import torch
        from diart import SpeakerDiarizationConfig
        from diart.models import EmbeddingModel, SegmentationModel

        auth = token or True
        return SpeakerDiarizationConfig(
            segmentation=SegmentationModel.from_pyannote(self.options["segmentation"], use_hf_token=auth),
            embedding=EmbeddingModel.from_pyannote(self.options["embedding"], use_hf_token=auth),
            duration=self.options["duration"],
            step=self.options["step"],
            latency=self.options["latency"],
            tau_active=self.options["tau_active"],
            rho_update=self.options["rho_update"],
            delta_new=self.options["delta_new"],
            device=torch.device(device),
        )

    def make_pipeline(self, config):
        from diart import SpeakerDiarization

        return SpeakerDiarization(config)

    def attach(self, config) -> None:
        self.pipeline = self.make_pipeline(config)

    def load(self, device: str, token: str | None) -> None:
        self.attach(self.build_config(device, token))

    def diarize(self, audio: Path) -> Annotation:
        from diart.inference import StreamingInference
        from diart.sources import FileAudioSource

        config = self.pipeline.config
        self.pipeline.reset()
        padding = config.get_file_padding(audio)
        source = FileAudioSource(audio, config.sample_rate, padding, config.step)
        self.pipeline.set_timestamp_shift(-padding[0])
        inference = StreamingInference(
            self.pipeline,
            source,
            batch_size=self.options["batch_size"],
            do_profile=False,
            do_plot=False,
            show_progress=False,
        )
        return inference()
