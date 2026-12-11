from pathlib import Path

from pyannote.core import Annotation

from dlstg.baselines.base import BaselineSystem


class StreamFailure(RuntimeError):
    pass


def stream_trap():
    from rx.core import Observer

    class StreamTrap(Observer):
        def __init__(self):
            super().__init__()
            self.outputs = 0
            self.error = None

        def on_next(self, value) -> None:
            self.outputs += 1

        def on_error(self, error: Exception) -> None:
            self.error = error

        def on_completed(self) -> None:
            return None

    return StreamTrap()


def run_guarded(inference, audio: Path) -> Annotation:
    trap = stream_trap()
    inference.attach_observers(trap)
    annotation = inference()
    if trap.error is not None:
        raise StreamFailure(f"diart failed on {audio}") from trap.error
    if trap.outputs != inference.num_chunks:
        raise StreamFailure(f"diart processed {trap.outputs} of {inference.num_chunks} chunks of {audio}")
    if annotation is None:
        raise StreamFailure(f"diart returned no output for {audio}")
    return annotation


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
        self.num_chunks = inference.num_chunks
        return run_guarded(inference, audio)
