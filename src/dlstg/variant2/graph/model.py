from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dlstg.variant2.graph.features import INPUTS

MASKED = -1e9


def mlp(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


def graph_masks(voice_mask: torch.Tensor, speaker_mask: torch.Tensor) -> dict:
    voices, speakers = voice_mask.shape[1], speaker_mask.shape[1]
    voice_eye = torch.eye(voices, dtype=torch.bool, device=voice_mask.device)
    speaker_eye = torch.eye(speakers, dtype=torch.bool, device=speaker_mask.device)
    return {"pair": voice_mask[:, :, None] & speaker_mask[:, None, :],
            "voice_pairs": voice_mask[:, :, None] & voice_mask[:, None, :] & ~voice_eye,
            "speaker_pairs": speaker_mask[:, :, None] & speaker_mask[:, None, :] & ~speaker_eye}


class EdgeAttention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(hidden, hidden, bias=False) for _ in range(3))
        self.score = nn.Linear(hidden, 1, bias=False)

    def forward(self, targets: torch.Tensor, sources: torch.Tensor, edges: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.query(targets)[:, :, None] + self.key(sources)[:, None] + edges)
        scores = self.score(hidden).squeeze(-1).masked_fill(~mask, MASKED)
        weights = torch.softmax(scores, dim=-1) * mask
        values = self.value(sources)[:, None] + edges
        return (weights[..., None] * values).sum(dim=2)


class GraphLayer(nn.Module):
    def __init__(self, hidden: int, turn_taking: bool):
        super().__init__()
        self.voice_voice = EdgeAttention(hidden)
        self.voice_speaker = EdgeAttention(hidden)
        self.speaker_voice = EdgeAttention(hidden)
        self.speaker_speaker = EdgeAttention(hidden) if turn_taking else None
        self.voice_update = mlp(3 * hidden, hidden, hidden)
        self.speaker_update = mlp(3 * hidden, hidden, hidden)
        self.voice_norm = nn.LayerNorm(hidden)
        self.speaker_norm = nn.LayerNorm(hidden)

    def speaker_messages(self, speaker: torch.Tensor, edges: dict, masks: dict) -> torch.Tensor:
        if self.speaker_speaker is None:
            return torch.zeros_like(speaker)
        return self.speaker_speaker(speaker, speaker, edges["speaker_pairs"], masks["speaker_pairs"])

    def forward(self, voice: torch.Tensor, speaker: torch.Tensor, edges: dict, masks: dict):
        from_voices = self.voice_voice(voice, voice, edges["voice_pairs"], masks["voice_pairs"])
        from_speakers = self.voice_speaker(voice, speaker, edges["pair"], masks["pair"])
        to_speakers = self.speaker_voice(speaker, voice, edges["pair"].transpose(1, 2), masks["pair"].transpose(1, 2))
        from_others = self.speaker_messages(speaker, edges, masks)
        voice = self.voice_norm(voice + self.voice_update(torch.cat([voice, from_voices, from_speakers], dim=-1)))
        speaker = self.speaker_norm(speaker + self.speaker_update(torch.cat([speaker, from_others, to_speakers], dim=-1)))
        return voice, speaker


class GraphScorer(nn.Module):
    def __init__(self, hidden: int = 32, layers: int = 2, turn_taking: bool = True):
        super().__init__()
        self.hidden, self.num_layers, self.turn_taking = hidden, layers, turn_taking
        self.encoders = nn.ModuleDict({name: mlp(size, hidden, hidden) for name, size in INPUTS.items()
                                       if turn_taking or name != "speaker_pairs"})
        for name, size in INPUTS.items():
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))
        self.layers = nn.ModuleList(GraphLayer(hidden, turn_taking) for _ in range(layers))
        self.pair_head = mlp(3 * hidden, hidden, 1)
        self.new_head = mlp(hidden, hidden, 1)

    def set_normalization(self, statistics: dict) -> None:
        for name, (mean, std) in statistics.items():
            getattr(self, f"{name}_mean").copy_(torch.as_tensor(mean, dtype=torch.float32))
            getattr(self, f"{name}_std").copy_(torch.as_tensor(std, dtype=torch.float32))

    def encode(self, name: str, values: torch.Tensor) -> torch.Tensor:
        return self.encoders[name]((values - getattr(self, f"{name}_mean")) / getattr(self, f"{name}_std"))

    def logits(self, inputs: dict, voice_mask: torch.Tensor, speaker_mask: torch.Tensor) -> torch.Tensor:
        masks = graph_masks(voice_mask, speaker_mask)
        edges = {name: self.encode(name, inputs[name]) for name in ("pair", "voice_pairs", "speaker_pairs")
                 if name in self.encoders}
        voice, speaker = self.encode("voice", inputs["voice"]), self.encode("speaker", inputs["speaker"])
        for layer in self.layers:
            voice, speaker = layer(voice, speaker, edges, masks)
        voices, speakers = voice.shape[1], speaker.shape[1]
        joined = torch.cat([voice[:, :, None].expand(-1, -1, speakers, -1),
                            speaker[:, None].expand(-1, voices, -1, -1), edges["pair"]], dim=-1)
        pair_scores = self.pair_head(joined).squeeze(-1).masked_fill(~speaker_mask[:, None, :], MASKED)
        return torch.cat([pair_scores, self.new_head(voice)], dim=-1)

    @torch.no_grad()
    def probabilities(self, inputs: dict, new_offset: float = 0.0) -> np.ndarray:
        tensors = {name: torch.from_numpy(np.asarray(value, dtype=np.float32))[None] for name, value in inputs.items()}
        voice_mask = torch.ones(tensors["voice"].shape[:2], dtype=torch.bool)
        speaker_mask = torch.ones(tensors["speaker"].shape[:2], dtype=torch.bool)
        logits = self.logits(tensors, voice_mask, speaker_mask)[0]
        logits[:, -1] += new_offset
        return torch.softmax(logits, dim=-1).numpy()


def save_graph_scorer(model: GraphScorer, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": model.hidden, "layers": model.num_layers, "turn_taking": model.turn_taking,
                "state": model.state_dict()}, path)


def load_graph_scorer(path: Path) -> GraphScorer:
    stored = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = GraphScorer(stored["hidden"], stored["layers"], stored["turn_taking"])
    model.load_state_dict(stored["state"])
    return model.eval()
