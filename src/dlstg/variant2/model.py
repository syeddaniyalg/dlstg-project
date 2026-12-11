from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dlstg.variant2.features import NEW_FEATURES, PAIR_FEATURES

MASKED = -1e9


def head(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, 1))


class Scorer(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.hidden = hidden
        self.pair_head = head(len(PAIR_FEATURES), hidden)
        self.new_head = head(len(NEW_FEATURES), hidden)
        for name, size in (("pair", len(PAIR_FEATURES)), ("new", len(NEW_FEATURES))):
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def set_normalization(self, pair_mean, pair_std, new_mean, new_std) -> None:
        for name, value in (("pair_mean", pair_mean), ("pair_std", pair_std), ("new_mean", new_mean), ("new_std", new_std)):
            getattr(self, name).copy_(torch.as_tensor(value, dtype=torch.float32))

    def logits(self, pair: torch.Tensor, mask: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        pair_scores = self.pair_head((pair - self.pair_mean) / self.pair_std).squeeze(-1)
        pair_scores = pair_scores.masked_fill(~mask, MASKED)
        new_scores = self.new_head((new - self.new_mean) / self.new_std)
        return torch.cat([pair_scores, new_scores], dim=-1)

    @torch.no_grad()
    def probabilities(self, pair: np.ndarray, new: np.ndarray, new_offset: float = 0.0) -> np.ndarray:
        pair_tensor = torch.from_numpy(pair.astype(np.float32))
        mask = torch.ones(pair_tensor.shape[:2], dtype=torch.bool)
        logits = self.logits(pair_tensor, mask, torch.from_numpy(new.astype(np.float32)))
        logits[:, -1] += new_offset
        return torch.softmax(logits, dim=-1).numpy()


def save_scorer(model: Scorer, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden": model.hidden, "state": model.state_dict()}, path)


def load_scorer(path: Path) -> Scorer:
    stored = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = Scorer(stored["hidden"])
    model.load_state_dict(stored["state"])
    return model.eval()
