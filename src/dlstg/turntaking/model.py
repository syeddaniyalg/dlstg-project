from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dlstg.turntaking.graph import EDGE_FEATURES, NODE_FEATURES

MODES = ("full", "uniform", "none")


class TurnTakingPrior(nn.Module):
    def __init__(self, hidden: int = 64, mode: str = "full"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.node_mlp = nn.Sequential(nn.Linear(len(NODE_FEATURES), hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.edge_mlp = nn.Sequential(nn.Linear(len(EDGE_FEATURES), hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.q, self.k, self.v = (nn.Linear(hidden, hidden, bias=False) for _ in range(3))
        self.score = nn.Linear(hidden, 1, bias=False)
        self.gru = nn.GRU(2 * hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def messages(self, u, e, mask):
        if self.mode == "none":
            return torch.zeros_like(u)
        z = self.edge_mlp(e) if self.mode == "full" else torch.zeros(*e.shape[:-1], u.shape[-1], device=u.device)
        s = self.score(torch.tanh(self.q(u)[:, None, :, :] + self.k(u)[:, :, None, :] + z)).squeeze(-1)
        pair = mask[:, :, None] & mask[:, None, :]
        alpha = torch.softmax(s.masked_fill(~pair, -1e9), dim=1) * pair
        return torch.einsum("tji,tjh->tih", alpha, self.v(u))

    def forward(self, x, e, mask, h=None):
        u = self.node_mlp(x)
        inp = torch.cat([self.messages(u, e, mask), u], dim=-1)
        out, h = self.gru(inp, h)
        return self.out(out).squeeze(-1), h

    @torch.no_grad()
    def step(self, x: np.ndarray, e: np.ndarray, mask: np.ndarray, h=None):
        logits, h = self.forward(torch.from_numpy(x)[None], torch.from_numpy(e)[None], torch.from_numpy(mask)[None], h)
        return torch.sigmoid(logits[0]).numpy(), h

    @torch.no_grad()
    def scores(self, X: np.ndarray, E: np.ndarray, M: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(torch.from_numpy(X), torch.from_numpy(E), torch.from_numpy(M))
        return torch.sigmoid(logits).numpy()


def load_prior(path: Path, mode: str, hidden: int) -> TurnTakingPrior:
    model = TurnTakingPrior(hidden, mode)
    model.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    return model.eval()
