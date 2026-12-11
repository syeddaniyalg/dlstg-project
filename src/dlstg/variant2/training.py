import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dlstg.settings import SEED
from dlstg.variant2.model import Scorer

STD_FLOOR = 1e-6


@dataclass
class MeetingSamples:
    name: str
    pair: np.ndarray
    count: np.ndarray
    new: np.ndarray
    target: np.ndarray

    @property
    def size(self) -> int:
        return len(self.target)

    def mask(self) -> np.ndarray:
        return np.arange(self.pair.shape[1])[None, :] < self.count[:, None]


def load_samples(folders: list[Path]) -> list[MeetingSamples]:
    meetings = []
    for path in sorted(p for folder in folders for p in Path(folder).glob("*.npz")):
        with np.load(path) as data:
            if "target" not in data or len(data["target"]) == 0:
                continue
            meetings.append(MeetingSamples(path.stem, data["pair"].astype(np.float32), data["count"].astype(np.int64),
                                           data["new"].astype(np.float32), data["target"].astype(np.int64)))
    return meetings


def normalization(meetings: list[MeetingSamples]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pair_rows = np.concatenate([m.pair[m.mask()] for m in meetings])
    new_rows = np.concatenate([m.new for m in meetings])
    return (pair_rows.mean(0), np.maximum(pair_rows.std(0), STD_FLOOR),
            new_rows.mean(0), np.maximum(new_rows.std(0), STD_FLOOR))


def batches(meetings: list[MeetingSamples], batch_size: int, rng: np.random.Generator, device: torch.device):
    for meeting_index in rng.permutation(len(meetings)):
        meeting = meetings[meeting_index]
        order = rng.permutation(meeting.size)
        mask = meeting.mask()
        for start in range(0, meeting.size, batch_size):
            rows = order[start:start + batch_size]
            yield tuple(torch.from_numpy(array[rows]).to(device)
                        for array in (meeting.pair, mask, meeting.new, meeting.target))


def split_by_meeting(meetings: list[MeetingSamples], share: float,
                     rng: np.random.Generator) -> tuple[list[MeetingSamples], list[MeetingSamples]]:
    names = sorted({m.name for m in meetings})
    held = set(rng.choice(names, size=max(1, int(round(share * len(names)))), replace=False))
    return [m for m in meetings if m.name not in held], [m for m in meetings if m.name in held]


@torch.no_grad()
def validation_scores(model: Scorer, meetings: list[MeetingSamples], batch_size: int, device: torch.device) -> dict:
    model.eval()
    seen, loss_sum, correct = 0, 0.0, 0
    for pair, mask, new, target in batches(meetings, batch_size, np.random.default_rng(SEED), device):
        logits = model.logits(pair, mask, new)
        seen += len(target)
        loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
        correct += int((logits.argmax(-1) == target).sum())
    return {"validation_loss": loss_sum / seen, "validation_accuracy": correct / seen}


def train_epoch(model: Scorer, optimizer, meetings: list[MeetingSamples], batch_size: int, rng: np.random.Generator,
                device: torch.device, description: str, learning_rate: float) -> dict:
    model.train()
    seen, loss_sum, correct, start = 0, 0.0, 0, time.perf_counter()
    total_batches = sum(-(-m.size // batch_size) for m in meetings)
    progress = tqdm(batches(meetings, batch_size, rng, device), total=total_batches, desc=description, unit="batch")
    for pair, mask, new, target in progress:
        logits = model.logits(pair, mask, new)
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        seen += len(target)
        loss_sum += loss.item() * len(target)
        correct += int((logits.argmax(-1) == target).sum())
        progress.set_postfix(loss=f"{loss_sum / seen:.4f}", accuracy=f"{correct / seen:.3f}",
                             lr=f"{learning_rate:.1e}", samples_per_s=f"{seen / (time.perf_counter() - start):.0f}")
    return {"loss": loss_sum / seen, "accuracy": correct / seen, "samples": seen}


def train_scorer(meetings: list[MeetingSamples], hidden: int, epochs: int, learning_rate: float, batch_size: int,
                 validation_share: float, device: torch.device, label: str) -> tuple[Scorer, list[dict]]:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    training, validation = split_by_meeting(meetings, validation_share, rng)
    model = Scorer(hidden)
    model.set_normalization(*normalization(training))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(epochs):
        row = train_epoch(model, optimizer, training, batch_size, rng, device,
                          f"{label} epoch {epoch + 1}/{epochs}", learning_rate)
        row.update(epoch=epoch + 1, **validation_scores(model, validation, batch_size, device))
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        history.append(row)
    best_epoch = min(history, key=lambda r: r["validation_loss"])["epoch"]
    for row in history:
        row.update(selected=row["epoch"] == best_epoch, training_meetings=len({m.name for m in training}),
                   validation_meetings=len({m.name for m in validation}))
    model.load_state_dict(best_state)
    return model.cpu().eval(), history
