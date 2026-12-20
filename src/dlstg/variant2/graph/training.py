import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dlstg.settings import SEED
from dlstg.variant2.clustering import NO_LABEL
from dlstg.variant2.graph.clustering import NEW_TARGET
from dlstg.variant2.graph import training_seed
from dlstg.variant2.graph.features import INPUTS
from dlstg.variant2.graph.model import GraphScorer
from dlstg.variant2.training import STD_FLOOR, split_by_meeting

IGNORED = -100


@dataclass
class GraphMeeting:
    name: str
    arrays: dict

    @property
    def size(self) -> int:
        return len(self.arrays["target"])

    def masks(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        voices = np.arange(self.arrays["voice"].shape[1])[None, :] < self.arrays["voice_count"][rows, None]
        speakers = np.arange(self.arrays["speaker"].shape[1])[None, :] < self.arrays["speaker_count"][rows, None]
        return voices, speakers

    def targets(self, rows: np.ndarray) -> np.ndarray:
        target = self.arrays["target"][rows].astype(np.int64)
        target = np.where(target == NEW_TARGET, self.arrays["speaker"].shape[1], target)
        return np.where(target == NO_LABEL, IGNORED, target)

    def entry_masks(self) -> dict:
        voices, speakers = self.masks(np.arange(self.size))
        voice_eye, speaker_eye = np.eye(voices.shape[1], dtype=bool), np.eye(speakers.shape[1], dtype=bool)
        return {"voice": voices, "speaker": speakers, "pair": voices[:, :, None] & speakers[:, None, :],
                "voice_pairs": voices[:, :, None] & voices[:, None, :] & ~voice_eye,
                "speaker_pairs": speakers[:, :, None] & speakers[:, None, :] & ~speaker_eye}


def load_graph_samples(folders: list[Path]) -> list[GraphMeeting]:
    meetings = []
    for path in sorted(p for folder in folders for p in Path(folder).glob("*.npz")):
        with np.load(path) as data:
            if len(data["target"]) == 0:
                continue
            meetings.append(GraphMeeting(path.stem, {name: data[name] for name in data.files}))
    return meetings


def normalization(meetings: list[GraphMeeting]) -> dict:
    sums = {name: [np.zeros(size), np.zeros(size), 0] for name, size in INPUTS.items()}
    for meeting in meetings:
        masks = meeting.entry_masks()
        for name in INPUTS:
            rows = meeting.arrays[name][masks[name]].astype(np.float64)
            sums[name][0] += rows.sum(axis=0)
            sums[name][1] += (rows ** 2).sum(axis=0)
            sums[name][2] += len(rows)
    statistics = {}
    for name, (total, squares, count) in sums.items():
        mean = total / max(count, 1)
        std = np.sqrt(np.maximum(squares / max(count, 1) - mean ** 2, 0.0))
        statistics[name] = (mean, np.maximum(std, STD_FLOOR))
    return statistics


def to_device(meeting: GraphMeeting, rows: np.ndarray, device: torch.device) -> tuple:
    inputs = {name: torch.from_numpy(meeting.arrays[name][rows].astype(np.float32)).to(device) for name in INPUTS}
    voice_mask, speaker_mask = (torch.from_numpy(mask).to(device) for mask in meeting.masks(rows))
    return inputs, voice_mask, speaker_mask, torch.from_numpy(meeting.targets(rows)).to(device)


def batch_rows(meetings: list[GraphMeeting], batch_size: int, rng: np.random.Generator) -> list[tuple]:
    chunks = []
    for meeting in meetings:
        order = rng.permutation(meeting.size)
        chunks += [(meeting, order[start:start + batch_size]) for start in range(0, meeting.size, batch_size)]
    return [chunks[index] for index in rng.permutation(len(chunks))]


def batches(meetings: list[GraphMeeting], batch_size: int, rng: np.random.Generator, device: torch.device):
    for meeting, rows in batch_rows(meetings, batch_size, rng):
        yield to_device(meeting, rows, device)


def batch_scores(model: GraphScorer, batch: tuple) -> tuple[torch.Tensor, int, int]:
    inputs, voice_mask, speaker_mask, target = batch
    logits = model.logits(inputs, voice_mask, speaker_mask).flatten(0, 1)
    target = target.flatten()
    labeled = target != IGNORED
    loss = F.cross_entropy(logits, target, ignore_index=IGNORED, reduction="sum")
    correct = int((logits[labeled].argmax(-1) == target[labeled]).sum())
    return loss, int(labeled.sum()), correct


@torch.no_grad()
def validation_scores(model: GraphScorer, meetings: list[GraphMeeting], batch_size: int, device: torch.device) -> dict:
    model.eval()
    seen, loss_sum, correct = 0, 0.0, 0
    for batch in batches(meetings, batch_size, np.random.default_rng(SEED), device):
        loss, labeled, right = batch_scores(model, batch)
        seen, loss_sum, correct = seen + labeled, loss_sum + loss.item(), correct + right
    return {"validation_loss": loss_sum / seen, "validation_accuracy": correct / seen}


def train_epoch(model: GraphScorer, optimizer, meetings: list[GraphMeeting], batch_size: int, rng: np.random.Generator,
                device: torch.device, description: str, learning_rate: float) -> dict:
    model.train()
    seen, loss_sum, correct, start = 0, 0.0, 0, time.perf_counter()
    total_batches = sum(-(-m.size // batch_size) for m in meetings)
    progress = tqdm(batches(meetings, batch_size, rng, device), total=total_batches, desc=description, unit="batch")
    for batch in progress:
        loss, labeled, right = batch_scores(model, batch)
        if labeled == 0:
            continue
        optimizer.zero_grad()
        (loss / labeled).backward()
        optimizer.step()
        seen, loss_sum, correct = seen + labeled, loss_sum + loss.item(), correct + right
        progress.set_postfix(loss=f"{loss_sum / seen:.4f}", accuracy=f"{correct / seen:.3f}",
                             lr=f"{learning_rate:.1e}", samples_per_s=f"{seen / (time.perf_counter() - start):.0f}")
    return {"loss": loss_sum / seen, "accuracy": correct / seen, "samples": seen}


def train_graph_scorer(meetings: list[GraphMeeting], settings: dict, turn_taking: bool, device: torch.device,
                       label: str) -> tuple[GraphScorer, list[dict]]:
    seed = training_seed(settings)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    training, validation = split_by_meeting(meetings, settings["validation_share"], rng)
    model = GraphScorer(settings["hidden"], settings["layers"], turn_taking)
    model.set_normalization(normalization(training))
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    epochs = settings["epochs"]
    history, best_loss, best_state = [], float("inf"), None
    for epoch in range(epochs):
        row = train_epoch(model, optimizer, training, settings["batch_size"], rng, device,
                          f"{label} epoch {epoch + 1}/{epochs}", settings["learning_rate"])
        row.update(epoch=epoch + 1, **validation_scores(model, validation, settings["batch_size"], device))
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
