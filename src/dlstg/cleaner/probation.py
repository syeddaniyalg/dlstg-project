import numpy as np
from pyannote.core import SlidingWindowFeature
from scipy.spatial.distance import cdist

DROP, MERGE = "drop", "merge"
MODES = (DROP, MERGE)


def newest_speech(data: np.ndarray, threshold: float, step: float, duration: float) -> np.ndarray:
    newest = max(1, int(round(data.shape[0] * step / duration)))
    return (data[-newest:] >= threshold).mean(axis=0) * step


class SpeakerCleaner:
    def __init__(self, clustering, confirm: float, mode: str, expire: float, step: float, duration: float):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if confirm < 0 or expire <= 0:
            raise ValueError("confirm must be at least 0 and expire above 0")
        self.clustering = clustering
        self.confirm, self.mode, self.expire = confirm, mode, expire
        self.step, self.duration = step, duration
        self.t = 0
        self.pending: dict[int, list[float]] = {}
        self.removed = 0

    def __call__(self, segmentation: SlidingWindowFeature, embeddings) -> SlidingWindowFeature:
        inner = self.clustering
        before = set(inner.active_centers) if inner.centers is not None else set()
        assigned = inner(segmentation, embeddings)
        for center in sorted(set(inner.active_centers) - before):
            self.pending[center] = [0.0, self.t]
        self.observe(newest_speech(assigned.data, inner.tau_active, self.step, self.duration))
        data = self.hide_pending(assigned.data)
        self.prune()
        self.t += 1
        return SlidingWindowFeature(data, assigned.sliding_window)

    def observe(self, speech: np.ndarray) -> None:
        for center in list(self.pending):
            talk = self.pending[center]
            if speech[center] > 0:
                talk[0] += speech[center]
                talk[1] = self.t
            if talk[0] >= self.confirm:
                del self.pending[center]

    def confirmed(self) -> list[int]:
        return sorted(c for c in self.clustering.active_centers if c not in self.pending)

    def hide_pending(self, data: np.ndarray) -> np.ndarray:
        if not self.pending:
            return data
        data = data.copy()
        confirmed = self.confirmed()
        centers = self.clustering.centers
        for center in sorted(self.pending):
            if self.mode == MERGE and confirmed:
                distances = cdist(centers[center][None, :], centers[confirmed], "cosine")[0]
                target = confirmed[int(np.argmin(distances))]
                data[:, target] = np.maximum(data[:, target], data[:, center])
            data[:, center] = 0.0
        return data

    def prune(self) -> None:
        inner = self.clustering
        for center, (_, last) in list(self.pending.items()):
            if (self.t - last) * self.step >= self.expire:
                del self.pending[center]
                inner.active_centers.discard(center)
                inner.centers[center] = 0.0
                forget = getattr(inner, "forget", None)
                if forget is not None:
                    forget(center)
                self.removed += 1
