import numpy as np

PAIR_FEATURES = ["distance", "gap to best distance", "is closest", "continuity",
                 "log seconds since speaker spoke", "speaker speech share", "log centroid updates"]
NEW_FEATURES = ["best distance", "gap from best to second distance", "best continuity", "voice activity",
                "voice newest activity", "voice overlap", "log known speakers"]
ACTIVE = 0.5
TIME_CAP = 600.0
NO_SECOND = 2.0


class SpeakerState:
    def __init__(self, num_speakers: int, step: float):
        self.step = step
        self.t = 0
        self.speech = np.zeros(num_speakers)
        self.last_active = np.full(num_speakers, -1)
        self.updates = np.zeros(num_speakers)

    def observe(self, newest_activity: np.ndarray, updated: list[int]) -> None:
        self.speech += newest_activity * self.step
        self.last_active[newest_activity >= ACTIVE] = self.t
        for speaker in updated:
            self.updates[speaker] += 1
        self.t += 1

    def forget(self, speaker: int) -> None:
        self.speech[speaker] = 0.0
        self.last_active[speaker] = -1
        self.updates[speaker] = 0.0

    def features(self) -> np.ndarray:
        seconds = np.where(self.last_active >= 0, (self.t - 1 - self.last_active) * self.step, TIME_CAP)
        share = self.speech / max(self.speech.sum(), 1e-6)
        return np.stack([np.log1p(np.minimum(seconds, TIME_CAP)), share, np.log1p(self.updates)], axis=1)


def best_two(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(distances, axis=1)
    best = ordered[:, 0]
    second = ordered[:, 1] if distances.shape[1] > 1 else np.full(len(best), best + NO_SECOND)
    return best, second


def pair_features(distances: np.ndarray, continuity: np.ndarray, speaker_features: np.ndarray) -> np.ndarray:
    best, _ = best_two(distances)
    voices, speakers = distances.shape
    shared = np.broadcast_to(speaker_features[None, :, :], (voices, speakers, speaker_features.shape[1]))
    columns = [distances, distances - best[:, None], (distances <= best[:, None]).astype(float), continuity]
    return np.concatenate([np.stack(columns, axis=2), shared], axis=2)


def voice_overlap(data: np.ndarray, voices: np.ndarray) -> np.ndarray:
    on = data >= ACTIVE
    others = on.sum(axis=1, keepdims=True) - on
    spoken = on[:, voices].sum(axis=0)
    together = (on[:, voices] & (others[:, voices] > 0)).sum(axis=0)
    return np.where(spoken > 0, together / np.maximum(spoken, 1), 0.0)


def new_features(distances: np.ndarray, continuity: np.ndarray, data: np.ndarray, voices: np.ndarray,
                 newest: int) -> np.ndarray:
    best, second = best_two(distances)
    activity = data[:, voices].mean(axis=0)
    recent = data[-newest:, voices].mean(axis=0)
    known = np.full(len(voices), np.log1p(distances.shape[1]))
    columns = [best, second - best, continuity.max(axis=1), activity, recent, voice_overlap(data, voices), known]
    return np.stack(columns, axis=1)
