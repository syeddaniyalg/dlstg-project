import numpy as np

ACTIVE = 0.5
TRANSITION_GAP = 2
INACTIVE_AFTER = 60.0
TIME_CAP = 600.0
NODE_FEATURES = ["speech share", "log time since last spoke", "last-step activity", "turn share", "inactive flag"]
EDGE_FEATURES = ["transition rate", "overlap rate", "log time since last transition"]


class GraphState:
    def __init__(self, n_slots: int, step: float):
        self.n = n_slots
        self.step = step
        self.t = 0
        self.exists = np.zeros(n_slots, bool)
        self.speech = np.zeros(n_slots)
        self.turns = np.zeros(n_slots)
        self.last_active = np.full(n_slots, -1)
        self.last_stop = np.full(n_slots, -10**9)
        self.prev = np.zeros(n_slots, bool)
        self.last_act = np.zeros(n_slots)
        self.stops = np.zeros(n_slots)
        self.trans = np.zeros((n_slots, n_slots))
        self.last_trans = np.full((n_slots, n_slots), -1)
        self.overlap = np.zeros((n_slots, n_slots))

    def update(self, activity) -> None:
        a = np.asarray(activity, dtype=float)
        on = a >= ACTIVE
        started, stopped = on & ~self.prev, ~on & self.prev
        self.exists |= on
        self.speech += a * self.step
        self.turns += started
        self.last_active[on] = self.t
        self.stops += stopped
        self.last_stop[stopped] = self.t
        recent = (self.t - self.last_stop) <= TRANSITION_GAP
        if started.any() and recent.any():
            pairs = np.outer(recent, started)
            self.trans += pairs
            self.last_trans[pairs] = self.t
        self.overlap += np.outer(on, on) * self.step
        self.prev, self.last_act = on, a
        self.t += 1

    def forget(self, slot: int) -> None:
        """Clear a slot whose speaker was removed, so that a later speaker in the slot starts without history."""
        for values, empty in ((self.exists, False), (self.speech, 0.0), (self.turns, 0.0), (self.last_active, -1),
                              (self.last_stop, -10**9), (self.prev, False), (self.last_act, 0.0), (self.stops, 0.0)):
            values[slot] = empty
        for values, empty in ((self.trans, 0.0), (self.last_trans, -1), (self.overlap, 0.0)):
            values[slot, :] = empty
            values[:, slot] = empty

    def features(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        secs_since = np.where(self.last_active >= 0, (self.t - 1 - self.last_active) * self.step, TIME_CAP)
        secs_since = np.minimum(secs_since, TIME_CAP)
        x = np.stack([
            self.speech / max(self.speech.sum(), 1e-6),
            np.log1p(secs_since),
            self.last_act,
            self.turns / max(self.turns.sum(), 1.0),
            (secs_since > INACTIVE_AFTER).astype(float),
        ], axis=1)
        rate = self.trans / np.maximum(self.stops, 1.0)[:, None]
        ovl = self.overlap / np.maximum(self.speech, 1e-6)[:, None]
        np.fill_diagonal(ovl, 0.0)
        since_tr = np.where(self.last_trans >= 0, (self.t - 1 - self.last_trans) * self.step, TIME_CAP)
        e = np.stack([rate, ovl, np.log1p(np.minimum(since_tr, TIME_CAP))], axis=2)
        return x.astype(np.float32), e.astype(np.float32), self.exists.copy()


def graph_sequence(table: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps, n = table.shape
    graph = GraphState(n, step)
    X = np.zeros((steps, n, len(NODE_FEATURES)), np.float32)
    E = np.zeros((steps, n, n, len(EDGE_FEATURES)), np.float32)
    M = np.zeros((steps, n), bool)
    for t in range(steps):
        X[t], E[t], M[t] = graph.features()
        graph.update(table[t])
    Y = (table >= ACTIVE).astype(np.float32)
    return X, E, M, Y
