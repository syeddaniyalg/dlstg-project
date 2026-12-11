import numpy as np
from scipy.spatial.distance import cdist

from dlstg.turntaking.graph import EDGE_FEATURES, GraphState
from dlstg.variant2.features import ACTIVE, NEW_FEATURES, PAIR_FEATURES, SpeakerState

SPEAKER_FEATURES = ["log seconds since speaker spoke", "speaker speech share", "log centroid updates",
                    "last-step activity", "turn share"]
VOICE_PAIR_FEATURES = ["overlap share", "embedding distance"]
SPEAKER_PAIR_FEATURES = list(EDGE_FEATURES)
GRAPH_NODE_COLUMNS = [2, 3]
INPUTS = {"voice": len(NEW_FEATURES), "speaker": len(SPEAKER_FEATURES), "pair": len(PAIR_FEATURES),
          "voice_pairs": len(VOICE_PAIR_FEATURES), "speaker_pairs": len(SPEAKER_PAIR_FEATURES)}


def speaker_features(state: SpeakerState, graph: GraphState) -> tuple[np.ndarray, np.ndarray]:
    nodes, edges, _ = graph.features()
    return np.concatenate([state.features(), nodes[:, GRAPH_NODE_COLUMNS]], axis=1), edges


def voice_pair_features(data: np.ndarray, voices: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    on = (data[:, voices] >= ACTIVE).astype(float)
    overlap = (on.T @ on) / np.maximum(on.sum(axis=0), 1.0)[:, None]
    distance = cdist(embeddings[voices], embeddings[voices], "cosine")
    features = np.stack([overlap, distance], axis=2)
    features[np.arange(len(voices)), np.arange(len(voices))] = 0.0
    return features
