import os
import random
from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"
SPLITS_ROOT = DATA_ROOT / "splits"
MODELS_ROOT = PROJECT_ROOT / "models"
RESULTS_ROOT = PROJECT_ROOT / "results"
CONFIGS_ROOT = PROJECT_ROOT / "configs"


def configure_environment() -> None:
    os.environ.setdefault("HF_HUB_CACHE", str(MODELS_ROOT / "huggingface" / "hub"))
    os.environ.setdefault("TORCH_HOME", str(MODELS_ROOT / "torch"))


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy
        numpy.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
