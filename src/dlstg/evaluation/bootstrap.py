from pathlib import Path

import numpy as np
from pyannote.metrics.diarization import DiarizationErrorRate
from tqdm import tqdm

from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm, load_uem, scoring_region
from dlstg.settings import SEED

COMPONENTS = ("false alarm", "missed detection", "confusion", "total")
ERRORS = slice(0, 3)
CONFUSION, TOTAL = 2, 3
RESAMPLES = 10000
LEVEL = 0.95
MIN_FILES = 30


def file_components(item: EvalItem, rttm_dir: Path, scoring: dict) -> np.ndarray:
    reference = load_rttm(item.rttm, item.uri)
    hypothesis = load_rttm(Path(rttm_dir) / f"{item.uri}.rttm", item.uri)
    region = scoring_region(reference, hypothesis, load_uem(item.uem, item.uri), scoring["use_uem"])
    metric = DiarizationErrorRate(collar=scoring["collar"], skip_overlap=scoring["skip_overlap"])
    detail = metric(reference, hypothesis, uem=region, detailed=True)
    return np.array([detail[name] for name in COMPONENTS])


def system_components(items: list[EvalItem], rttm_dir: Path, scoring: dict, label: str) -> np.ndarray:
    return np.stack([file_components(item, rttm_dir, scoring) for item in tqdm(items, desc=label, unit="file")])


def rates(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    total = np.maximum(sums[..., TOTAL], 1e-9)
    return 100 * sums[..., ERRORS].sum(axis=-1) / total, 100 * sums[..., CONFUSION] / total


def resampled_sums(components: np.ndarray, picks: np.ndarray) -> np.ndarray:
    return components[picks].sum(axis=1)


def draw_picks(strata: np.ndarray, resamples: int, rng: np.random.Generator) -> list[np.ndarray]:
    picks = []
    for stratum in np.unique(strata):
        members = np.flatnonzero(strata == stratum)
        picks.append(members[rng.integers(0, len(members), size=(resamples, len(members)))])
    return picks


def paired_bootstrap(reference: np.ndarray, candidate: np.ndarray, strata: np.ndarray,
                     resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    if reference.shape != candidate.shape or len(reference) != len(strata):
        raise ValueError("paired bootstrap needs the same files for both systems")
    picks = draw_picks(strata, resamples, np.random.default_rng(seed))
    reference_sums = sum(resampled_sums(reference, p) for p in picks)
    candidate_sums = sum(resampled_sums(candidate, p) for p in picks)
    der_ref, conf_ref = rates(reference_sums)
    der_cand, conf_cand = rates(candidate_sums)
    der_point_ref, conf_point_ref = rates(reference.sum(axis=0))
    der_point_cand, conf_point_cand = rates(candidate.sum(axis=0))
    der_diff, conf_diff = der_cand - der_ref, conf_cand - conf_ref
    tail = 100 * (1 - LEVEL) / 2
    return {
        "files": len(reference),
        "few_files": len(reference) < MIN_FILES,
        "der_reference": der_point_ref,
        "der_candidate": der_point_cand,
        "der_difference": der_point_cand - der_point_ref,
        "der_ci_low": np.percentile(der_diff, tail),
        "der_ci_high": np.percentile(der_diff, 100 - tail),
        "confusion_difference": conf_point_cand - conf_point_ref,
        "confusion_ci_low": np.percentile(conf_diff, tail),
        "confusion_ci_high": np.percentile(conf_diff, 100 - tail),
        "share_candidate_better": float(np.mean(der_diff < 0)),
    }
