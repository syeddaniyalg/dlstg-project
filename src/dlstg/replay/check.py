import json
from pathlib import Path

from dlstg.evaluation.data import EvalItem
from dlstg.replay.cache import FrontendCache


def differing_outputs(items: list[EvalItem], cache: FrontendCache, out_dir: Path) -> list[str]:
    differing = []
    for item in items:
        replayed = (out_dir / "rttm" / f"{item.uri}.rttm").read_text()
        if replayed != cache.output_path(item).read_text():
            differing.append(item.uri)
    return differing


def reference_scores(reference_root: Path, role: str, dataset: str, summary: dict) -> dict:
    path = Path(reference_root) / role / dataset / "scores.json"
    if not path.exists():
        raise FileNotFoundError(f"no reference scores at {path}")
    reference = json.loads(path.read_text())
    for key in ("experiment", "split", "seed"):
        if reference[key] != summary[key]:
            raise ValueError(f"reference {path} has another {key}: {reference[key]} != {summary[key]}")
    return reference
