from pathlib import Path

from dlstg.data.prepare import ami, icsi, notsofar, voxconverse
from dlstg.data.prepare.writer import prepare_split

REGISTRY = {module.NAME: module for module in (ami, icsi, notsofar, voxconverse)}


def prepare_dataset(name: str, raw_root: Path, prepared_root: Path, data_root: Path) -> dict:
    module = REGISTRY[name]
    out_dir = Path(prepared_root) / name
    summary = {}
    for split in module.SPLITS:
        recordings = prepare_split(module.items(raw_root, split), name, split, out_dir, data_root)
        summary[split] = recordings
    return summary
