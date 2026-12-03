import shutil
from dataclasses import replace
from pathlib import Path

from tqdm import tqdm

from dlstg.data.prepare.records import Recording, read_manifest, write_list, write_manifest
from dlstg.experiment import Experiment


def move_audio(source: Path, target: Path) -> None:
    if target.exists():
        return
    if not source.exists():
        raise FileNotFoundError(f"audio missing in both places: {source} and {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))


def copy_label(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def organize_recording(recording: Recording, data_root: Path, out_dir: Path) -> Recording:
    audio = f"audio/{recording.uri}.wav"
    rttm = f"rttm/{recording.uri}.rttm"
    uem = f"uem/{recording.uri}.uem"
    move_audio(data_root / recording.audio, out_dir / audio)
    copy_label(data_root / recording.rttm, out_dir / rttm)
    copy_label(data_root / recording.uem, out_dir / uem)
    return replace(recording, audio=audio, rttm=rttm, uem=uem)


def organize_dataset(data_root: Path, splits_root: Path, role: str, dataset: str, split: str) -> list[Recording]:
    manifest = data_root / "prepared" / dataset / "manifests" / f"{split}.jsonl"
    out_dir = splits_root / role / dataset
    recordings = read_manifest(manifest)
    progress = tqdm(recordings, desc=f"{role}/{dataset}", unit="rec")
    organized = [organize_recording(r, data_root, out_dir) for r in progress]
    write_manifest(out_dir / "manifest.jsonl", organized)
    write_list(out_dir / "uris.txt", [r.uri for r in organized])
    return organized


def organize_all(data_root: Path, experiment: Experiment) -> dict:
    return {
        (role, dataset): organize_dataset(Path(data_root), experiment.splits_root, role, dataset, split)
        for role, datasets in experiment.roles().items()
        for dataset, split in datasets.items()
    }
