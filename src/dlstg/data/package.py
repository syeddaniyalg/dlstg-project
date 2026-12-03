import json
import zipfile
from pathlib import Path

from tqdm import tqdm

from dlstg.data.prepare.annotations import read_rttm, read_uem
from dlstg.data.prepare.records import Recording, read_manifest

PROTOCOL = "pyannote.metrics, no collar, overlapping speech included, scored inside the UEM region"
NOTSOFAR_SOURCE = {
    "url": "https://huggingface.co/datasets/microsoft/NOTSOFAR",
    "subset": "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG",
    "reference": "utterance start and end times from gt_transcription.json",
}
VOXCONVERSE_SOURCE = {
    "audio": "https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_test_wav.zip",
    "labels": "https://github.com/joonson/voxconverse (version 0.3, test folder)",
    "reference": "official version 0.3 RTTM files",
}
STORED_SUFFIXES = {".wav"}


def segment_rows(rttm: Path) -> list[list]:
    return [[round(s.start, 3), round(s.end, 3), s.speaker] for s in read_rttm(rttm)]


def base_entry(recording: Recording, folder: Path) -> dict:
    start, end = read_uem(folder / recording.uem)
    return {
        "uri": recording.uri,
        "duration": recording.duration,
        "sample_rate": recording.sample_rate,
        "num_speakers": recording.num_speakers,
        "uem": [start, end],
        "segments": segment_rows(folder / recording.rttm),
    }


def device_file(meeting_dir: Path, device: str) -> str:
    devices = json.loads((meeting_dir / "devices.json").read_text(encoding="utf-8"))
    single_channel = [d for d in devices if not d["is_mc"] and not d["is_close_talk"]]
    match = next(d for d in single_channel if d["device_name"] == device)
    return match["wav_file_names"]


def notsofar_entry(recording: Recording, folder: Path, raw_subset: Path) -> dict:
    parts = recording.uri.split("_")
    meeting, device = "_".join(parts[:2]), "_".join(parts[2:])
    entry = base_entry(recording, folder)
    source = f"{meeting}/{device_file(raw_subset / meeting, device)}"
    return {"uri": entry.pop("uri"), "meeting": meeting, "device": device, "source_audio": source, **entry}


def voxconverse_entry(recording: Recording, folder: Path) -> dict:
    entry = base_entry(recording, folder)
    return {"uri": entry.pop("uri"), "source_audio": f"{recording.uri}.wav", **entry}


def split_document(dataset: str, source: dict, entries: list[dict]) -> dict:
    return {
        "dataset": dataset,
        "role": "test",
        "num_recordings": len(entries),
        "source": source,
        "protocol": PROTOCOL,
        "segment_format": "[start_seconds, end_seconds, speaker]",
        "recordings": entries,
    }


def write_notsofar_split(test_dir: Path, raw_subset: Path) -> Path:
    folder = test_dir / "notsofar"
    recordings = read_manifest(folder / "manifest.jsonl")
    entries = [notsofar_entry(r, folder, raw_subset) for r in tqdm(recordings, desc="notsofar split")]
    return write_json(test_dir / "notsofar_split.json", split_document("notsofar", NOTSOFAR_SOURCE, entries))


def write_voxconverse_split(test_dir: Path) -> Path:
    folder = test_dir / "voxconverse"
    recordings = read_manifest(folder / "manifest.jsonl")
    entries = [voxconverse_entry(r, folder) for r in tqdm(recordings, desc="voxconverse split")]
    return write_json(test_dir / "voxconverse_split.json", split_document("voxconverse", VOXCONVERSE_SOURCE, entries))


def write_json(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def package_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        files.extend(sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path])
    return files


def write_zip(archive: Path, files: list[Path], base: Path) -> None:
    with zipfile.ZipFile(archive, "w") as bundle:
        for file in tqdm(files, desc=f"zip {archive.name}", unit="file"):
            method = zipfile.ZIP_STORED if file.suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
            bundle.write(file, file.relative_to(base).as_posix(), compress_type=method)
