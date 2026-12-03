from pathlib import Path

from tqdm import tqdm

from dlstg.data.prepare.annotations import valid_segments, write_rttm, write_uem
from dlstg.data.prepare.records import Item, Recording, audio_info, relative, write_list, write_manifest


def locate_audio(item: Item, dataset: str, data_root: Path) -> Path:
    if item.audio.exists():
        return item.audio
    organized = sorted(Path(data_root).glob(f"splits/*/{dataset}/audio/{item.uri}.wav"))
    return organized[0] if organized else item.audio


def prepare_item(item: Item, dataset: str, split: str, out_dir: Path, data_root: Path) -> Recording:
    audio = locate_audio(item, dataset, data_root)
    duration, sample_rate = audio_info(audio)
    segments = valid_segments(item.segments, duration)
    rttm_path = out_dir / "rttm" / split / f"{item.uri}.rttm"
    uem_path = out_dir / "uem" / split / f"{item.uri}.uem"
    write_rttm(rttm_path, item.uri, segments)
    write_uem(uem_path, item.uri, item.uem or (0.0, duration))
    return Recording(
        uri=item.uri,
        dataset=dataset,
        split=split,
        audio=relative(audio, data_root),
        rttm=relative(rttm_path, data_root),
        uem=relative(uem_path, data_root),
        duration=round(duration, 3),
        sample_rate=sample_rate,
        num_speakers=len({s.speaker for s in segments}),
        num_segments=len(segments),
    )


def prepare_split(items: list[Item], dataset: str, split: str, out_dir: Path, data_root: Path) -> list[Recording]:
    progress = tqdm(items, desc=f"{dataset}/{split}", unit="rec")
    recordings = [prepare_item(item, dataset, split, out_dir, data_root) for item in progress]
    write_manifest(out_dir / "manifests" / f"{split}.jsonl", recordings)
    write_list(out_dir / "lists" / f"{split}.txt", [r.uri for r in recordings])
    return recordings
