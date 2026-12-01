from functools import partial
from pathlib import Path

from tqdm import tqdm

from dlstg.data.parquet_audio import audio_names, write_audio
from dlstg.data.sources.base import Task, dataset_dir, hf_file_url, hf_tree_url
from dlstg.data.transfer import fetch_json_pages, fetch_text

NAME = "ami"
SPLITS = ("train", "dev", "test")
AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{meeting}/audio/{meeting}.Mix-Headset.wav"
SETUP_REPO = "https://github.com/BUTSpeechFIT/AMI-diarization-setup"
SETUP_ARCHIVE = f"{SETUP_REPO}/archive/refs/heads/main.zip"
SETUP_LIST = "https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/main/lists/{split}.meetings.txt"
HF_REPO = "diarizers-community/ami"
HF_CONFIG = "ihm"


def meetings(split: str) -> list[str]:
    text = fetch_text(SETUP_LIST.format(split=split))
    return [line.strip() for line in text.splitlines() if line.strip()]


def audio_dir(root: Path) -> Path:
    return dataset_dir(root, NAME) / "audio"


def setup_task(root: Path) -> Task:
    base = dataset_dir(root, NAME)
    return Task(SETUP_ARCHIVE, base / "archives" / "AMI-diarization-setup.zip", base / "setup")


def audio_tasks(root: Path) -> list[Task]:
    names = [meeting for split in SPLITS for meeting in meetings(split)]
    return [Task(AUDIO_URL.format(meeting=m), audio_dir(root) / f"{m}.Mix-Headset.wav") for m in names]


def plan(root: Path) -> list[Task]:
    return [setup_task(root), *audio_tasks(root)]


def shard_urls() -> list[str]:
    entries = fetch_json_pages(hf_tree_url(HF_REPO, HF_CONFIG))
    paths = [e["path"] for e in entries if e["path"].endswith(".parquet")]
    return [hf_file_url(HF_REPO, p) for p in sorted(paths)]


def shards_with(wanted: set[str]) -> list[str]:
    urls = tqdm(shard_urls(), desc="index ami shards", leave=False)
    return [url for url in urls if wanted & set(audio_names(url))]


def unpack_shard(out_dir: Path, wanted: set[str], shard: Path) -> None:
    write_audio(shard, out_dir, wanted)
    shard.unlink()


def recover(root: Path, failed: list[Task]) -> list[Task]:
    wanted = {task.target.name for task in failed if task.target.suffix == ".wav"}
    if not wanted:
        return []
    shard_dir = dataset_dir(root, NAME) / "archives" / "hf"
    unpack = partial(unpack_shard, audio_dir(root), wanted)
    return [Task(url, shard_dir / url.rsplit("/", 1)[-1], postprocess=unpack) for url in shards_with(wanted)]
