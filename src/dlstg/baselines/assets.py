import os
from pathlib import Path

from tqdm import tqdm

from dlstg.data.transfer import download_file, extract_zip


def hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    from huggingface_hub import get_token
    return get_token()


def is_cached(repo_id: str) -> bool:
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id, local_files_only=True)
        return True
    except Exception:
        return False


def ensure_hf_models(repo_ids: list[str], token: str | None) -> None:
    from huggingface_hub import snapshot_download
    missing = [repo for repo in dict.fromkeys(repo_ids) if not is_cached(repo)]
    for repo in tqdm(missing, desc="download models", unit="model"):
        snapshot_download(repo, token=token)


def ensure_archive(url: str, archive: Path, destination: Path) -> None:
    download_file(url, archive)
    extract_zip(archive, destination)


def ensure_drive_file(file_id: str, target: Path) -> None:
    if target.exists():
        return
    import gdown
    target.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(target), quiet=False)
