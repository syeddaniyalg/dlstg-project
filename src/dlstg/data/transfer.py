import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

CHUNK_SIZE = 1 << 20
TIMEOUT = 60
ATTEMPTS = 4
BACKOFF_SECONDS = 5
RETRY_STATUS = {429, 500, 502, 503, 504}


class DownloadError(RuntimeError):
    pass


def get_with_retries(url: str, headers: dict | None = None) -> requests.Response:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = requests.get(url, headers=headers, timeout=TIMEOUT)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt == ATTEMPTS or not is_retryable(error):
                raise
            time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))


def fetch_text(url: str, headers: dict | None = None) -> str:
    return get_with_retries(url, headers).text


def fetch_json_pages(url: str, headers: dict | None = None) -> list:
    items = []
    while url:
        response = get_with_retries(url, headers)
        items.extend(response.json())
        url = response.links.get("next", {}).get("url")
    return items


def download_with_mirrors(urls: tuple[str, ...], target: Path, headers: dict | None = None) -> None:
    if target.exists():
        return
    errors = []
    for url in urls:
        try:
            download_with_retries(url, target, headers)
            return
        except requests.RequestException as error:
            errors.append(f"{url}: {error}")
    raise DownloadError("; ".join(errors))


def download_with_retries(url: str, target: Path, headers: dict | None = None) -> None:
    for attempt in range(1, ATTEMPTS + 1):
        try:
            download_file(url, target, headers)
            return
        except requests.RequestException as error:
            if attempt == ATTEMPTS or not is_retryable(error):
                raise
            time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))


def is_retryable(error: requests.RequestException) -> bool:
    if isinstance(error, requests.HTTPError):
        return error.response is not None and error.response.status_code in RETRY_STATUS
    return isinstance(error, (requests.ConnectionError, requests.Timeout))


def download_file(url: str, target: Path, headers: dict | None = None) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    request_headers = dict(headers or {})
    if offset:
        request_headers["Range"] = f"bytes={offset}-"
    with requests.get(url, headers=request_headers, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            offset = 0
        _write_stream(response, partial, offset, target.name)
    partial.replace(target)


def _write_stream(response: requests.Response, partial: Path, offset: int, label: str) -> None:
    total = int(response.headers.get("Content-Length", 0)) + offset
    mode = "ab" if offset else "wb"
    with open(partial, mode) as handle, tqdm(
        total=total or None,
        initial=offset,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=label,
        leave=False,
    ) as bar:
        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
            handle.write(chunk)
            bar.update(len(chunk))


def extract_zip(archive: Path, destination: Path) -> None:
    marker = destination / ".extracted"
    if marker.exists():
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in tqdm(bundle.infolist(), desc=f"extract {archive.name}", leave=False):
            bundle.extract(member, destination)
    marker.touch()
