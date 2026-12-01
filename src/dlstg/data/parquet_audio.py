import io
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

from dlstg.data.transfer import get_with_retries

WAV_MAGIC = b"RIFF"


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        response = get_with_retries(url, {"Range": "bytes=0-0"})
        self.url = response.url
        self.size = int(response.headers["Content-Range"].split("/")[1])
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        self.position = bases[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        length = min(len(buffer), self.size - self.position)
        if length <= 0:
            return 0
        byte_range = f"bytes={self.position}-{self.position + length - 1}"
        data = get_with_retries(self.url, {"Range": byte_range}).content
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def remote_audio_records(url: str) -> list[dict]:
    reader = io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 16)
    return pq.ParquetFile(reader).read(columns=["audio.path"]).column("audio").to_pylist()


def audio_names(url: str) -> list[str]:
    return [Path(record["path"]).name for record in remote_audio_records(url)]


def write_audio(shard: Path, out_dir: Path, wanted: set[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = pq.ParquetFile(shard).iter_batches(batch_size=1, columns=["audio"])
    for batch in tqdm(batches, desc=f"unpack {shard.name}", leave=False):
        for record in batch.column(0).to_pylist():
            save_record(record, out_dir, wanted)


def save_record(record: dict, out_dir: Path, wanted: set[str]) -> None:
    name = Path(record["path"]).name
    target = out_dir / name
    if name not in wanted or target.exists():
        return
    if not record["bytes"].startswith(WAV_MAGIC):
        raise ValueError(f"{name} is not stored as WAV bytes")
    target.write_bytes(record["bytes"])
