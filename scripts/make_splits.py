import argparse
import csv
import random
import re
import wave
from collections import defaultdict
from pathlib import Path

DATASETS = ["ami", "icsi", "voxconverse", "notsofar"]

def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Combine prepared datasets and split them into train/test.")
  parser.add_argument("datasets", nargs="*", default=DATASETS)
  parser.add_argument("--data-root", type=Path, default=Path("data"))
  parser.add_argument("--train-frac", type=float, default=0.6)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--out", type=Path, default=Path("data/splits/combined_60_40.csv"))
  return parser.parse_args()


def group_key(dataset: str, uri: str) -> str:
  if dataset == "ami":
    match = re.match(r"([A-Z]{2}\d{4})[a-d]", uri)
    return match.group(1) if match else uri
  if dataset == "notsofar":
    match = re.match(r"(MTG_\d+)", uri)
    if match:
      return match.group(1)
    else:
      return uri
  return uri

def wav_duration(path: Path) -> float:
  with wave.open(str(path)) as reader:
    return reader.getnframes() / reader.getframerate()


def find_recordings(prepared: Path, dataset: str) -> list[dict]:
  rows = []
  for audio in sorted((prepared / dataset).rglob("*.wav")):
    rttm = audio.with_suffix(".rttm")
    if not rttm.exists():
      found = list((prepared / dataset).rglob(f"{audio.stem}.rttm"))
      rttm = found[0] if found else None
    if rttm is None:
      print(f"no reference for {audio.name}, skipped")
      continue
    rows.append({"dataset": dataset, "uri": audio.stem, "group": group_key(dataset, audio.stem),
      "duration": wav_duration(audio), "audio": str(audio), "rttm": str(rttm)})
    return rows


def split_dataset(rows: list[dict], train_frac: float, rng: random.Random) -> None:
  groups = defaultdict(list)
  for row in rows:
    groups[row["group"]].append(row)
  keys = sorted(groups)
  rng.shuffle(keys)
  total = sum(r["duration"] for r in rows)
  train_hours = 0.0
  for key in keys:
    hours = sum(r["duration"] for r in groups[key])
    split = "train" if train_hours + hours / 2 <= train_frac * total else "test"
    if split == "train":
      train_hours += hours
    for row in groups[key]:
      row["split"] = split


def main() -> None:
  args = parse_args()
  rng = random.Random(args.seed)
  prepared = args.data_root / "prepared"
  all_rows = []
  for dataset in args.datasets:
    rows = find_recordings(prepared, dataset)
    if not rows:
      print(f"{dataset}: no prepared recordings found, skipped")
      continue
    split_dataset(rows, args.train_frac, rng)
    all_rows.extend(rows)

  args.out.parent.mkdir(parents=True, exist_ok=True)
  fields = ["dataset", "uri", "group", "split", "duration", "audio", "rttm"]
  with open(args.out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(all_rows)

  print(f"{'dataset':12s} {'split':6s} {'files':>6s} {'hours':>7s}")
  for dataset in args.datasets:
    for split in ("train", "test"):
      part = [r for r in all_rows if r["dataset"] == dataset and r["split"] == split]
      if part:
        print(f"{dataset:12s} {split:6s} {len(part):6d} {sum(r['duration'] for r in part)/3600:7.1f}")
  print(f"written to {args.out}")

if __name__ == "__main__":
  main()
