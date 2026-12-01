import argparse
from pathlib import Path

from dlstg.data.prepare import REGISTRY, prepare_dataset

DEFAULT_DATA_ROOT = Path("data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw datasets into the common prepared format.")
    parser.add_argument("datasets", nargs="*", help=f"any of {', '.join(sorted(REGISTRY))} (default: all)")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = parser.parse_args()
    unknown = sorted(set(args.datasets) - set(REGISTRY))
    if unknown:
        parser.error(f"unknown datasets: {', '.join(unknown)}")
    return args


def describe(name: str, split: str, recordings: list) -> str:
    hours = sum(r.duration for r in recordings) / 3600
    speakers = [r.num_speakers for r in recordings]
    span = f"{min(speakers)}-{max(speakers)}" if speakers else "-"
    return f"{name:12s} {split:6s} {len(recordings):5d} recordings {hours:7.1f} h  speakers {span}"


def main() -> None:
    args = parse_args()
    raw_root = args.data_root / "raw"
    prepared_root = args.data_root / "prepared"
    lines = []
    for name in args.datasets or sorted(REGISTRY):
        summary = prepare_dataset(name, raw_root, prepared_root, args.data_root)
        lines.extend(describe(name, split, recordings) for split, recordings in summary.items())
    print("\n".join(lines))


if __name__ == "__main__":
    main()
