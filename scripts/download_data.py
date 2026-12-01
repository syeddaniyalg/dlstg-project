import argparse
from pathlib import Path

from dlstg.data.download import describe_plan, download_dataset
from dlstg.data.sources import REGISTRY

DEFAULT_ROOT = Path("data/raw")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download diarization datasets.")
    parser.add_argument("datasets", nargs="+", choices=sorted(REGISTRY))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def show_plan(name: str, root: Path) -> None:
    lines = describe_plan(name, root)
    print(f"{name}: {len(lines)} files")
    for line in lines:
        print(f"  {line}")


def show_missing(name: str, missing: list[str]) -> None:
    if not missing:
        print(f"{name}: complete")
        return
    print(f"{name}: {len(missing)} items could not be downloaded")
    for item in missing:
        print(f"  {item}")


def main() -> None:
    args = parse_args()
    for name in args.datasets:
        if args.dry_run:
            show_plan(name, args.root)
        else:
            show_missing(name, download_dataset(name, args.root))


if __name__ == "__main__":
    main()
