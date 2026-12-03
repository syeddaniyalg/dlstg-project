import argparse
from pathlib import Path

from dlstg.data.package import package_files, write_notsofar_split, write_voxconverse_split, write_zip

DEFAULT_DATA_ROOT = Path("data")
DEFAULT_ARCHIVE = Path("data.zip")
FULL_FOLDERS = ("ami", "icsi")
NOTSOFAR_SUBSET = "raw/notsofar/240825.1_eval_full_with_GT/MTG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package the test sets for external evaluation.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_dir = args.data_root / "splits" / "test"
    split_files = [
        write_notsofar_split(test_dir, args.data_root / NOTSOFAR_SUBSET),
        write_voxconverse_split(test_dir),
    ]
    contents = [test_dir / name for name in FULL_FOLDERS] + split_files
    files = package_files(contents)
    write_zip(args.archive, files, args.data_root.parent)
    print(f"{args.archive}: {len(files)} files")


if __name__ == "__main__":
    main()
