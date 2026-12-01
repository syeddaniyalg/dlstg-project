# Data

This folder holds the datasets used in the project. Downloaded and prepared files are kept out of version control. Only the documentation is tracked.

## Layout

```
data/
  datasets/<name>/README.md         description of each dataset
  raw/<name>/                       files as downloaded
  prepared/<name>/                  the common format, built from raw/
    manifests/<split>.jsonl         one line per recording
    lists/<split>.txt               recording identifiers (URIs)
    rttm/<split>/<uri>.rttm         reference speaker segments
    uem/<split>/<uri>.uem           region to score
```

Audio is not copied. Each manifest line points to the audio file in `raw/`. Paths in the manifests are relative to `data/`.

## Manifest fields

| Field | Meaning |
|---|---|
| `uri` | Recording identifier, also used inside the RTTM and UEM files |
| `dataset`, `split` | Dataset name and split |
| `audio`, `rttm`, `uem` | Paths relative to `data/` |
| `duration`, `sample_rate` | Read from the WAV header |
| `num_speakers`, `num_segments` | Counted from the reference |

## Download

Install the package once from the project root, and again whenever the dependencies change:

```
pip install -e .
```

Show what would be downloaded, without downloading anything:

```
python scripts/download_data.py ami icsi voxconverse notsofar --dry-run
```

Download one or more datasets:

```
python scripts/download_data.py ami icsi
```

Files that already exist are skipped, and interrupted downloads resume. When a server is busy (for example, error 503), each file is retried four times with growing waits. If a file still fails, it is taken from a fallback source where one exists (see the dataset pages). Files that cannot be obtained are listed at the end, and the run continues. The target folder can be changed with `--root`.

Files can also be downloaded by hand and placed at the paths shown by `--dry-run`.

## Preparation

Convert all datasets, or only the ones named:

```
python scripts/prepare_data.py
python scripts/prepare_data.py ami icsi
```

Preparation only reads `raw/` and rewrites `prepared/`, so it can be run again at any time. It prints the number of recordings, hours and speakers per split.

Reference segments are sorted, clipped to the length of the audio, and dropped if they become empty. Clipping affects two recordings: AMI `TS3007c` (4 segments run up to 10 s past the audio) and ICSI `Bro025` (one segment ends at 4245 s in a 2123 s recording).

## Datasets

- **AMI**: meetings with mostly 4 speakers. Used for training, tuning and the main test. See [datasets/ami/README.md](datasets/ami/README.md).
- **ICSI**: meetings with 3 to 10 speakers. Used for training and testing. See [datasets/icsi/README.md](datasets/icsi/README.md).
- **NOTSOFAR-1**: short meetings with 3 to 7 speakers in the evaluation set used here, recorded with distant devices. Used for testing only. See [datasets/notsofar/README.md](datasets/notsofar/README.md).
- **VoxConverse**: broadcast and debate recordings with 1 to 21 speakers. Used for testing only. See [datasets/voxconverse/README.md](datasets/voxconverse/README.md).
