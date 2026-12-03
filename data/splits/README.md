# Splits

The audio and reference labels of the four datasets, grouped by their role in the experiments. Every folder is self-contained and can be shared on its own.

## Layout

```
splits/
  train/  ami/  icsi/
  dev/    ami/  icsi/
  test/   ami/  icsi/  notsofar/  voxconverse/
```

Each dataset folder contains:

| Item | Content |
|---|---|
| `audio/<uri>.wav` | 16 kHz, mono, 16-bit WAV |
| `rttm/<uri>.rttm` | Reference speaker segments |
| `uem/<uri>.uem` | Region to score |
| `manifest.jsonl` | One line per recording. Paths are relative to the dataset folder. |
| `uris.txt` | Recording identifiers |

## Split files for sharing

`test/notsofar_split.json` and `test/voxconverse_split.json` describe these two test sets without their audio. Each recording entry gives its URI, the path of its audio in the original release (`source_audio`), its duration, the scoring region (`uem`) and the reference segments as `[start, end, speaker]`. The audio is downloaded from the source named in each file.

They are written, together with a `data.zip` that contains them and the full AMI and ICSI test folders, by:

```
python scripts/export_test_package.py
```

## Roles

The roles are defined in `configs/experiment.yaml`, the single source used by the organizing step, by the baselines and by our model.

| Role | Datasets | Use |
|---|---|---|
| `train` | AMI (136 meetings), ICSI (70 meetings) | Training our model only |
| `dev` | AMI (18 meetings), ICSI (2 meetings) | Tuning thresholds and the fusion weight, choosing checkpoints. Diart's thresholds are tuned here too, with the same search budget. |
| `test` | AMI (16), ICSI (3), NOTSOFAR-1 (129 meetings, 819 device recordings), VoxConverse (232) | Final results for every system, run once after all choices are fixed |

No system is tuned or trained on `test`. pyannote 3.1 and LS-EEND are run on `test` without tuning.

## Scoring protocol

- pyannote.metrics, no forgiveness collar, overlapping speech included, scored inside the UEM region.
- Reported: DER with false alarm, missed speech and speaker confusion; overlap DER; speaker-count error; latency and real-time factor.
- NOTSOFAR-1 lists each meeting once per device. Confidence intervals should group recordings by meeting (the URI prefix before the device name).

## Origin of the splits

The lists are fixed, with no random splitting. See the dataset pages under [../datasets/](../datasets/) for the source of each list and how the references were built.
