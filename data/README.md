# Data

Four corpora are used. AMI and ICSI provide the training and development data, and all four provide test data. Every recording is converted to one format: a single-channel 16 kHz WAV file, a reference RTTM file (one line per speech segment and speaker) and a UEM file (the scored region). In this study every UEM covers the whole recording.

## Corpora

| Corpus | Condition | Source used by the code | Role |
|---|---|---|---|
| AMI | Headset mix (`Mix-Headset`) | Edinburgh AMI mirror; split lists and `only_words` references from the BUT AMI diarization setup | train, dev, test |
| ICSI | `interaction` mix | Edinburgh ICSI mirror; references built from the segment files of the ICSI core NXT annotations | train, dev, test |
| NOTSOFAR-1 | Far-field meetings, single-channel devices | Hugging Face `microsoft/NOTSOFAR`, evaluation set `240825.1_eval_full_with_GT`; references from the utterance start and end times | test |
| VoxConverse | Broadcast and online video | Audio from the Oxford VGG release; references from the official repository (`joonson/voxconverse`, master branch) | test |

When a file cannot be fetched from the Edinburgh mirrors, the code falls back to a Hugging Face copy (`diarizers-community/ami` for AMI, `aaronyee/icsi-meeting-corpus` for ICSI). The sources are defined in `src/dlstg/data/sources/`, and the conversion to the common format in `src/dlstg/data/prepare/`. Licences and citations are listed in [../references/README.md](../references/README.md).

## Splits

| Corpus | Train | Dev | Test |
|---|---|---|---|
| AMI | 136 | 18 | 16 |
| ICSI | 70 | 2 | 3 |
| NOTSOFAR-1 | | | 129 meetings |
| VoxConverse | | | 232 |

- AMI follows the meeting lists of the BUT AMI diarization setup.
- ICSI is split by meeting with the fixed lists in `src/dlstg/data/sources/icsi.py`, so no meeting appears in two roles.
- NOTSOFAR-1 lists 819 single-channel device recordings in `data/splits/test/notsofar/`. The setting `notsofar_devices: first` in `configs/experiment.yaml` keeps the first device of each meeting, which gives 129 recordings.
- The test set totals 380 recordings and 69 hours of audio.

The roles are verified to be disjoint before every experiment (`assert_disjoint` in `src/dlstg/experiment.py`).

## Layout

```
data/
  raw/                      downloaded archives and audio (not tracked)
  prepared/                 per-corpus manifests in the common format (not tracked, rebuilt by the scripts)
  splits/<role>/<corpus>/
    manifest.jsonl          one line per recording: audio, RTTM and UEM paths, duration, speakers
    uris.txt                recording identifiers of the role
    rttm/, uem/             reference labels and scored regions
    audio/                  WAV files (not tracked)
```

Only the manifests, identifier lists, RTTM and UEM files are tracked, so the exact splits are fixed by the repository. The audio must be downloaded with the scripts described in [../scripts/README.md](../scripts/README.md).
