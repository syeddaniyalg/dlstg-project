# Baseline Evaluation

This page describes how the baseline systems were evaluated and reports their results. All baselines use their released pretrained models; none of them is trained in this project. The evaluation was run on 3 December 2026 on an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB).

## 1. Purpose

The baselines define the reference points for our model:

- **Online baseline (diart).** The same online setting and the same front end as our model, with identity decided by voice similarity only. A gain over diart is the main result of the study.
- **Offline references (pyannote 3.1 and the turn-based system).** Systems that see the whole recording. They show how far an online system is from offline performance.

None of the baselines uses a graph over speakers or turn-taking relations. This is the property our model adds.

## 2. Systems

The systems are defined in `configs/baselines.yaml`. The roles, the front end and the scoring are fixed in `configs/experiment.yaml` and are shared with our model (see [../configs/README.md](../configs/README.md)).

| Name | Type | Method | Pretrained models |
|---|---|---|---|
| `diart` | Online | Rolling 5 s buffer updated every 0.5 s, latency 5 s. Local segmentation, overlap-aware embeddings and incremental clustering against speaker centroids. Thresholds are the AMI values published in the diart repository (`tau_active` 0.507, `rho_update` 0.006, `delta_new` 1.057). | `pyannote/segmentation`, `pyannote/embedding` |
| `pyannote` | Offline | Pipeline `pyannote/speaker-diarization-3.1`: segmentation, embeddings and agglomerative clustering over the whole recording. Used as the upper reference. | `pyannote/segmentation-3.0`, `pyannote/wespeaker-voxceleb-resnet34-LM` |
| `turn_spectral` | Offline | Re-implementation inspired by Turn-to-Diarize: speech detection, speaker-change detection on sliding embeddings, and constrained spectral clustering with the Turn-to-Diarize preset of the `spectralcluster` package. The published Turn-to-Diarize model is not public. | `pyannote/segmentation-3.0`, `pyannote/embedding` |
| `lseend` | Online | LS-EEND (IEEE TASLP 2025) with the authors' AMI checkpoint. Optional and not run (see Section 8). | `ami.ckpt` from the authors |

The pyannote pipeline `community-1` was not used. It requires pyannote.audio 4, which requires torch 2.8 or newer and numpy 2, while diart requires numpy below 2.

## 3. Evaluation protocol

| Item | Setting |
|---|---|
| Data | The `test` role of `data/splits/`: AMI (16 meetings), ICSI (3 meetings), NOTSOFAR-1 (129 meetings, one device per meeting), VoxConverse (232 recordings) |
| Audio | 16 kHz, mono |
| Scoring | pyannote.metrics, no forgiveness collar, overlapping speech included, scored inside the UEM region of each recording |
| Metrics | DER, split into false alarm, missed speech and speaker confusion; overlap DER on regions with two or more reference speakers; mean absolute speaker-count error; real-time factor (RTF), the processing time divided by the audio duration |
| Control | Every result stores a fingerprint of the shared settings, the seed (42) and the recording list. All results below share the fingerprint `017ef576b5c9`. |

## 4. Results

### 4.1 Diarization error rate

DER in percent, lower is better.

| Dataset | Recordings | diart (online) | turn_spectral (offline) | pyannote 3.1 (offline) |
|---|---|---|---|---|
| AMI | 16 | 31.53 | 24.88 | **18.81** |
| ICSI | 3 | 47.20 | 36.11 | **30.95** |
| NOTSOFAR-1 | 129 | 49.96 | 40.44 | **32.99** |
| VoxConverse | 232 | 30.09 | 21.71 | **11.18** |

### 4.2 Error components

False alarm / missed speech / speaker confusion, in percent.

| Dataset | diart | turn_spectral | pyannote 3.1 |
|---|---|---|---|
| AMI | 3.66 / 11.36 / 16.51 | 2.51 / 17.36 / 5.00 | 3.58 / 9.52 / 5.70 |
| ICSI | 9.60 / 18.30 / 19.31 | 8.70 / 20.99 / 6.42 | 10.04 / 15.86 / 5.06 |
| NOTSOFAR-1 | 2.77 / 23.09 / 24.10 | 0.87 / 30.63 / 8.94 | 1.68 / 18.19 / 13.12 |
| VoxConverse | 3.79 / 3.88 / 22.42 | 2.90 / 5.19 / 13.62 | 4.08 / 3.38 / 3.72 |

### 4.3 Overlap, speaker count and speed

| Dataset | Overlap DER (diart / turn / pyannote) | Speaker-count error (diart / turn / pyannote) |
|---|---|---|
| AMI | 44.46 / 57.84 / 38.82 | 0.69 / 0.31 / 1.94 |
| ICSI | 58.95 / 60.64 / 49.30 | 2.67 / 1.33 / 2.00 |
| NOTSOFAR-1 | 55.76 / 62.19 / 46.25 | 1.74 / 1.02 / 0.56 |
| VoxConverse | 43.48 / 56.30 / 30.99 | 3.85 / 3.35 / 1.35 |

| System | Real-time factor |
|---|---|
| diart | about 0.011 |
| turn_spectral | about 0.004 |
| pyannote 3.1 | about 0.05 |

All three systems run far faster than real time on the RTX 4050.

## 5. Validation of the evaluation setup

The official model card of `pyannote/speaker-diarization-3.1` reports 18.8% DER on AMI (headset mix, `only_words` references) and 11.2% on VoxConverse (version 0.3), with no collar and overlapping speech included. Our evaluation gives 18.81% and 11.18%. The data, the references and the scoring therefore reproduce the published numbers.

The diart paper (Coria et al., ASRU 2021) reports 27.5% DER on AMI at 5 s latency, while our evaluation gives 31.53%. The two numbers are not directly comparable: the paper used its own AMI references and test list, while this study uses the `only_words` references and the test list of the BUT AMI-diarization-setup.

## 6. Observations

1. **Speaker confusion is the main weakness of the online baseline.** diart's confusion (16.5% to 24.1%) is three to four times that of pyannote on AMI, ICSI and VoxConverse. Confusion is an identity error, which is the error our model is designed to reduce.
2. **The online to offline gap is large.** On AMI, diart reaches 31.5% DER and pyannote 18.8%. Closing part of the confusion gap would already be a clear improvement.
3. **Overlap remains difficult for every system.** Overlap DER is between 31% and 62% for all systems and datasets.
4. **The turn-based system trades missed speech for low confusion.** It assigns one speaker per turn, which keeps confusion low but misses overlapping speech, and it has the highest overlap DER.
5. **NOTSOFAR-1 and ICSI are the hardest sets.** They contain distant recordings or more speakers, and all systems show higher missed speech there.

## 7. Reproduction

### Environment

The evaluation uses the conda environment `torch_env` (Python 3.11, torch 2.5.1 with CUDA 12.4). The following steps were needed once. The explicit interpreter path avoids using another Python by mistake.

```
& "C:\Users\Syed Daniyal\.conda\envs\torch_env\python.exe" -m pip uninstall -y torchaudio
& "C:\Users\Syed Daniyal\.conda\envs\torch_env\python.exe" -m pip install torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
& "C:\Users\Syed Daniyal\.conda\envs\torch_env\python.exe" -m pip install diart "pyannote.audio<4" spectralcluster gdown "torch==2.5.1"
& "C:\Users\Syed Daniyal\.conda\envs\torch_env\python.exe" -m pip install -e . --no-deps
```

- The torchaudio that was installed did not match torch 2.5.1 and failed to load, so it was replaced by the CUDA 12.4 build.
- `pyannote.audio<4` and `torch==2.5.1` keep pip from replacing the CUDA build of torch.
- The pyannote models are gated. Their user conditions must be accepted on the Hugging Face hub with the same account whose token is saved by `huggingface-cli login`.

### Running

The notebook `run_baselines.ipynb` runs the evaluation with the **Python (torch_env)** kernel. `SYSTEMS` selects the systems and `LIMIT` restricts each dataset to its first recordings. The same evaluation runs from the command line:

```
python scripts/evaluate_baselines.py diart pyannote turn_spectral
python scripts/evaluate_baselines.py diart --limit 2
python scripts/evaluate_baselines.py diart --role dev
```

Recordings that already have an output are skipped, so an interrupted run continues where it stopped.

### Outputs

```
results/baselines/<system>/<role>/<dataset>/
  rttm/<uri>.rttm        system output
  timings.jsonl          processing time per recording
  scores.json            scores, with the settings fingerprint
  fingerprint.json       hash of the shared settings, the seed and the recording list
results/baselines/baseline_scores.csv
results/baselines/baseline_der.png
```

Models are cached in two places: the Hugging Face cache of the project (`models/huggingface/hub/`) and the cache of pyannote.audio (`~/.cache/torch/pyannote/`), which pyannote.audio 3.x uses for its own downloads.

## 8. Limitations

- **LS-EEND was not run.** It requires torch 1.13 and pytorch-lightning 1.8.2 and therefore its own environment. The online state of the art is represented only by its published result (20.76% DER on AMI, in a different setup).
- **diart was not tuned on our dev set.** It uses the AMI thresholds published by its authors. Tuning on the `dev` role would make the comparison with our tuned model stricter.
- **The ICSI test set is small.** With 3 meetings, its results carry a wide uncertainty.
- **NOTSOFAR-1 uses one device per meeting.** Results on all 819 device recordings may differ.
- **No confidence intervals are reported yet.** A bootstrap over meetings is planned for the final comparison.
