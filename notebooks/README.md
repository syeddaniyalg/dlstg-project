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
| `lseend` | Online | LS-EEND (Liang and Li, IEEE TASLP 2025): frame-wise streaming end-to-end model, run with the authors' code and post-processing on 8 kHz audio. Evaluated on AMI only, the one test set with an adapted checkpoint (see Section 4.4). | `ami.ckpt` from the authors |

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

![Baseline DER by dataset](../results/baselines/figures/baseline_der_by_dataset.png)

### 4.2 Error components

False alarm / missed speech / speaker confusion, in percent.

| Dataset | diart | turn_spectral | pyannote 3.1 |
|---|---|---|---|
| AMI | 3.66 / 11.36 / 16.51 | 2.51 / 17.36 / 5.00 | 3.58 / 9.52 / 5.70 |
| ICSI | 9.60 / 18.30 / 19.31 | 8.70 / 20.99 / 6.42 | 10.04 / 15.86 / 5.06 |
| NOTSOFAR-1 | 2.77 / 23.09 / 24.10 | 0.87 / 30.63 / 8.94 | 1.68 / 18.19 / 13.12 |
| VoxConverse | 3.79 / 3.88 / 22.42 | 2.90 / 5.19 / 13.62 | 4.08 / 3.38 / 3.72 |

![Baseline DER components](../results/baselines/figures/baseline_error_components.png)

### 4.3 Overlap, speaker count and speed

| Dataset | Overlap DER (diart / turn / pyannote) | Speaker-count error (diart / turn / pyannote) |
|---|---|---|
| AMI | 44.46 / 57.84 / 38.82 | 0.69 / 0.31 / 1.94 |
| ICSI | 58.95 / 60.64 / 49.30 | 2.67 / 1.33 / 2.00 |
| NOTSOFAR-1 | 55.76 / 62.19 / 46.25 | 1.74 / 1.02 / 0.56 |
| VoxConverse | 43.48 / 56.30 / 30.99 | 3.85 / 3.35 / 1.35 |

![Baseline overlap DER](../results/baselines/figures/baseline_overlap_der.png)

![Baseline speaker-count error](../results/baselines/figures/baseline_speaker_count_error.png)

| System | Real-time factor |
|---|---|
| diart | about 0.011 |
| turn_spectral | about 0.004 |
| pyannote 3.1 | about 0.05 |

All three systems run far faster than real time on the RTX 4050.

![Baseline real-time factor](../results/baselines/figures/baseline_realtime_factor.png)

### 4.4 LS-EEND on AMI

LS-EEND was run on the 16 AMI test meetings with the authors' code ([Audio-WestlakeU/FS-EEND](https://github.com/Audio-WestlakeU/FS-EEND)) and their AMI checkpoint, under the same scoring and fingerprint (`017ef576b5c9`) as the other baselines.

| Metric | LS-EEND |
|---|---|
| DER | 22.40 |
| False alarm / missed speech / confusion | 3.93 / 12.67 / 5.79 |
| Overlap DER | 39.72 |
| Speaker-count error | 0.13 |
| Real-time factor | 0.14 |

Setup:

- **Audio.** The checkpoint and its features are fixed to 8 kHz (23 mel bands up to 4 kHz, 25 ms window, 10 ms hop). Each recording is resampled from 16 kHz to 8 kHz with torchaudio before inference.
- **Post-processing.** The authors' own rule is kept: threshold 0.5 and a median filter of 11 frames. The model itself waits 9 frames (0.9 s); the centred median filter adds about 0.5 s of look-ahead, so the effective latency is about 1.4 s.
- **Environment.** The authors pin torch 1.13. The run uses torch 2.5.1 in `torch_env`; only inference code is used, so pytorch-lightning is not needed. The authors' check of streaming against batch inference matches (largest difference 4.0e-4), and the checkpoint loads without missing or unexpected keys.
- **Published result.** The paper reports 20.76% on AMI test. The run gives 22.40%. The cause of the difference was not identified; possible causes are the reference labels and UEM, the resampling method and the torch version.

The comparison with our system at the same latency is in Section 7.3 of [../src/dlstg/latency/README.md](../src/dlstg/latency/README.md).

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
python scripts/evaluate_baselines.py lseend --datasets ami
```

For `lseend`, the authors' code is downloaded to `external/FS-EEND-main/` and the checkpoint to `models/lseend/ami.ckpt` on the first run.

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

- **LS-EEND was run on AMI only.** The authors provide no checkpoint adapted to ICSI, NOTSOFAR-1 or VoxConverse, and the model handles at most 8 speakers. It runs on 8 kHz audio, while all other systems use 16 kHz.
- **diart was not tuned on our dev set.** It uses the AMI thresholds published by its authors. Tuning on the `dev` role would make the comparison with our tuned model stricter.
- **The ICSI test set is small.** With 3 meetings, its results carry a wide uncertainty.
- **NOTSOFAR-1 uses one device per meeting.** Results on all 819 device recordings may differ.
- **No confidence intervals are reported yet.** A bootstrap over meetings is planned for the final comparison.

## 9. Variant 1 notebook

`variant1_design_with_diart.ipynb` builds variant 1 of our model: a turn-taking graph model that gives every known speaker a speaking probability, added to diart's matching cost as $-\beta \operatorname{logit}(p)$. It uses the same roles, front end, thresholds and scoring as the diart baseline, so the diart baseline is the $\beta = 0$ case.

| Step | Data | Output |
|---|---|---|
| Train the graph model (`full`, `uniform`, `none`), 10 epochs | Reference turn sequences of the `train` role (AMI, ICSI) | `results/variant1/prior_<mode>.pt`, `history_<mode>.csv` |
| Check the prior (average precision) | `dev` role | `results/variant1/prior_check.csv` |
| Check that $\beta = 0$ reproduces diart | one `dev` recording per dataset | printed DER |
| Tune $\beta$ in {0, 0.05, 0.1, 0.2, 0.3, 0.5} for `full` and `none` | full `dev` role | `results/variant1/beta_tuning.csv` |
| Final comparison with the diart baseline | full `test` role | `results/variant1/variant1_test_results.csv`, `variant1_results.png` |

Runs go through the same runner as the baselines and are written under `results/variant1/<system>/<role>/<dataset>/`, with the same fingerprint check. The full run took about 4.5 h on the RTX 4050 (3 to 4 December 2026): about 1 h for training the three modes, 2 h for tuning $\beta$ (12 runs over 12 h of dev audio) and 1.5 h for the two test runs (69 h of test audio). With the prior switched on, diart runs at an RTF of about 0.013 to 0.018 instead of 0.011.

### 9.1 Prediction quality of the prior

Average precision (AP) of the speaking probability on the `dev` role, over all speaker-steps and over steps where the set of active speakers changes. The "keep talking" rule predicts that each speaker keeps the activity of the previous step.

| Predictor | AP, all steps | AP, at turn changes |
|---|---|---|
| Keep talking (rule) | 0.881 | 0.477 |
| Graph model, `full` | **0.944** | 0.633 |
| Graph model, `uniform` | 0.944 | 0.638 |
| No graph, `none` | 0.937 | **0.651** |

All three models predict the next speaker clearly better than the rule, most of all at turn changes. The three models are close to each other: the edge features of the graph do not improve the prediction over the history of each speaker alone. Training converged after about 3 to 5 of the 10 epochs.

![Prior quality on dev](../results/variant1/figures/variant1_prior_check.png)

![Training curves of the three modes](../results/variant1/figures/variant1_training_curves.png)

### 9.2 Tuning of $\beta$ on the dev role

DER and its components in percent, pooled over the 20 dev recordings (AMI 18, ICSI 2).

| $\beta$ | `full`: DER | `full`: confusion | `none`: DER | `none`: confusion |
|---|---|---|---|---|
| 0 (diart) | **35.25** | **19.17** | **35.25** | **19.17** |
| 0.05 | 35.94 | 20.06 | 36.32 | 20.52 |
| 0.1 | 41.66 | 25.83 | 42.17 | 26.40 |
| 0.2 | 45.35 | 29.49 | 47.62 | 31.92 |
| 0.3 | 48.96 | 33.17 | 50.37 | 34.69 |
| 0.5 | 51.02 | 35.24 | 47.95 | 32.23 |

Every value of $\beta$ above 0 increases the DER, and almost the whole increase is speaker confusion. False alarm (7.0 to 7.6) and missed speech (9.1 to 8.1) change little. The speaker-count error grows with $\beta$, from 0.75 to 3.9. The tuning therefore selects $\beta = 0$ for both models.

![Dev DER against beta](../results/variant1/figures/variant1_beta_tuning_der.png)

![DER components against beta](../results/variant1/figures/variant1_beta_tuning_components.png)

![Overlap DER and speaker-count error against beta](../results/variant1/figures/variant1_beta_tuning_overlap_speakers.png)

### 9.3 Test results

With $\beta = 0$, variant 1 is identical to diart. The test runs reproduce the diart baseline exactly on all four test sets (for example 31.53% DER on AMI and 30.09% on VoxConverse), with the same settings fingerprint. This confirms that the integration does not change diart when the prior is switched off, but it also means that variant 1, in its current form, brings no improvement.

![Variant 1 against diart on the test sets](../results/variant1/figures/variant1_test_der.png)

### 9.4 Interpretation

1. **Turn-taking is learnable.** The prior predicts who speaks next much better than the simple rule, so the conversation history carries information.
2. **The graph adds little over per-speaker history.** With the current edge features, the graph models and the no-graph model predict equally well.
3. **The prior, used as a cost term, harms speaker assignment.** The harm grows with $\beta$ and appears as speaker confusion.

Two causes are likely. They have not been tested yet.

- **Mismatch of time scales.** The prior predicts activity in the newest 0.5 s step, but diart matches every local speaker that is active anywhere in the 5 s buffer. A local speaker who spoke earlier in the buffer and has stopped is pushed towards the speaker who is active now, which merges speakers. With a latency of 5 s, every output frame averages about ten buffers, so assignments that change between buffers add further confusion.
- **Feedback of the system's own errors.** The model is trained on reference speaker activity but receives diart's own decisions at test time. A wrong decision changes the graph, and the prior then favours the wrong speaker. This is sub-question (c) of the proposal.

### 9.5 Next steps

1. Apply the prior to each local speaker in proportion to its activity in the newest 0.5 s, so that speakers who have stopped are matched by voice only.
2. Run the prior with the reference speaker history (an oracle) to measure whether a correct history helps at all.
3. Revise the edge features if the graph still does not improve on the no-graph model.
4. Build variant 2, in which the graph decides speaker identity directly instead of adjusting diart's costs.
