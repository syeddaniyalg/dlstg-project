# Latency Ablation

All systems of this project run with diart's 5 s rolling window, a 0.5 s step and a latency of 5 s. This experiment evaluates the same systems, with the same trained models, offsets and thresholds, at a latency of 1 s and of 0.5 s, so that they can be compared with published online systems that report results at about 1 s. The window stays 5 s, as in diart.

Status: complete. Implemented and checked (section 3), and evaluated on the test role at 1 s and 0.5 s (section 7). Against tuned diart, graph `noturn` gains 7.9 points at 1 s and 7.7 points at 0.5 s, and on AMI at 1 s it reaches 21.67 against 22.40 for LS-EEND run under the same scoring, a difference that is not significant.

## 1. What latency changes

In diart, the latency $\lambda$ enters in two places, and nowhere else:

1. **Aggregation of the output.** Each region of the output is the average of the predictions of the last $\lambda / 0.5$ chunks that contain it, so a lower latency averages fewer chunks before a label is emitted.
2. **Padding of the file.** diart adds $\lambda - 0.5$ seconds of silence at the end of every file, so that the last part of the recording is also emitted (4.5 s at 5 s latency, 0.5 s at 1 s, none at 0.5 s).

The segmentation and the embeddings of a chunk, and the speaker matching, do not depend on the latency. The matching of all systems of this project (diart, the learned scorer of step 2 and the graph network of step 3) receives only the chunks, not the aggregated output.

## 2. Method

The audio is cut into 0.5 s blocks on the same grid at every latency, so the chunks at a lower latency are the first chunks of those cached at 5 s latency: 8 chunks fewer at 1 s and 9 fewer at 0.5 s. The experiment therefore reuses the front-end cache:

- `LatencyCache` (`cache.py`) loads the cached record of a recording and keeps its first chunks. It refuses a recording for which diart would add silence at the start (a recording shorter than the window plus the step minus the latency); the shortest test recording is 26 s, so this does not occur.
- The systems receive the options of the experiment with only the latency changed, so the aggregation follows the new latency, and the fingerprint of every output records it.
- The systems, models, offsets and thresholds are the ones selected on the dev role at 5 s latency ([../variant2/README.md](../variant2/README.md) and [../variant2/graph/README.md](../variant2/graph/README.md)). Nothing is selected again.

Systems: diart (published AMI thresholds), tuned diart, the step 2 scorer, graph `turn`, graph `noturn`, and the expert as upper bound.

## 3. Checks

| Check | Result |
|---|---|
| Arithmetic and guards (`dropped_steps`, truncation, refusal of short recordings, the six jobs and their thresholds and offsets) | 18 of 18 unit checks passed |
| At 5 s latency, the experiment reproduces the official outputs of all six systems | 24 of 24 RTTM files byte-identical (first recording of each test set) |
| At 1 s and 0.5 s latency, the replay reproduces live diart, which processes the audio itself with its own padding | 8 of 8 RTTM files byte-identical (first recording of each test set, both latencies) |
| Behaviour | on the same recordings, the DER of every system rises as the latency falls |

## 4. Modules

| Module | Content |
|---|---|
| `cache.py` | `LatencyCache` and the number of chunks to drop |
| `workflow.py` | The jobs of the six systems, their evaluation, the result table and the paired bootstrap |

## 5. Use

```
python scripts/run_latency.py 1.0 --workers 2
python scripts/run_latency.py 0.5 --workers 2
```

Each command evaluates the six systems on the test role, about 2 to 2.5 hours with 2 workers. A command that stops can be run again; finished recordings are skipped. `--limit N` evaluates only the first N recordings per dataset and is accepted only with a separate `--experiment` file, so that partial results never enter `results/`.

## 6. Outputs

```
results/latency/
  <system>_l<latency>/test/<dataset>/   rttm, timings, scores and fingerprint
  test_results_l<latency>.csv           DER and its components per system and dataset
  bootstrap_test_l<latency>.csv         graph noturn against tuned diart, diart and the step 2 scorer;
                                        graph turn against tuned diart, the step 2 scorer and graph noturn
  collar_voxconverse_test.csv           VoxConverse DER of all systems at 1 s and 0.5 s, without and with a 0.25 s collar
```

## 7. Results

Both runs were made on the test role (380 recordings) with 2 workers. The 0.5 s run stopped once because Windows ran out of memory while other programs were open; it was started again with 1 worker and resumed from the finished recordings. Each output folder carries the fingerprint of its own latency.

### 7.1 DER at three latencies

DER over all test sets. The 5 s values are those of the step 3 test (section 10 of [../variant2/graph/README.md](../variant2/graph/README.md)).

| System | 5 s | 1 s | 0.5 s |
|---|---|---|---|
| diart | 35.93 | 38.06 | 39.64 |
| Tuned diart | 31.18 | 33.62 | 35.58 |
| Step 2 scorer | 27.44 | 30.55 | 32.59 |
| Graph `turn` | 24.68 | 27.60 | 29.62 |
| Graph `noturn` | **22.80** | **25.77** | **27.85** |

DER per dataset at 1 s / 0.5 s:

| System | AMI | ICSI | NOTSOFAR-1 | VoxConverse |
|---|---|---|---|---|
| diart | 33.45 / 36.37 | 48.31 / 49.57 | 52.72 / 54.37 | 32.06 / 33.35 |
| Tuned diart | 31.85 / 35.05 | 46.62 / 48.51 | 47.07 / 49.34 | 27.35 / 28.90 |
| Step 2 scorer | 27.70 / 31.32 | 41.33 / 43.30 | 47.32 / 49.59 | 23.25 / 24.86 |
| Graph `turn` | 22.27 / 25.58 | 36.67 / 38.36 | 45.00 / 47.51 | 20.67 / 22.24 |
| Graph `noturn` | 21.67 / 24.95 | 38.23 / 39.77 | 43.75 / 46.38 | 18.09 / 19.73 |
| Expert | 20.56 / 23.78 | 32.77 / 34.60 | 37.48 / 40.81 | 11.22 / 12.88 |

### 7.2 Paired bootstrap

Difference in DER over all test sets, with its 95% interval (10,000 resamples, stratified by dataset):

| Comparison | 1 s | 0.5 s |
|---|---|---|
| `noturn` vs tuned diart | **-7.85 [-8.94, -6.79]** | **-7.72 [-8.79, -6.67]** |
| `noturn` vs diart | **-12.29 [-13.79, -10.86]** | **-11.78 [-13.25, -10.40]** |
| `noturn` vs step 2 scorer | **-4.78 [-5.63, -3.98]** | **-4.74 [-5.56, -3.96]** |
| `turn` vs tuned diart | **-6.03 [-6.95, -5.08]** | **-5.95 [-6.85, -5.03]** |
| `turn` vs step 2 scorer | **-2.96 [-3.78, -2.12]** | **-2.97 [-3.77, -2.15]** |
| `turn` vs `noturn` | **+1.83 [+1.10, +2.60]** | **+1.77 [+1.05, +2.52]** |

Per dataset, `noturn` is significantly better than tuned diart on AMI, NOTSOFAR-1 and VoxConverse at both latencies; ICSI (3 recordings) is not significant. `turn` is significantly worse than `noturn` on NOTSOFAR-1 and VoxConverse at both latencies, and not significantly different on AMI and ICSI. These runs use the models of seed 42, for which the same difference appears at 5 s; with a second training seed it disappears at 5 s (section 10.7 of [../variant2/graph/README.md](../variant2/graph/README.md)), so it is not a reliable effect. The full tables are in `bootstrap_test_l1.csv` and `bootstrap_test_l0.5.csv`.

### 7.3 Comparison with published results on AMI

Peer-reviewed online results on the AMI test set (Mix-Headset, full partition), scored without a collar and with overlapped speech:

| Latency | This project, graph `noturn` | Published |
|---|---|---|
| 5 s | 19.45 | 27.5 (diart, Coria et al., ASRU 2021); 27.2 (Gruttadauria et al., ICASSP 2024, as reported by Liang and Li) |
| 1 s | 21.67 | 20.76 (LS-EEND, Liang and Li, IEEE TASLP 2025); 30.4 (diart, Coria et al., ASRU 2021) |
| 0.5 s | 24.95 | no comparable result found |

At 1 s, graph `noturn` is 0.9 points behind the published LS-EEND result, an end-to-end model adapted on AMI, and 8.7 points better than diart as published.

**LS-EEND under the same scoring.** LS-EEND was also run on the AMI test set with the authors' code and checkpoint, scored exactly like our systems (Section 4.4 of [../../../notebooks/README.md](../../../notebooks/README.md)). Its model delay is 0.9 s, and its median filter adds about 0.5 s of look-ahead, so its effective latency is about 1.4 s.

| System | DER | False alarm / missed / confusion | Overlap DER | Speaker-count error |
|---|---|---|---|---|
| LS-EEND | 22.40 | 3.93 / 12.67 / 5.79 | **39.72** | **0.13** |
| Graph `noturn`, 1 s | **21.67** | 4.42 / 10.88 / 6.38 | 41.04 | 4.94 |
| Graph `turn`, 1 s | 22.27 | 4.44 / 10.75 / 7.08 | 41.68 | 4.19 |
| Graph `noturn`, 0.5 s | 24.95 | 5.37 / 11.93 / 7.65 | 44.20 | 8.13 |

Paired bootstrap against LS-EEND over the 16 meetings (`paired_bootstrap` of `dlstg.evaluation.bootstrap`, 10,000 resamples, seed 42), difference in DER points with the 95% interval:

| Comparison | DER difference | Confusion difference | Resamples where ours is better |
|---|---|---|---|
| Graph `noturn`, 1 s vs LS-EEND | −0.73 [−3.89, +2.09] | +0.59 [−2.34, +3.03] | 68% |
| Graph `turn`, 1 s vs LS-EEND | −0.13 [−3.52, +3.15] | +1.29 [−1.85, +4.25] | 53% |
| Graph `noturn`, 0.5 s vs LS-EEND | +2.54 [−0.85, +5.56] | +1.86 [−1.07, +4.37] | 7% |

No difference is significant. At 1 s, graph `noturn` is on par with LS-EEND: it misses less speech, while LS-EEND has lower confusion, a lower overlap DER and a much lower speaker-count error. Under the same scoring, LS-EEND scores 1.64 points worse than in its paper; the cause was not identified. The second training seed (7391) was run only at 5 s and is not part of this comparison. diart as run in this project (33.45 at 1 s, 31.53 at 5 s) is about 3 points worse than the published diart; the published system was tuned separately for each dataset and used older library versions.

### 7.4 VoxConverse with a 0.25 s collar

The VoxConverse outputs were scored again with the 0.25 s collar of the official VoxConverse protocol (`collar_voxconverse_test.csv`; without a collar, the scoring reproduces the tables above exactly). Kwon et al., "Delayed-Commitment Online Speaker Tracking for Robust Many-Speaker Diarization" (Interspeech 2026), report results under this protocol.

| System | 5 s | 1 s | 0.5 s |
|---|---|---|---|
| diart (AMI thresholds) | 27.66 | 29.50 | 30.73 |
| Tuned diart | 22.46 | 24.59 | 26.06 |
| Step 2 scorer | 17.69 | 20.30 | 21.86 |
| Graph `turn` | 15.36 | 17.82 | 19.32 |
| Graph `noturn` | 12.55 | 15.11 | 16.68 |
| Expert | 6.45 | 8.33 | 9.91 |
| *Kwon et al. (2026):* diart, VoxConverse thresholds | | | 17.02 |
| *Kwon et al. (2026):* Streaming Sortformer, 1.04 s | | 16.97 | |
| *Kwon et al. (2026):* DC-OST with pyannote speech detection | | | 10.74 |
| *Kwon et al. (2026):* DC-OST | | | 9.53 |

At 0.5 s, graph `noturn` (16.68) is slightly better than diart with VoxConverse thresholds as run by Kwon et al. (17.02), and at about 1 s better than Streaming Sortformer (15.11 against 16.97). DC-OST is clearly better (9.53), mainly through lower speaker confusion (5.20 against 10.56). The comparison is not fully controlled: the systems of Kwon et al. were tuned with VoxConverse in view, Streaming Sortformer was trained partly on it, VoxConverse was never used for training or selection in this project, and the paper does not state which version of the VoxConverse references it used.

### 7.5 Interpretation

- **The gains do not depend on the long latency.** Against tuned diart, graph `noturn` gains 8.4, 7.9 and 7.7 points at 5 s, 1 s and 0.5 s, all significant.
- **A lower latency costs every system a similar amount.** From 5 s to 0.5 s, graph `noturn` loses 5.0 points and tuned diart 4.4. The loss comes from averaging fewer chunks before a label is emitted, since the speaker decisions are the same at every latency.
- **The models of seed 42 behave the same at every latency.** With them, the turn-taking edges make the result worse by 1.8 to 1.9 points at every latency. With a second training seed, this difference disappears at 5 s, so it reflects the particular models of seed 42 rather than the turn-taking edges as such.
- **Against published systems,** the method is on par with LS-EEND on AMI at 1 s when both are scored the same way (21.67 against 22.40, not significant), with lower missed speech but higher confusion and overlap DER. It is clearly ahead of diart, but on VoxConverse at 0.5 s it remains well behind DC-OST.
