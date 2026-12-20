# Variant 2: Learned Scorer with a New-Speaker Option

Variant 2 replaces diart's fixed matching rule with a small learned model. For each voice in the current chunk, the model decides which known speaker it is, or that it is a new speaker. It is trained following DAgger, so that it learns from the situations its own decisions create. It runs on the cached front end of stage 0 (see [../replay/README.md](../replay/README.md)).

The variant was trained twice. The first attempt (section 6) revealed a mismatch between training and use, and a deviation from the DAgger algorithm; both were fixed (section 7). The corrected version was trained on the full training data, selected on dev (section 8) and run once on test (section 9). On test it lowers DER by 3.74 points against tuned diart over 380 recordings, a significant difference (sections 9 and 10).

## 1. Motivation

Variant 1B and its diagnostics showed three things:

- **Most of diart's error is in matching.** With diart's front end unchanged, a perfect matching step would cut dev confusion from 10.09% (tuned diart) to 1.82%.
- **The new-speaker decision is worth about 5 points and the choice among known speakers about 3.4 points of that.** A perfect new-speaker decision alone lowers dev confusion from 10.09% to 5.23%.
- **History helps only if the system can deal with its own errors.** True history lowers DER clearly, but history built from the system's decisions does not, and fixed rules for cleaning it do not close the gap.

Variant 2 therefore learns both decisions at once, with history and confidence as inputs, and is trained on its own decisions.

## 2. Decision

For every active voice, the options are all known speakers and one "new speaker" option.

| Input | Features |
|---|---|
| Voice and known speaker | voice distance; gap to the voice's best distance; whether the speaker is the closest; continuity from the confidence-weighted memory of section 3d of variant 1B; log seconds since the speaker last spoke; the speaker's share of speech; log number of centroid updates |
| Voice and "new" | best voice distance; gap between the best and second-best distance; strongest continuity; activity of the voice in the chunk and in the newest 0.5 s; share of the voice's activity that overlaps another voice; log number of known speakers |

Two small networks (one hidden layer of 32 units each) give a score for every speaker option and for the "new" option, and a softmax per voice turns the scores into probabilities. A joint (Hungarian) matching over the known speakers and one "new" option per voice then gives each voice exactly one decision, with one voice per speaker at most. The new option plays the role of the "dustbin" in SuperGlue (Sarlin et al., CVPR 2020).

The mechanics of diart are kept unchanged and are the same whichever policy decides: a new speaker is created only for a voice with enough speech, a voice that cannot become new falls back to the closest free speaker, a speaker's centroid is updated by every matched voice with enough speech (diart's rule), and the output is put together as in diart. The confidence stored in the memory is always computed from the voice distances (section 3d of variant 1B), whichever policy decides.

**New-speaker offset.** The model is trained with a plain loss, so its probabilities stay calibrated. At inference, a constant offset is added to the score of the "new" option. It plays the role of diart's threshold $\delta_{new}$ and is chosen on dev, like the threshold of tuned diart.

## 3. Training

**Labels.** Each voice is linked to the reference person it overlaps most in its chunk. A running, causal mapping links each system speaker to the person whose speech it has collected most (one person per speaker; the same mapping as the true-history diagnostic of variant 1B). The target is that person's speaker if the person has one, and "new" if the person has none yet.

**DAgger.** The training follows Algorithm 3.1 of Ross, Gordon and Bagnell (AISTATS 2011) with $\beta_i = I(i = 1)$, the parameter-free choice that the paper reports often performs best in practice:

1. Collection 1: the expert decides. Here the expert is the oracle policy, which takes its decisions from the labels. Features and labels are recorded at every third step.
2. After each collection $i$, model $i$ is trained on all collections $1$ to $i$.
3. Collection $i + 1$ replays the training meetings with model $i$ deciding, and records the states it reaches, labeled by the expert.
4. The best model is chosen on dev, as the paper chooses the best policy on validation.

The number of collections is 3. Each model is trained for at most 8 epochs; 10% of the training meetings are held out (split by meeting, so that the same meeting never appears on both sides across collections), and the epoch with the lowest held-out loss is kept. The models of all rounds are evaluated on dev with every offset in `offset_grid`, and the best eligible pair is selected (lowest pooled DER; speaker-count error at most 0.5 above tuned diart's). Collection uses an offset of 0.

**Train cache.** The training split (147 hours) is cached at half precision and compressed (`compact_cache_roles` in `configs/experiment.yaml`), about 25 MB per hour of audio instead of about 65 MB. Replaying diart from this cache differs from live diart on 0.01% to 0.02% of the speech. Dev and test stay at full precision and are exact.

## 4. Modules

| Module | Content |
|---|---|
| `features.py` | Speaker state and the two feature sets |
| `model.py` | `Scorer`, its input normalization, saving and loading |
| `matching.py` | Joint matching with one new option per voice |
| `clustering.py` | `LearnedClustering` with three policies (`diart`, `model`, `oracle`) and the recording of training samples |
| `training.py` | Loading samples, the split by meeting, normalization, and the training loop with selection of the best epoch |
| `system.py`, `runner.py` | The replay system and the parallel jobs for collection and evaluation |
| `workflow.py` | The `train`, `dev` and `test` stages |
| `graph/` | Step 3, the graph matching network (section 14) |

## 5. Checks

| Check | Result |
|---|---|
| The `diart` policy, with features, labels and recording switched on, reproduces tuned diart | 20 of 20 dev recordings byte-identical (repeated automatically by every `dev` run) |
| The state features mean the same under different policies | log centroid updates 5.45 under diart and 5.36 under the expert (the first attempt: 5.63 under diart, 2.52 under its first model) |
| The `oracle` (expert) policy | dev DER 20.47, between the oracle new speaker (21.64) and oracle assignment (17.04) |
| Matching, padding, masking, saving and loading | 9 of 9 unit checks |
| All stages end to end on a small copy of the data | train, dev and test run and write all outputs |
| The corrected training on 20 training meetings, evaluated on the full dev role | see section 7 |

## 6. First attempt

The first attempt (results in `results/variant2/`, samples in `cache/variant2/samples/`) differed in two ways: collection round 0 was decided by diart instead of the expert, and the model's policy used its own rules for the memory confidence (its probability) and for centroid updates (only when its probability was at least 0.5). On the full training data, the second model reached 25.89 on dev against 26.73 for tuned diart (95% interval of the difference −3.26 to +2.01, not significant), while the first and third models failed (about 45 and 29 to 33 DER).

The failures were errors in choosing among known speakers: swaps rose to 20.25% and 15.52% of the speech, against 7.68% for tuned diart. The recorded samples showed the cause. Under the model's policy, centroids were updated far less often (mean log number of updates 2.52 against 5.63 under diart), so the correct speaker's centroid was farther from the voice (mean distance 0.611 against 0.505). The model had been trained on features that meant something different from what it met in use. The test stage was not run for this attempt.

## 7. Corrected training

| Change | Reason |
|---|---|
| Memory confidence and centroid updates follow the same rules for every policy | removes the mismatch between training and use found in section 6 |
| Collection 1 is decided by the expert, later collections by the latest model | follows DAgger as published, instead of starting from diart |
| The epoch is chosen on held-out training meetings | replaces a fixed number of epochs |
| Results in `results/variant2b/` and samples in `cache/variant2b/samples/` | keeps the first attempt intact; its samples cannot be reused, because they were recorded under the old feature rules |

**Check on 20 training meetings.** Before the full run, the corrected training was run on 10 training meetings of each dataset and evaluated on the full dev role:

| Model | Offset −1 | Offset 0 | Offset +1 | Offset +2 |
|---|---|---|---|---|
| 1 (expert's states only) | 43.81 | 42.73 | 41.86 | 42.83 |
| 2 | 24.10 | 23.93 | **23.41** | 24.30 |
| 3 | 25.90 | 25.55 | 26.44 | 24.55 (too many speakers) |

Model 1 fails, as expected for a model that has never seen its own mistakes; model 2, trained also on its states, beats tuned diart (26.73) at every offset. For the selected model, swaps fall from 7.68% to 5.14% and confusion from 10.09% to 7.46%. Its difference to tuned diart on dev is −3.32 (95% interval −4.88 to −1.87); because the model and offset were chosen on the same recordings, this value is optimistic, and only the test role gives an unbiased comparison.

## 8. Results on the dev role

The corrected training was run on all 206 training meetings (185 for training and 21 held out for choosing the epoch) on 11 December 2026. The three collections and models:

| Collection | Decided by | "New" share of the samples | Closest speaker is correct | Mean known speakers | Model | Held-out accuracy | Selected epoch |
|---|---|---|---|---|---|---|---|
| 1 | expert | 0.05% | 83.2% | 5.0 | 1 | 91.2% | 7 of 8 |
| 2 | model 1 | 8.34% | 70.8% | 4.4 | 2 | 80.1% | 6 of 8 |
| 3 | model 2 | 1.05% | 76.7% | 5.6 | 3 | 81.5% | 7 of 8 |

Model 1 created too few speakers, so its collection contains many voices whose person had no speaker yet, labeled "new" by the expert. Model 2, trained also on these states, behaves close to the expert. The held-out accuracies are not directly comparable, because each model is evaluated on a different mix of states.

**Dev DER** (20 recordings; tuned diart 26.73, oracle policy 20.47). All twelve models pass the speaker-count guard.

| Model | Offset −1 | Offset 0 | Offset +1 | Offset +2 |
|---|---|---|---|---|
| 1 | 42.72 | 43.69 | 42.18 | 39.30 |
| 2 | 27.50 | 24.49 | **24.07** | 25.33 |
| 3 | 27.64 | 26.91 | 26.39 | 28.11 |

The selected system is model 2 with offset +1. Against tuned diart, its dev DER is lower by 2.66 points (95% interval −4.29 to −1.24) and its confusion by 2.22 points (−3.94 to −0.70); these values are optimistic, because the selection used the same recordings. Three checks were made before the test stage:

| Check | Result |
|---|---|
| Neighbouring offsets | offsets 0, +1 and +2 of model 2 all beat tuned diart (24.49, 24.07, 25.33) |
| Recordings | better on 15 of 20 recordings, median change −2.06; the largest loss is +2.8 |
| Speaker count | speaker-count error 1.85, against a limit of 2.90 |

**Error types on dev**, in percent of the scored speech:

| System | Confusion | Merge | Split | Swap | Extra labels |
|---|---|---|---|---|---|
| tuned diart | 10.09 | 0.00 | 2.42 | 7.68 | 48 |
| selected model | 7.88 | 0.00 | 2.83 | 5.05 | 37 |
| oracle policy | 4.54 | 0.00 | 0.47 | 4.07 | 9 |

The gain comes from the choice among known speakers (swaps), the part that failed in the first attempt. Splits rise slightly, so the new-speaker decision remains the weaker part.

## 9. Results on the test role

The test stage was run once on 11 December 2026 on all four test sets (380 recordings, 69 hours). The outputs of diart and tuned diart are those of variant 1B (section 11 of [../variant1b/README.md](../variant1b/README.md)). The training data and the dev role contain only AMI and ICSI, so NOTSOFAR-1 and VoxConverse were never used for training or selection.

### 9.1 DER and its components

DER / confusion / false alarm / missed speech, in percent.

| Dataset (files) | diart | tuned diart | variant 2 |
|---|---|---|---|
| AMI (16) | 31.53 / 16.51 / 3.66 / 11.36 | 29.74 / 13.72 / 3.31 / 12.70 | 24.58 / 9.27 / 3.51 / 11.80 |
| ICSI (3) | 47.20 / 19.31 / 9.60 / 18.30 | 45.36 / 17.12 / 9.39 / 18.86 | 39.06 / 11.31 / 9.65 / 18.11 |
| NOTSOFAR-1 (129) | 49.96 / 24.10 / 2.77 / 23.09 | 43.87 / 16.72 / 2.25 / 24.90 | 43.27 / 17.07 / 2.51 / 23.70 |
| VoxConverse (232) | 30.09 / 22.42 / 3.79 / 3.88 | 25.08 / 17.34 / 3.64 / 4.09 | 20.48 / 12.82 / 3.82 / 3.84 |
| All (380) | 35.93 | 31.18 | 27.44 |

### 9.2 Paired bootstrap

Difference (variant 2 minus reference) with its 95% confidence interval. A negative value means that variant 2 is better. Rows with fewer than 30 recordings give intervals that are too narrow.

| Comparison | AMI | ICSI | NOTSOFAR-1 | VoxConverse | All |
|---|---|---|---|---|---|
| DER vs tuned diart | **−5.16 [−7.50, −2.79]** | −6.30 [−16.18, +9.57] | −0.59 [−1.67, +0.46] | **−4.59 [−6.01, −3.14]** | **−3.74 [−4.80, −2.69]** |
| Confusion vs tuned diart | **−4.46 [−6.94, −2.02]** | −5.81 [−15.55, +9.53] | +0.35 [−0.73, +1.41] | **−4.52 [−5.93, −3.07]** | **−3.35 [−4.40, −2.30]** |
| DER vs diart | **−6.96 [−11.59, −2.32]** | **−8.14 [−11.43, −5.88]** | **−6.69 [−8.14, −5.26]** | **−9.60 [−11.37, −7.86]** | **−8.49 [−9.74, −7.26]** |

### 9.3 Recordings

Change in DER of each recording against tuned diart (a change within 0.05 points counts as equal):

| Dataset | Better | Equal | Worse | Median change | Worse by more than 5 points |
|---|---|---|---|---|---|
| AMI | 11 | 0 | 5 | −3.08 | 0 |
| ICSI | 2 | 0 | 1 | −8.31 | 1 |
| NOTSOFAR-1 | 68 | 2 | 59 | −0.61 | 19 |
| VoxConverse | 156 | 19 | 57 | −2.56 | 23 |
| All | 237 | 21 | 122 | −1.52 | 43 |

### 9.4 Interpretation

- **Variant 2 beats tuned diart on test.** DER falls from 31.18 to 27.44, and the interval lies entirely below zero. The gain is mainly in confusion. The dev estimate (−2.66) did not overstate the test result.
- **The gain transfers to an unseen domain.** VoxConverse (broadcast speech) was never used for training or selection, and it gains 4.59 points, significantly.
- **NOTSOFAR-1 does not benefit.** Its DER change is small and not significant, and its confusion is not lower. This dataset is recorded with far-field devices in offices; whether its noisier embeddings explain the difference was not tested.
- **The gain is broad but not uniform.** About 62% of the recordings improve, but 43 recordings become worse by more than 5 points, so the model also fails on some individual recordings.

## 10. Conclusion

A small learned scorer, trained with DAgger on the system's own decisions, improves diart's matching step where the fixed rules of variant 1B did not: it lowers test DER by 3.74 points against tuned diart and by 8.49 points against diart. Two conditions were needed: the state features had to follow the same rules whoever made the decisions, and the training had to start from the expert as published. The plan made the graph network of the next step conditional on this step working, and this condition is now met.

## 11. Use

```
python scripts/run_variant2.py train --workers 2
python scripts/run_variant2.py dev --workers 2
python scripts/run_variant2.py test --workers 1
```

The train cache of section 3 is reused and is not computed again. The tuned threshold is taken from variant 1B (`results/variant1b/selection_fair.json`). Two workers are recommended: on the development laptop, three worker processes ran out of memory while starting, because the system drive had too little space for the page file. Every stage resumes where it stopped: existing sample files, models and outputs are kept.

## 12. Outputs

```
cache/variant2b/samples/round<k>/  samples of collection k
results/variant2b/
  models/scorer_round<k>.pt        model k, with its training history (.csv) including the selected epoch
  <system>/<role>/<dataset>/       rttm, timings, scores and fingerprint
  dev.csv                          dev results of all models and offsets, tuned diart, diart policy and oracle policy
  selection.json                   selected model and offset
  bootstrap_dev.csv                selected model against tuned diart on dev, with 95% intervals
  error_types_dev.csv              merge, split and swap shares for tuned diart, the selected model and the oracle policy
  test_results.csv                 test results of the selected model, tuned diart and diart
  bootstrap_test.csv               selected model against tuned diart and diart on test, with 95% intervals
```

## 13. Limitations

- The training data contains about 1,000 new-speaker events, so the new-speaker decision has few examples, and splits are not reduced.
- The model and the offset are selected on 20 dev recordings from AMI and ICSI only.
- More rounds did not keep improving the model: in both attempts, model 3 was worse than model 2 on dev.
- There is no gain on NOTSOFAR-1, and 43 test recordings become worse by more than 5 points.
- Each voice and speaker pair is scored on its own, so the model does not reason jointly over overlapping voices or turn-taking between speakers.
- The front end stays frozen, so missed speech and false alarms are not addressed.

## 14. Step 3: graph matching network

Step 3 replaces the per-pair scorer with a graph network over all voices and speakers of a chunk, trained with and without turn-taking edges between speakers, and compares both with the scorer of this page. On the test sets, it lowers DER to 22.80 to 24.68 across both versions and two training seeds, against 27.44 for the scorer of this page. The turn-taking edges show no reliable effect; with true turn-taking, correct recent history helps by about 5 to 7 points while correct edges add only about 0.3. See [graph/README.md](graph/README.md).
