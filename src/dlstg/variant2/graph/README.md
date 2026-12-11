# Variant 2, Step 3: Graph Matching Network

Step 3 replaces the per-pair scorer of step 2 with a graph network over all voices of a chunk and all known speakers. It answers one question: does joint reasoning over voices and speakers, with or without turn-taking between speakers, add anything on top of a good per-pair scorer? Everything else is kept from step 2 (see [../README.md](../README.md)): the front-end cache, the labels, the expert, the DAgger training, the "new speaker" option, the joint matching, the offset on dev and the evaluation rules.

The step has been implemented and verified (section 5). A first run on 20 training meetings showed unstable training (section 6). The cause was found and fixed (section 7), and a second run on the same 20 meetings trained smoothly (section 8). The full run is complete (sections 9 to 11). On test, graph `noturn` reaches 22.80 DER against 27.44 for the step 2 scorer and 31.18 for tuned diart, while the turn-taking edges make the result worse (+1.89). Section 15 describes the state of the work.

## 1. Graph

At every decision, one graph is built from the current chunk:

| Part | Features |
|---|---|
| Voice node | the 7 "new speaker" features of step 2 (best distance, gap to the second distance, best continuity, activity in the chunk and in the newest 0.5 s, overlap with other voices, log number of known speakers) |
| Speaker node | log seconds since the speaker last spoke, share of speech, log number of centroid updates, activity in the last step, share of turns |
| Voice to speaker edge | the 7 pair features of step 2 |
| Voice to voice edge | share of the voice's active frames that overlap the other voice, cosine distance between the two voice embeddings |
| Speaker to speaker edge | turn-taking from variant 1: rate of transitions from one speaker to the other, rate of overlap, log time since the last transition |

The speaker and turn-taking features are computed from the system's own output, step by step and only from the past, with the same graph state as variant 1 (`dlstg.turntaking.graph.GraphState`).

## 2. Network

1. **Encoding.** Each node and edge type has a small network (one hidden layer of 32 units) that maps its normalized features to a 32-dimensional vector.
2. **Message passing, two layers.** In each layer, every voice gathers messages from the other voices and from all speakers, and every speaker gathers messages from all voices and from the other speakers. Each message is weighted by attention whose score depends on both nodes and on the edge between them. A node is then updated from its own vector and its messages (residual update with layer normalization).
3. **Scores.** A voice-speaker score is computed from the voice, the speaker and their edge; a "new speaker" score is computed from the voice. A softmax per voice gives the probabilities, the offset is added to the new score, and the joint (Hungarian) matching of step 2 makes the decision.

Two versions are trained with identical settings:

| Version | Speaker to speaker messages | Parameters |
|---|---|---|
| `turn` | yes, over the turn-taking edges | 52,162 |
| `noturn` | none (the ablation) | 44,770 |

The network is invariant to the order of voices and speakers, and padded voices and speakers have no effect on the scores (section 5).

## 3. Training

The training follows step 2: DAgger with $\beta_i = I(i = 1)$, three collections, the epoch chosen on 10% held-out training meetings, and selection on dev.

- **Collection 1** is decided by the expert. Its decisions do not depend on the network, so it is collected once and used by both versions.
- **Collections 2 and 3** are decided by the version's own previous model, so each version has its own.
- A training sample is one decision step: the whole graph and the targets of all its voices. Voices without a target are kept as nodes but do not count in the loss.
- Each batch holds 128 steps of one meeting, so that the padding is the same within a batch. The order of the batches is shuffled over all meetings in every epoch (section 7).
- The optimizer is Adam with the learning rate 0.0003, for 8 epochs.

## 4. Modules

| Module | Content |
|---|---|
| `features.py` | Speaker node features, voice-pair features and the list of inputs |
| `model.py` | `GraphScorer`, its attention and layers, saving and loading |
| `clustering.py` | `GraphClustering` (step 2 clustering with the graph state and graph inputs) and the sample recorder |
| `training.py` | Loading samples, normalization over real entries only, and the training loop |
| `system.py`, `runner.py` | The replay system and the jobs for collection and evaluation |
| `workflow.py` | The `train`, `dev` and `test` stages for both versions |

## 5. Checks

| Check | Result |
|---|---|
| The `diart` policy, with graph features and recording switched on, reproduces tuned diart | 20 of 20 dev recordings byte-identical (repeated automatically by every `dev` run) |
| The expert policy reproduces the expert of step 2 | 20 of 20 dev recordings byte-identical (repeated automatically by every `dev` run) |
| The recorded features | no missing or infinite values in 26,821 recorded dev steps |
| The network sees the same input in use as in training | on one dev recording, the probabilities computed during the run and those recomputed from the saved samples differ by at most 0.0007 (half-precision storage), and the best option is the same in all 652 steps |
| Model, padding and sample format | 28 of 28 unit checks: padded voices and speakers have no effect, the order of voices and speakers does not matter, `noturn` ignores the turn-taking edges and `turn` uses them, self edges are ignored, the offset changes only the new score, saving and loading, targets and masks of the samples, normalization over real entries |
| All stages end to end on 20 training meetings, with the full dev and test roles | sections 6 and 8 |
| The shuffled batch order | every step is used exactly once per epoch, the order is the same for the same seed, and consecutive batches come from the same meeting in 6% of cases |

## 6. First run on 20 training meetings

Before the full run, all three stages were run on a reduced training set, with the full dev and test roles. The purpose was to test the pipeline end to end and to see how the network trains. It is not an official result. This first run used the learning rate 0.001 and took the batches of one meeting in a row before moving to the next meeting. Both were changed afterwards (section 7).

### 6.1 Setup

| Item | Value |
|---|---|
| Training data | 20 meetings (the first 10 of AMI train and the first 10 of ICSI train, `--limit 10`), 20.5 h, against 206 meetings and 147.3 h in full |
| Settings | `configs/variant2_graph.yaml` unchanged, except that the samples were written to a temporary folder |
| Results | written to a temporary folder; the front-end cache of the project was only read |
| References | the tuned diart, diart, step 2 expert and selected step 2 scorer results were copied from `results/variant1b`, `results/baselines` and `results/variant2b` |
| Workers | 2 |

### 6.2 Pipeline

All stages finished without errors. The `train` stage took 34 minutes: one shared expert collection, two collections per version and six models. One collection of 20 meetings took 5 to 6.5 minutes. The `dev` stage ran about 8.7 s per recording and job. The automatic checks of the `dev` stage passed: the `diart` policy and the expert policy were byte-identical to tuned diart and to the expert of step 2 on all 20 dev recordings.

The collections:

| Collection | Share of "new speaker" targets | Mean number of known speakers |
|---|---|---|
| 1 (expert, shared) | 0.05% | 5.2 |
| `turn`, collection 2 | 6.98% | 4.2 |
| `turn`, collection 3 | 3.52% | 7.3 |
| `noturn`, collection 2 | 10.90% | 4.2 |
| `noturn`, collection 3 | 0.89% | 7.3 |

Model 1 of both versions keeps too few speakers (4.2 against 5.2 for the expert), and model 2 keeps too many (7.3).

### 6.3 Training histories

Validation loss per epoch, on the 2 held-out training meetings:

| Model | Epochs 1 to 8 | Selected epoch, validation accuracy |
|---|---|---|
| `turn`, model 1 | .22 .23 .22 .20 .18 .20 .18 .18 | 8, 0.939 |
| `turn`, model 2 | .59 .61 .77 .54 .72 .52 .86 .50 | 8, 0.819 |
| `turn`, model 3 | .72 .76 .68 .77 .79 .78 .73 .70 | 3, 0.795 |
| `noturn`, model 1 | .22 .25 .21 .21 .19 .21 .18 .19 | 7, 0.934 |
| `noturn`, model 2 | .71 .58 .64 .66 .57 .55 .56 .54 | 8, 0.816 |
| `noturn`, model 3 | .76 .72 .71 .64 .70 .65 .73 .66 | 4, 0.807 |
| Step 2 scorer on the same 20 meetings, model 2 | .54 .46 .50 .49 .48 .49 .48 .46 | |
| Step 2 scorer on the same 20 meetings, model 3 | .63 .60 .59 .59 .59 .60 .58 .59 | |

Model 1 trains smoothly. Models 2 and 3 do not: the validation loss jumps between epochs while the validation accuracy stays near 0.80, which means that a few predictions are confidently wrong. The jumps appear in both versions, so they do not come from the turn-taking edges. The step 2 scorer, trained on the same meetings, does not show them.

### 6.4 Dev

| System | Dev DER | Speaker count error | Note |
|---|---|---|---|
| Expert | 20.47 | 0.45 | upper reference |
| Step 2 scorer, trained on the same 20 meetings | 23.41 | 2.10 | model 2, offset +1 |
| Tuned diart | 26.73 | 2.40 | |
| Graph `noturn`, selected | 26.26 | 1.10 | model 2, offset -1 |
| Graph `turn`, selected | 27.10 | 0.60 | model 3, offset -1 |

The graph models are about equal to tuned diart and clearly worse than the step 2 scorer trained on the same data. They are also very sensitive to the offset: for `turn` model 3, an offset from -1 to +2 raises the speaker count error from 0.6 to 11.6 and the DER from 27.1 to 45.0, while for the step 2 scorer the speaker count error only rises from 1.5 to 3.0. Model 1 is poor in both steps (dev DER 42 to 48), as expected for a model trained only on the expert's decisions.

### 6.5 Test

The test stage ran on all 380 test recordings. Graph `turn` reached 31.48 and graph `noturn` 31.32, against 31.18 for tuned diart and 27.44 for the step 2 scorer. The step 2 scorer was trained on all training meetings and the graph models only on 20, so this comparison is not fair. It only shows that the test stage works.

## 7. Investigation of the unstable training

The investigation used only the saved samples of the first run and the 2 held-out training meetings. Dev was not used. Each run retrained `turn` model 2 or model 3 with the settings of the first run and changed one thing.

| Setting | `turn` model 2, validation loss, epochs 1 to 8 | `turn` model 3, validation loss, epochs 1 to 8 |
|---|---|---|
| As in the first run (learning rate 0.001, batches in meeting order) | .59 .61 .77 .54 .72 .52 .86 .50 | .72 .76 .68 .77 .79 .78 .73 .70 |
| Gradient norm clipped to 1.0 | .59 .58 .79 .53 .70 .54 .77 .52 | .75 .68 .71 .79 .84 .81 .77 .72 |
| Learning rate 0.0003 | .58 .58 .67 .54 .54 .54 .69 .53 | not run |
| Learning rate 0.0003 and clipping | .59 .57 .70 .50 .55 .55 .71 .53 | not run |
| Batch order shuffled over all meetings | .50 .54 .52 .57 .57 .61 .63 .63 | .69 .64 .65 .68 .72 .77 .75 .80 |
| Batch order shuffled over all meetings, learning rate 0.0003 | .51 .51 .48 .50 .48 .49 .49 .50 | .65 .64 .64 .65 .66 .70 .72 .73 |

Findings:

1. The gradients were small (median norm about 0.4). Clipping changed almost nothing, so large updates were not the cause.
2. A lower learning rate alone made the jumps smaller but did not remove them. The jumps fell on the same epochs (3, 5 and 7) in every setting with the old batch order, which pointed to the order of the meetings.
3. In the first run, the training loop took all batches of one meeting in a row before moving to the next meeting. At the end of an epoch the network was therefore pulled toward the last meetings it saw. With the batch order shuffled over all meetings, the jumps disappeared. What remains is ordinary overfitting after a few epochs, which the choice of the epoch on the held-out meetings handles.
4. The shuffled order with the learning rate 0.0003 gave the smoothest curves and the lowest validation loss (0.48 for model 2 against 0.50, and 0.64 for model 3 against 0.68).

The fix therefore has two parts: the batches are shuffled over all meetings (`batch_rows` in `training.py`), and the learning rate is 0.0003 (`configs/variant2_graph.yaml`). Each batch still holds steps of one meeting only, so the padding is unchanged.

## 8. Second run on 20 training meetings, after the fix

The `train` and `dev` stages were run again on the same 20 meetings, with the fix. Collection 1 was kept, because it is decided by the expert and does not depend on the network. Collections 2 and 3 and all six models were made again. Both stages finished without errors, and the automatic identity checks of the `dev` stage passed again. The `train` stage took about 35 minutes and the `dev` stage 74 minutes. The test stage was not run again.

### 8.1 Training histories

Validation loss per epoch, on the 2 held-out training meetings (the selected epoch in bold):

| Model | Epochs 1 to 8 |
|---|---|
| `turn`, model 2 | .52 .50 .53 **.48** .50 .52 .50 .51 |
| `turn`, model 3 | .61 .55 **.55** .58 .57 .58 .59 .60 |
| `noturn`, model 2 | .55 .54 .53 .52 .52 .54 **.48** .52 |
| `noturn`, model 3 | .64 .66 **.63** .64 .64 .63 .65 .68 |

The large jumps of the first run are gone in both versions.

### 8.2 Dev

| System | Dev DER | Confusion | Speaker count error | Note |
|---|---|---|---|---|
| Expert | 20.47 | 4.54 | 0.45 | upper reference |
| **Graph `turn`, selected** | **21.31** | **5.16** | 2.00 | model 3, offset 0 |
| Step 2 scorer, trained on the same 20 meetings | 23.41 | | 2.10 | from the step 2 check |
| Step 2 scorer, full run | 24.07 | 7.87 | 1.85 | the selected scorer of step 2, trained on all training meetings |
| Tuned diart | 26.73 | 10.09 | 2.40 | |
| Graph `noturn`, selected | 27.09 | 11.29 | 2.10 | model 3, offset +1 |

Paired bootstrap on dev (10,000 resamples, 95% interval of the DER difference):

| Comparison | Difference | 95% interval |
|---|---|---|
| Graph `turn` against tuned diart | -5.42 | [-7.64, -3.48] |
| Graph `turn` against the full step 2 scorer | -2.76 | [-4.12, -1.60] |
| Graph `noturn` against tuned diart | +0.36 | [-2.52, +3.74] |
| Graph `turn` against graph `noturn` | -5.78 | [-9.83, -2.13] |

Errors by type (share of scored time):

| System | Confusion | Merge | Split | Swap | Missing people |
|---|---|---|---|---|---|
| Tuned diart | 10.09 | 0.00 | 2.42 | 7.68 | 0 |
| Step 2 scorer, full run | 7.87 | 0.00 | 2.83 | 5.05 | 0 |
| Graph `turn` | 5.16 | 0.00 | 1.38 | 3.78 | 0 |
| Graph `noturn` | 11.29 | 1.28 | 0.28 | 9.73 | 3 |
| Expert | 4.54 | 0.00 | 0.47 | 4.07 | 0 |

What this shows:

- With the fix, graph `turn` model 3 reaches 21.31 on dev, close to the expert (20.47). It is better than the step 2 scorer trained on the same 20 meetings (23.41), and better than the full step 2 scorer trained on all training meetings (24.07). Most of the gain is in confusion, through fewer swaps and splits.
- Graph `noturn` does not improve on tuned diart. It merges some people (3 people are missing) and makes many swaps. The difference between the two versions is the turn-taking edges, so in this check the gain comes from them.
- Model 3 of `turn` is stable across offsets (21.3 to 24.9 DER). Model 2 of both versions is still sensitive to the offset, but it is not selected.

Limits of this check: it uses 20 of the 206 training meetings, the models and offsets were selected on the same 20 dev recordings on which they are compared, and dev contains only AMI and ICSI. The check shows that the fix works. It does not replace the full run and the test set.

## 9. Full run: training and dev

The full run used all training meetings, the settings of section 3 and 2 workers. The `train` stage finished on 11 December 2026 at 22:51, the `dev` stage on 12 December at 01:07 and the `test` stage at 01:55. The collections take 311 MB in `cache/variant2_graph/samples/`. The automatic identity checks of the `dev` stage passed: the `diart` policy and the expert policy were byte-identical to tuned diart and to the expert of step 2 on all 20 dev recordings.

### 9.1 Training

185 meetings were used for training and the rest of the 206 for the choice of the epoch. Validation loss per epoch, on the held-out training meetings (the selected epoch in bold):

| Model | Epochs 1 to 8 | Validation accuracy |
|---|---|---|
| `turn`, model 1 | .197 .187 .185 .180 .179 .176 .176 **.173** | 0.941 |
| `turn`, model 2 | .509 .492 .489 **.476** .492 .485 .492 .507 | 0.835 |
| `turn`, model 3 | .478 .474 .467 .465 .470 **.462** .470 .477 | 0.848 |
| `noturn`, model 1 | .203 .193 .189 .188 .184 .181 .182 **.179** | 0.939 |
| `noturn`, model 2 | .491 .485 .484 .478 .478 .481 **.472** .480 | 0.840 |
| `noturn`, model 3 | .521 .520 .506 .504 .507 .501 **.500** .508 | 0.839 |

All curves are smooth. The losses of different models are not directly comparable, because each model is validated on the steps its own collections contain.

### 9.2 Dev

Dev DER of every model and offset (speaker-count error in brackets; a model is eligible if this error is at most 2.9, which is the error of tuned diart plus 0.5):

| Model | Offset -1 | Offset 0 | Offset +1 | Offset +2 |
|---|---|---|---|---|
| `turn`, model 1 | 44.37 (1.20) | 38.23 (0.80) | 35.64 (1.50) | 35.63 (3.95, not eligible) |
| `turn`, model 2 | 25.51 (0.75) | 23.50 (1.55) | 22.74 (2.60) | 25.23 (3.35, not eligible) |
| `turn`, model 3 | 22.46 (0.40) | 21.71 (0.85) | **20.33 (2.55)** | 21.74 (4.00, not eligible) |
| `noturn`, model 1 | 42.10 (1.10) | 44.25 (0.90) | 37.90 (1.65) | 40.74 (5.20, not eligible) |
| `noturn`, model 2 | 23.38 (0.75) | 24.30 (5.80, not eligible) | 23.61 (7.95, not eligible) | 23.96 (8.45, not eligible) |
| `noturn`, model 3 | 23.40 (0.75) | 21.60 (1.10) | **20.27 (1.80)** | 21.34 (1.85) |

Selected systems and references:

| System | DER | Confusion | Speaker count error |
|---|---|---|---|
| Expert | 20.47 | 4.54 | 0.45 |
| **Graph `noturn`** (model 3, offset +1) | **20.27** | **4.28** | 1.80 |
| **Graph `turn`** (model 3, offset +1) | **20.33** | 4.53 | 2.55 |
| Step 2 scorer | 24.07 | 7.87 | 1.85 |
| Tuned diart | 26.73 | 10.09 | 2.40 |

Paired bootstrap on dev (difference with its 95% interval; a negative value means that the first system is better):

| Comparison | AMI (18) | ICSI (2) | All (20) |
|---|---|---|---|
| Graph `turn` vs tuned diart | **-6.64 [-9.41, -4.42]** | -5.40 [-6.79, -2.05] | **-6.40 [-8.62, -4.48]** |
| Graph `turn` vs step 2 scorer | **-4.34 [-5.86, -2.98]** | -1.24 [-2.57, +1.95] | **-3.74 [-4.96, -2.57]** |
| Graph `noturn` vs tuned diart | **-6.62 [-9.36, -4.41]** | -5.77 [-6.76, -3.38] | **-6.46 [-8.65, -4.59]** |
| Graph `noturn` vs step 2 scorer | **-4.33 [-6.07, -2.81]** | -1.61 [-2.54, +0.63] | **-3.80 [-5.19, -2.54]** |
| Graph `turn` vs graph `noturn` | -0.01 [-0.46, +0.40] | +0.37 [-0.03, +1.33] | +0.06 [-0.30, +0.43] |

Errors by type on dev (share of scored time):

| System | Confusion | Merge | Split | Swap | Missing people |
|---|---|---|---|---|---|
| Tuned diart | 10.09 | 0.00 | 2.42 | 7.68 | 0 |
| Step 2 scorer | 7.87 | 0.00 | 2.83 | 5.05 | 0 |
| Graph `turn` | 4.53 | 0.00 | 0.29 | 4.24 | 0 |
| Graph `noturn` | 4.28 | 0.00 | 0.31 | 3.96 | 0 |
| Expert | 4.54 | 0.00 | 0.47 | 4.07 | 0 |

On dev, both versions reach the level of the expert and improve on the step 2 scorer by about 3.8 points. The two versions do not differ. The gain over step 2 comes mostly from fewer split errors (2.83 to about 0.3) and fewer swaps (5.05 to about 4.1). The best of 24 candidates was selected on the same 20 recordings, so these dev values are somewhat optimistic.

## 10. Full run: test

The `test` stage was run once on all four test sets (380 recordings, 69 hours). The training data and the dev role contain only AMI and ICSI, so NOTSOFAR-1 and VoxConverse were never used for training or selection.

### 10.1 DER and its components

DER / confusion / false alarm / missed speech, in percent.

| Dataset (files) | Tuned diart | Step 2 scorer | Graph `turn` | Graph `noturn` |
|---|---|---|---|---|
| AMI (16) | 29.74 / 13.72 / 3.31 / 12.70 | 24.58 / 9.27 / 3.51 / 11.80 | 19.92 / 5.18 / 3.72 / 11.03 | 19.45 / 4.38 / 3.68 / 11.38 |
| ICSI (3) | 45.36 / 17.12 / 9.39 / 18.86 | 39.06 / 11.31 / 9.65 / 18.11 | 35.01 / 7.39 / 9.81 / 17.82 | 36.74 / 9.12 / 9.76 / 17.87 |
| NOTSOFAR-1 (129) | 43.87 / 16.72 / 2.25 / 24.90 | 43.27 / 17.07 / 2.51 / 23.70 | 40.83 / 14.83 / 2.63 / 23.37 | 39.53 / 12.39 / 2.41 / 24.73 |
| VoxConverse (232) | 25.08 / 17.34 / 3.64 / 4.09 | 20.48 / 12.82 / 3.82 / 3.84 | 18.08 / 10.42 / 3.80 / 3.86 | 15.39 / 7.62 / 3.75 / 4.02 |
| All (380) | 31.18 | 27.44 | 24.68 | **22.80** |

diart reaches 35.93 on all test sets (section 9 of [../README.md](../README.md)).

### 10.2 Paired bootstrap

Difference (first system minus the second) with its 95% confidence interval. Rows with fewer than 30 recordings give intervals that are too narrow.

| Comparison | AMI | ICSI | NOTSOFAR-1 | VoxConverse | All |
|---|---|---|---|---|---|
| `noturn` vs tuned diart | **-10.29 [-12.38, -8.19]** | -8.62 [-17.51, +7.55] | **-4.33 [-5.47, -3.21]** | **-9.69 [-11.28, -8.15]** | **-8.38 [-9.50, -7.30]** |
| `noturn` vs diart | **-12.09 [-16.54, -7.52]** | **-10.46 [-14.90, -7.21]** | **-10.43 [-12.11, -8.80]** | **-14.70 [-16.93, -12.49]** | **-13.13 [-14.67, -11.66]** |
| `noturn` vs step 2 scorer | **-5.13 [-7.28, -3.43]** | **-2.32 [-3.47, -1.33]** | **-3.74 [-4.81, -2.73]** | **-5.09 [-6.46, -3.83]** | **-4.64 [-5.52, -3.81]** |
| `turn` vs tuned diart | **-9.82 [-12.08, -7.39]** | **-10.35 [-17.69, -4.15]** | **-3.04 [-4.32, -1.83]** | **-6.99 [-8.38, -5.60]** | **-6.50 [-7.45, -5.50]** |
| `turn` vs diart | **-11.61 [-15.80, -7.48]** | **-12.19 [-20.27, -7.38]** | **-9.14 [-10.78, -7.59]** | **-12.00 [-13.85, -10.19]** | **-11.25 [-12.51, -9.97]** |
| `turn` vs step 2 scorer | **-4.66 [-6.86, -2.75]** | -4.05 [-13.71, +0.48] | **-2.45 [-3.57, -1.37]** | **-2.40 [-3.63, -1.14]** | **-2.76 [-3.61, -1.90]** |
| `turn` vs `noturn` | +0.48 [-0.36, +1.69] | -1.73 [-11.70, +3.95] | **+1.29 [+0.46, +2.14]** | **+2.70 [+1.61, +3.89]** | **+1.89 [+1.14, +2.68]** |

The confusion differences follow the DER differences closely (for example `noturn` vs step 2 scorer on all test sets: -4.91 [-5.78, -4.09]; `turn` vs `noturn`: +2.27 [+1.53, +3.07]).

### 10.3 Recordings

Change in DER of each recording (a change within 0.05 points counts as equal):

| Comparison | Dataset | Better | Equal | Worse | Median change | Worse by more than 5 points |
|---|---|---|---|---|---|---|
| `noturn` vs tuned diart | AMI | 16 | 0 | 0 | -9.76 | 0 |
| | ICSI | 2 | 0 | 1 | -11.78 | 1 |
| | NOTSOFAR-1 | 101 | 0 | 28 | -4.63 | 8 |
| | VoxConverse | 185 | 12 | 35 | -5.43 | 7 |
| | All | 304 | 12 | 64 | -5.22 | 16 |
| `noturn` vs step 2 scorer | AMI | 16 | 0 | 0 | -3.85 | 0 |
| | ICSI | 3 | 0 | 0 | -2.02 | 0 |
| | NOTSOFAR-1 | 91 | 0 | 38 | -3.05 | 3 |
| | VoxConverse | 155 | 23 | 54 | -1.82 | 10 |
| | All | 265 | 23 | 92 | -2.18 | 13 |
| `turn` vs tuned diart | All | 281 | 13 | 86 | -4.24 | 26 |
| `turn` vs step 2 scorer | All | 239 | 24 | 117 | -1.24 | 27 |

Graph `noturn` improves 80% of the recordings against tuned diart (step 2 scorer: 62%), and only 16 recordings become worse by more than 5 points (step 2 scorer: 43). It improves every AMI recording against both references.

### 10.4 Interpretation

- **The graph network improves clearly on the step 2 scorer.** Graph `noturn` lowers test DER from 27.44 to 22.80, and the interval lies entirely below zero on every dataset. Against diart, the whole method lowers DER from 35.93 to 22.80, by 13.13 points (37% relative).
- **The gain transfers to unseen data.** VoxConverse and NOTSOFAR-1 were never used for training or selection, and both improve significantly. NOTSOFAR-1, where the step 2 scorer gave no significant gain, now improves by 4.33 points against tuned diart.
- **The turn-taking edges do not help, and on test they hurt.** On dev both versions were equal. On test, `turn` is worse than `noturn` by 1.89 points overall, and significantly so on NOTSOFAR-1 and VoxConverse. On AMI and ICSI, the meeting corpora on which the models were trained, the difference is not significant. A likely explanation is that the turn-taking patterns learned on AMI and ICSI meetings do not carry over to broadcast speech and to other meetings, but this was not tested.
- **The gain lies in confusion.** False alarm and missed speech change little, and confusion falls on every dataset. This is expected, because the network only changes which speaker a voice is assigned to.

## 11. Conclusion

Joint reasoning over all voices of a chunk and all known speakers, learned with DAgger, improves online speaker assignment well beyond the per-pair scorer of step 2: test DER falls from 27.44 to 22.80, and from 35.93 for diart. The question that step 3 was built to answer has a negative answer: in the form used here, the turn-taking edges between speakers do not add to this gain, and they reduce it on corpora outside the training domain. The gain comes from the graph over voices and speakers itself.

## 12. Use

```
python scripts/run_variant2_graph.py train --workers 2
python scripts/run_variant2_graph.py dev --workers 2
python scripts/run_variant2_graph.py test --workers 2
```

The front-end caches are reused and are not computed again. The dev stage needs the dev results of step 2 (`results/variant2b/`), and the test stage needs its test results, because both versions are compared with the selected step 2 scorer. Every stage resumes where it stopped.

## 13. Outputs

```
cache/variant2_graph/samples/
  round1/                          collection 1 (expert), shared by both versions
  <version>/round<k>/              collections 2 and 3 of each version
results/variant2_graph/
  models/<version>_round<k>.pt     model k of each version, with its training history (.csv)
  <system>/<role>/<dataset>/       rttm, timings, scores and fingerprint
  dev.csv                          dev results of all models and offsets, tuned diart, the step 2 scorer, diart policy and expert
  selection.json                   selected model and offset of each version
  bootstrap_dev.csv                each version against tuned diart and the step 2 scorer, and turn against noturn, on dev
  error_types_dev.csv              merge, split and swap shares on dev
  test_results.csv                 test results of tuned diart, diart, the step 2 scorer and both versions
  bootstrap_test.csv               each version against tuned diart, diart and the step 2 scorer, and turn against noturn, on test
```

## 14. Limitations

- Speaker memory is carried by features (continuity, time since the speaker spoke, number of updates), not by a learned recurrent state such as a GRU. A recurrent state would need training on whole sequences instead of single steps.
- The training data is the same as in step 2: about 1,000 new-speaker events and 185 training meetings, which is small for a network with about 50,000 parameters.
- The models and offsets are selected on 20 dev recordings from AMI and ICSI only.
- The turn-taking edges are learned from AMI and ICSI meetings only, which may explain why they hurt on NOTSOFAR-1 and VoxConverse (section 10.4).
- Each setting was trained once, with the seed 42. The variation between runs with other seeds was not measured.
- The latency is that of diart in this project, 5 s. Shorter latencies were not tested.

## 15. Status

### 15.1 State of the work

| Item | State |
|---|---|
| Code of step 3 (`src/dlstg/variant2/graph/`, `scripts/run_variant2_graph.py`, `configs/variant2_graph.yaml`) | complete and verified (section 5), including the fix of section 7 |
| Change to step 2 | one behaviour-preserving change in `variant2/clustering.py`: recording a step moved into a method `record`, so that step 3 can override it; checked afterwards on 2 AMI dev recordings, the step 2 `diart` policy is still identical to tuned diart (2 of 2) |
| First run on 20 training meetings | complete (section 6) |
| Investigation and fix of the unstable training | complete (section 7) |
| Second run on 20 training meetings | `train` and `dev` complete (section 8) |
| Full run (`train`, `dev`, `test`) | complete (sections 9 to 11); outputs in `cache/variant2_graph/` and `results/variant2_graph/` |
| Count of better and worse test recordings (section 10.3) | computed afterwards from the saved outputs with the scoring of `dlstg.evaluation.bootstrap`; not part of the `test` stage, so not written to `results/` |

The runs on 20 meetings used a temporary folder outside the project, which may be deleted at any time. Their results are recorded in this page.

### 15.2 Problems met

| Problem | Cause | What to do |
|---|---|---|
| `WinError 1455` (the paging file is too small) | a third PyTorch process was started while a run with 2 workers was active; the machine has 15.7 GB of memory and a limited paging file on C: | do not start any other PyTorch process during a run with 2 workers, and do not use more than 2 workers |
| A stage stopped before it finished | the shell running it was closed | run the same command again; every stage skips the recordings and models that are already complete |
| Graph models 2 and 3 trained unstably in the first run | the batches of one meeting were taken in a row (section 7) | fixed |

### 15.3 Repeating the runs

Step 3 is complete, and its results are final, as for step 2. Nothing remains to be run. The commands of section 12 repeat the full run, and every stage resumes where it stopped.

**Repeating a run on 20 training meetings (only if needed).** Copy `configs/experiment.yaml` and `configs/variant2_graph.yaml` to a folder outside the project. In the copy of `experiment.yaml`, set `runtime.results_dir` to a new folder and `runtime.cache_dir` to the absolute path of the project's `cache` folder. In the copy of `variant2_graph.yaml`, set `samples_root` to a new folder. Inside the new results folder, copy `results/variant1b/`, `results/baselines/diart/` and `results/variant2b/`, because the `dev` and `test` stages compare with them. Then run:

```
python scripts/run_variant2_graph.py train --workers 2 --limit 10 --experiment <copy of experiment.yaml> --settings <copy of variant2_graph.yaml>
python scripts/run_variant2_graph.py dev --workers 2 --experiment <copy of experiment.yaml> --settings <copy of variant2_graph.yaml>
```
