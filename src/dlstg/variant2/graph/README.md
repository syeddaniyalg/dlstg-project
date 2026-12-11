# Variant 2, Step 3: Graph Matching Network

Step 3 replaces the per-pair scorer of step 2 with a graph network over all voices of a chunk and all known speakers. It answers one question: does joint reasoning over voices and speakers, with or without turn-taking between speakers, add anything on top of a good per-pair scorer? Everything else is kept from step 2 (see [../README.md](../README.md)): the front-end cache, the labels, the expert, the DAgger training, the "new speaker" option, the joint matching, the offset on dev and the evaluation rules.

The step has been implemented and verified (section 5), and all stages have been run end to end on 20 training meetings (section 6). That run showed unstable training of the graph network, and the investigation of the cause was stopped before it was finished (section 7). The step has not yet been trained on the full training data. Section 11 describes how to continue.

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
| All stages end to end on 20 training meetings, with the full dev and test roles | see section 6 |

## 6. Check on 20 training meetings

Before the full run, all three stages were run on a reduced training set, with the full dev and test roles. The purpose was to test the pipeline end to end and to see how the network trains. It is not an official result.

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

The investigation uses only the saved samples of the 20 training meetings and the 2 held-out training meetings. Dev is not used. Each run retrains `turn` model 2 or model 3 with the settings of the `train` stage and changes one thing.

| Setting | `turn` model 2, validation loss, epochs 1 to 8 | `turn` model 3, validation loss, epochs 1 to 8 |
|---|---|---|
| As in the `train` stage (learning rate 0.001) | .59 .61 .77 .54 .72 .52 .86 .50 | .72 .76 .68 .77 .79 .78 .73 .70 |
| Gradient norm clipped to 1.0 | .59 .58 .79 .53 .70 .54 .77 .52 | .75 .68 .71 .79 .84 .81 .77 .72 |
| Learning rate 0.0003 | .58 .58 .67 .54 .54 .54 .69 .53 | not run (stopped) |
| Learning rate 0.0003 and clipping | .59 .57 .70 .50 .55 .55 .71 .53 | not run (stopped) |

Findings:

1. The gradients are small (median norm about 0.4, largest 3 to 10). Clipping changes almost nothing, so large updates are not the cause.
2. A lower learning rate makes the jumps smaller but does not remove them.
3. The jumps fall on the same epochs (3, 5 and 7) in every setting. All settings use the same seed and therefore the same order of meetings. The most likely cause is that order: the training loop takes all batches of one meeting in a row before moving to the next meeting (`batches` in `training.py`), so at the end of an epoch the network is pulled toward the last meetings it saw. The step 2 scorer uses the same loop but is a simpler model and is less affected.

The proposed fix is to keep each batch within one meeting (so the padding stays the same) but to shuffle the order of the batches over all meetings. A test of this fix was written but not run, because the work was stopped at this point.

## 8. Use

```
python scripts/run_variant2_graph.py train --workers 2
python scripts/run_variant2_graph.py dev --workers 2
python scripts/run_variant2_graph.py test --workers 2
```

The front-end caches are reused and are not computed again. The dev stage needs the dev results of step 2 (`results/variant2b/`), and the test stage needs its test results, because both versions are compared with the selected step 2 scorer. Every stage resumes where it stopped.

## 9. Outputs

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

## 10. Limitations

- Speaker memory is carried by features (continuity, time since the speaker spoke, number of updates), not by a learned recurrent state such as a GRU. A recurrent state would need training on whole sequences instead of single steps.
- The training data is the same as in step 2: about 1,000 new-speaker events and 185 training meetings, which is small for a network with about 50,000 parameters.
- The models and offsets are selected on 20 dev recordings from AMI and ICSI only.

## 11. Status and how to continue

### 11.1 State of the work

| Item | State |
|---|---|
| Code of step 3 (`src/dlstg/variant2/graph/`, `scripts/run_variant2_graph.py`, `configs/variant2_graph.yaml`) | complete and verified (section 5); not committed |
| Change to step 2 | one behaviour-preserving change in `variant2/clustering.py`: recording a step moved into a method `record`, so that step 3 can override it; checked afterwards on 2 AMI dev recordings, the step 2 `diart` policy is still identical to tuned diart (2 of 2) |
| Run on 20 training meetings | complete (section 6) |
| Investigation of the unstable training | stopped after 6 of 8 runs (section 7); the fix is not yet tested or applied |
| Full run (`train`, `dev`, `test`) | not started; `cache/variant2_graph/` and `results/variant2_graph/` do not exist yet in the project |

The run on 20 meetings and the investigation used a temporary folder outside the project. That folder may be deleted at any time, so this section describes everything needed to repeat the work without it.

### 11.2 Problems met so far

| Problem | Cause | What to do |
|---|---|---|
| `WinError 1455` (the paging file is too small) | a third PyTorch process was started while a run with 2 workers was active; the machine has 15.7 GB of memory and a limited paging file on C: | do not start any other PyTorch process during a run with 2 workers, and do not use more than 2 workers |
| A stage stopped before it finished | the shell running it was closed | run the same command again; every stage skips the recordings and models that are already complete |
| Graph models 2 and 3 train unstably and do worse than the step 2 scorer | most likely the order of the training batches (section 7) | continue with section 11.3 before the full run |

### 11.3 Steps to continue

**Step 1. Repeat the run on 20 training meetings (only if its outputs are no longer available).** Copy `configs/experiment.yaml` and `configs/variant2_graph.yaml` to a folder outside the project. In the copy of `experiment.yaml`, set `runtime.results_dir` to a new folder and `runtime.cache_dir` to the absolute path of the project's `cache` folder. In the copy of `variant2_graph.yaml`, set `samples_root` to a new folder. Inside the new results folder, copy `results/variant1b/` (tuned diart and its selection), `results/baselines/diart/` and `results/variant2b/` (the step 2 expert, the selected step 2 scorer and `selection.json`), because the `dev` and `test` stages compare with them. Then run:

```
python scripts/run_variant2_graph.py train --workers 2 --limit 10 --experiment <copy of experiment.yaml> --settings <copy of variant2_graph.yaml>
python scripts/run_variant2_graph.py dev --workers 2 --experiment <copy of experiment.yaml> --settings <copy of variant2_graph.yaml>
```

The `train` stage takes about 35 minutes and the `dev` stage about 65 minutes.

**Step 2. Test the proposed fix on the saved samples.** Retrain `turn` models 2 and 3 from the samples of step 1, with the batch order shuffled over all meetings, and compare the validation loss per epoch with section 7. The batches are built as follows: for every training meeting, shuffle its steps and cut them into batches of 128; then shuffle the list of all batches of all meetings, and take the batches in that order. Each batch still contains steps of one meeting only. Run it with the learning rate 0.001 and with 0.0003. Model 2 is trained on collection 1 and the version's collection 2; model 3 also on collection 3. Each run of 8 epochs takes about 2 minutes for model 2 and 3 minutes for model 3. Use only the 2 held-out training meetings to judge the result, never dev.

**Step 3. Decide.**

- If the validation loss becomes smooth (no jumps of about 0.2 between epochs), change `batches` in `training.py` to the shuffled order, and use the learning rate 0.0003 in `configs/variant2_graph.yaml` if it was clearly better. Check that `validation_scores` still gives the same value each time it is called on the same model (it uses a fixed generator), and that the unit checks of section 5 still pass.
- If the jumps remain, the cause is elsewhere. Possible next checks, in this order: a smaller network (hidden size 16 or one layer), weight decay, and the class balance of the "new speaker" target. Each check is again judged only on the held-out training meetings.

**Step 4. Confirm on 20 training meetings.** Delete the models and collections 2 and 3 of the run in step 1 (collection 1 is decided by the expert and does not depend on the network, so it can be kept), then run the `train` and `dev` stages of step 1 again. The fix is confirmed if both versions train smoothly and their dev DER is at least close to that of the step 2 scorer trained on the same meetings (23.41).

**Step 5. Full run.** Update sections 5 to 7 with the result of steps 2 to 4. Then run, one after the other:

```
python scripts/run_variant2_graph.py train --workers 2
python scripts/run_variant2_graph.py dev --workers 2
python scripts/run_variant2_graph.py test --workers 2
```

The expected time is about 6 to 7 hours in total: about 4 to 4.5 hours for `train` (five collections of 206 meetings at about 40 to 47 minutes each, plus six models), about 1.5 to 2 hours for `dev` (26 jobs on 20 recordings), and about 40 minutes for `test`. The collections need about 370 MB of disk space. The results of the full run are final and are reported whatever they show, as for step 2.

**Step 6. Report.** Write the dev and test results in this README, following sections 8 to 10 of the step 2 README, and update the status line at the top of this page and the step 3 entry in `../README.md`.
