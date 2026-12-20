# Source Code

The `dlstg` package contains every component of the study. It is installed in editable mode from the repository root (`pip install -e ".[eval]"`). The modules are listed in the order in which the pipeline uses them.

## Modules

| Module | Purpose |
|---|---|
| `settings.py` | The global seed (42) and the process environment. |
| `experiment.py` | Loads `configs/experiment.yaml`, resolves the corpora of each role, checks that the roles are disjoint, and computes the experiment fingerprint. |
| `data/` | Download (`sources/`, `download.py`, `transfer.py`, `parquet_audio.py`), conversion of each corpus to RTTM and UEM (`prepare/`), and arrangement of the files into the fixed splits (`organize.py`). |
| `evaluation/` | Scoring with pyannote.metrics (`metrics.py`), the evaluation runner that writes RTTM files, timings, scores and fingerprints (`runner.py`), the paired stratified bootstrap (`bootstrap.py`), the decomposition of speaker confusion into split, swap and merge errors (`error_types.py`), and the collection of score tables (`report.py`). |
| `baselines/` | The reference systems: diart (`diart_system.py`), pyannote 3.1 (`pyannote_system.py`), the turn-constrained spectral clustering system (`turn_spectral.py`) and LS-EEND run with its authors' code (`lseend_system.py`). |
| `replay/` | The front-end cache. diart's segmentation and embeddings are computed once per recording (`capture.py`, `cache.py`), and the assignment step is replayed from the cache (`system.py`). `check.py` verifies that the replay reproduces live diart exactly. |
| `turntaking/` | The dynamic turn-taking graph, updated once per 0.5 s step from the emitted activity (`graph.py`), and the next-speaker prior network of Variant 1 (`model.py`). |
| `variant1b/` | Variant 1B: per-pair history scores gated to near-ties (`clustering.py`, `history.py`, `systems.py`), the oracle and true-history diagnostics (`oracle.py`, `oracle_new.py`, `true_history.py`), and the staged tuning and test workflow (`tuning.py`, `workflow.py`). |
| `variant2/` | Variant 2, step 2: the decision features (`features.py`), the learned scorer (`model.py`), joint Hungarian matching with a new-speaker column per voice (`matching.py`), the clustering that applies it (`clustering.py`, `system.py`), DAgger training (`training.py`) and the workflow (`workflow.py`, `runner.py`). |
| `variant2/graph/` | Variant 2, step 3: the graph matching network over local voices and known speakers (`model.py`, `features.py`), its clustering and true-history version (`clustering.py`, `system.py`), training (`training.py`) and workflow (`workflow.py`, `runner.py`). |
| `latency/` | Re-evaluation of the selected systems at 1 s and 0.5 s latency from the same cache (`cache.py`, `workflow.py`). |

## Conventions

- Every decision is causal: a decision at a step uses audio up to that step and the system's own earlier decisions only. Reference labels are read only by the expert policy, by the training targets and by the true-history diagnostic.
- Every result is written through the evaluation runner, so outputs, timings, scores and fingerprints have the same layout for every system (see [../../results/README.md](../../results/README.md)).
- Long loops report their progress through `tqdm`.
