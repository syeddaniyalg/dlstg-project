# Configuration

The experiments are controlled by two files. Settings that every system shares live in one place, so that the baselines and our own model are trained, tuned and tested under the same conditions.

## `experiment.yaml`: shared and fixed

| Section | Content |
|---|---|
| `audio` | Sample rate (16 kHz) |
| `splits` | The datasets of each role and the source split they come from: `train` (AMI, ICSI), `dev` (AMI, ICSI), `test` (AMI, ICSI, NOTSOFAR-1, VoxConverse). Also the NOTSOFAR-1 device choice (`first`: one device per meeting). |
| `frontend` | The diart front end used by the diart baseline and by our model: `pyannote/segmentation`, `pyannote/embedding`, 5 s buffer, 0.5 s step, 5 s latency |
| `scoring` | No collar, overlapping speech included, scored inside the UEM region |
| `runtime` | Device, results folder, front-end cache folder, the largest number of parallel GPU processes (`max_gpu_workers`), and the roles whose cache is stored at half precision to save disk space (`compact_cache_roles`, the training split only; dev and test stay exact). These settings do not enter the fingerprint, because they do not change any result. |

The seed (42) is not in this file. It is defined once in `src/dlstg/settings.py`.

These rules are enforced in code:

- **Roles are disjoint.** Before an evaluation, and after the splits are organized, every pair of roles is checked to share no recording.
- **Only listed datasets are used.** Loading a dataset that is not part of a role raises an error.
- **The front end cannot be changed per system.** A system that uses the shared front end and also sets one of its keys raises an error.
- **Results carry a fingerprint.** Each output folder stores a short hash of the shared settings, the seed and the list of recordings. A run with different settings refuses to write into an existing folder, and the results table is checked to hold a single fingerprint per role and dataset.

Changing this file therefore means starting new result folders.

## `baselines.yaml`: per system

Only the settings that belong to one baseline: diart's thresholds and batch size, the pyannote pipeline, the settings of the turn-based system, and the paths of LS-EEND. The systems are described in [../notebooks/README.md](../notebooks/README.md).

## `variant1b.yaml`: variant 1B

The weight grids of the two history terms (`continuity_grid`, `graph_grid`), the near-tie margins of the history bonus (`margin_grid`), the speaker-count guard used in selection (`max_extra_speaker_error`), the values of diart's new-speaker threshold tried in the fairness stage (`delta_grid`), and the location of the trained turn-taking checkpoints of variant 1 that are reused. The variant is described in [../src/dlstg/variant1b/README.md](../src/dlstg/variant1b/README.md).

## `variant2.yaml`: variant 2

The number of training rounds, how often samples are recorded, the size and training settings of the scorer, where the samples are stored, and the new-speaker offsets used during collection and tried on dev. The variant is described in [../src/dlstg/variant2/README.md](../src/dlstg/variant2/README.md).

## `variant2_graph.yaml`: graph matching network (step 3 of variant 2)

The two versions to train (with and without turn-taking edges), the number of rounds, how often samples are recorded, the size of the network (hidden units and message-passing layers), its training settings, where the samples are stored, and the new-speaker offsets used during collection and tried on dev. The network is described in [../src/dlstg/variant2/graph/README.md](../src/dlstg/variant2/graph/README.md).

## `variant2_graph_seed7391.yaml`: second training seed for step 3

The same settings as `variant2_graph.yaml`, with three additions: the training seed (7391 instead of the project seed 42), the results folder (`results/variant2_graph_seed7391/`), and `expert_samples_root`, which points to the expert collection of seed 42. The expert's decisions do not depend on the seed, so that collection is reused; collections 2 and 3 and all models are made again under `cache/variant2_graph_seed7391/`. A seed other than 42 is refused unless it has its own results folder and names the expert collection.

## `variant2_graph_true.yaml`: true turn-taking diagnostic for step 3

The same settings as `variant2_graph.yaml` (seed 42), with `true_turn_taking: true`, its own results folder (`results/variant2_graph_true/`) and its own samples (`cache/variant2_graph_true/samples/`). The turn-taking graph is built from the reference instead of from the system's own decisions, so this is a diagnostic, not an online system. All three collections are made again, because the recorded graph features change. The setting is refused unless it has its own results and samples folders. The diagnostic is described in [../src/dlstg/variant2/graph/README.md](../src/dlstg/variant2/graph/README.md).

## `cleaner.yaml`: online speaker cleaner

The systems to clean (`systems`), the seconds of speech a new speaker needs before it is shown (`confirm_grid`), what happens to the speech of a speaker that is not yet confirmed (`modes`: `drop` or `merge` into the closest confirmed speaker), the seconds of silence after which an unconfirmed speaker is removed (`expire_grid`), and how many DER points a setting may cost on dev to be selected (`max_der_increase`). The cleaner is described in [../src/dlstg/cleaner/README.md](../src/dlstg/cleaner/README.md).

## Use for our model

Training reads the `train` role, model selection and threshold tuning read the `dev` role, and the final results read the `test` role, all through `load_experiment()` and `load_split()`. The model uses the same `frontend` section, and its results are written under `results/<model name>/` with the same fingerprint and scoring.
