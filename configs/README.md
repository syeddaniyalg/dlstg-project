# Configuration

The experiments are controlled by two files. Settings that every system shares live in one place, so that the baselines and our own model are trained, tuned and tested under the same conditions.

## `experiment.yaml`: shared and fixed

| Section | Content |
|---|---|
| `audio` | Sample rate (16 kHz) |
| `splits` | The datasets of each role and the source split they come from: `train` (AMI, ICSI), `dev` (AMI, ICSI), `test` (AMI, ICSI, NOTSOFAR-1, VoxConverse). Also the NOTSOFAR-1 device choice (`first`: one device per meeting). |
| `frontend` | The diart front end used by the diart baseline and by our model: `pyannote/segmentation`, `pyannote/embedding`, 5 s buffer, 0.5 s step, 5 s latency |
| `scoring` | No collar, overlapping speech included, scored inside the UEM region |
| `runtime` | Device and results folder |

The seed (42) is not in this file. It is defined once in `src/dlstg/settings.py`.

These rules are enforced in code:

- **Roles are disjoint.** Before an evaluation, and after the splits are organized, every pair of roles is checked to share no recording.
- **Only listed datasets are used.** Loading a dataset that is not part of a role raises an error.
- **The front end cannot be changed per system.** A system that uses the shared front end and also sets one of its keys raises an error.
- **Results carry a fingerprint.** Each output folder stores a short hash of the shared settings, the seed and the list of recordings. A run with different settings refuses to write into an existing folder, and the results table is checked to hold a single fingerprint per role and dataset.

Changing this file therefore means starting new result folders.

## `baselines.yaml`: per system

Only the settings that belong to one baseline: diart's thresholds and batch size, the pyannote pipeline, the settings of the turn-based system, and the paths of LS-EEND. The systems are described in [../notebooks/README.md](../notebooks/README.md).

## Use for our model

Training reads the `train` role, model selection and threshold tuning read the `dev` role, and the final results read the `test` role, all through `load_experiment()` and `load_split()`. The model uses the same `frontend` section, and its results are written under `results/<model name>/` with the same fingerprint and scoring.
