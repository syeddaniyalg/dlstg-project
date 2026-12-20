# Configuration

All settings are stored in YAML files in this folder. The global random seed (42) is defined once in `src/dlstg/settings.py`; the only other seed is the second training seed of the graph network, set in `variant2_graph_seed7391.yaml`.

## Files

| File | Content | Used by |
|---|---|---|
| `experiment.yaml` | Shared settings: audio sample rate, the corpora assigned to each role, the NOTSOFAR-1 device policy, the front end (5 s window, 0.5 s step, 5 s latency), the scoring protocol (no collar, overlap included, scored inside the UEM) and the runtime paths. | every script |
| `baselines.yaml` | Settings of the four reference systems: diart thresholds, the pyannote 3.1 pipeline, the turn-based clustering system and the LS-EEND code and checkpoint. | `evaluate_baselines.py`, and the front-end cache |
| `variant1b.yaml` | Tuning grids of Variant 1B (continuity weight, margin, graph weight, new-speaker threshold), the speaker-count guard, the memory modes, the true-history diagnostic and the location of the Variant 1 priors. | `run_variant1b.py` |
| `variant2.yaml` | Variant 2, step 2: DAgger rounds, network width, training settings and the new-speaker offset grid. | `run_variant2.py` |
| `variant2_graph.yaml` | Variant 2, step 3 (graph network), seed 42: the `turn` and `noturn` versions, two layers of width 32, training settings and the offset grid. | `run_variant2_graph.py` |
| `variant2_graph_seed7391.yaml` | The same model trained with seed 7391. It reuses the expert samples of the seed-42 run. | `run_variant2_graph.py --settings` |
| `variant2_graph_true.yaml` | The true-history diagnostic: the turn-taking graph is updated from the reference instead of from the system's own decisions. | `run_variant2_graph.py --settings` |

## Experiment fingerprint

Every result folder contains a `fingerprint.json`. It records a digest of the audio, front-end and scoring settings, the NOTSOFAR-1 device policy and the seed, together with a digest of the recording list of the split, so that outputs produced under different settings or splits cannot be mixed when tables are collected.
