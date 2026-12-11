# Front-End Cache and Replay

This package is stage 0 of variant 1B. It lets the speaker-matching step of diart be run many times, for example once per value of a tuning weight, without running the neural networks again each time. It has been implemented but not yet run.

## 1. Idea

At every 0.5 s step, diart does two things:

1. **Front end (GPU).** The segmentation model finds up to three local voices in the 5 s buffer, and the embedding model gives one embedding per voice. This depends on the audio only.
2. **Matching and output (CPU).** Each local voice is matched to a known speaker, and the overlapping buffers are combined into the final output. This is the part that variant 1B changes.

The front end does not depend on any matching decision. It is therefore computed once per recording and stored. Every later run reads the stored outputs and repeats only the matching and output steps. This is called a replay.

## 2. Modules

| Module | Content |
|---|---|
| `cache.py` | The stored record of one recording (segmentation, embeddings, chunk times, time shift) and the cache folder. A record is only used if its front-end settings match the current ones. |
| `capture.py` | Runs the real diart pipeline once and records the input of its matching step at every step. The live diart output is stored as well. |
| `system.py` | The replay loop and `ReplaySystem`. The loop reuses diart's own aggregation, binarization and output blocks. Later variants change only `make_clustering`, which receives the stored record and the evaluation item. |
| `check.py` | Compares replayed outputs with the stored live outputs, and with the scores of an earlier diart run. |

## 3. Protection against silent failures

When diart crashes inside its streaming loop, it catches the error, prints it, and returns a partial output. Without protection, this partial output would be saved and scored like a normal result. The following rules prevent this:

| Rule | Where |
|---|---|
| A diart run raises an error if diart caught an error, if fewer chunks were processed than expected, or if no output was produced | `baselines/diart_system.py` |
| A capture raises an error if the number of recorded steps differs from the number of chunks | `capture.py` |
| Cache files and RTTM files are written under a temporary name and renamed only when complete | `cache.py`, `evaluation/metrics.py` |
| A cached record is rejected if its step count or its front-end settings do not match | `cache.py` |
| Scoring stops with an error if any recording has no complete output, instead of skipping it | `evaluation/runner.py` |
| The number of parallel GPU processes is limited by `runtime.max_gpu_workers` (2 on the development laptop, where 4 processes ran out of memory) | `configs/experiment.yaml` |

## 4. Use

The cache is written to `cache/frontend/<dataset>/`, which is not tracked by git.

Cache the front end of the dev role with two parallel processes:

```
python scripts/cache_frontend.py --role dev --workers 2
```

Check that the replay reproduces diart exactly, and compare with the earlier diart run on dev:

```
python scripts/check_replay.py --role dev --reference results/variant1/v1_none_beta0.0
```

The check replays every recording with diart's own matching and requires that each replayed RTTM file is identical to the live diart output stored in the cache. With `--reference`, it also requires the same DER as the earlier run for each dataset. The replay outputs are written to `results/variant1b/diart_replay/`. No experiment of variant 1B should be run before this check passes.
