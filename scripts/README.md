# Reproduction

Every result of the report is produced by the scripts in this folder and by one notebook. The steps below are listed in the order in which they depend on each other. All commands are run from the repository root.

## Environment

The experiments were run with Python 3.11, PyTorch with CUDA on one NVIDIA RTX 4050 laptop GPU, `pyannote.audio` 3.4.0 and `diart` 0.9.2.

```
pip install -e ".[eval]"
```

The pyannote models are gated on Hugging Face. Their user conditions must be accepted once on the model pages, and an access token must be available, either through `huggingface-cli login` or through the `HF_TOKEN` environment variable.

## Steps

1. **Data.** Download the corpora, convert them to RTTM and UEM, and arrange them into the fixed splits.
   ```
   python scripts/download_data.py ami icsi notsofar voxconverse
   python scripts/prepare_data.py
   python scripts/organize_splits.py
   ```
2. **Baselines.** Evaluate the reference systems on the test role. LS-EEND is evaluated on AMI only.
   ```
   python scripts/evaluate_baselines.py diart pyannote turn_spectral
   python scripts/evaluate_baselines.py lseend --datasets ami
   ```
3. **Front-end cache.** Run diart's front end once per recording and store its outputs, then verify that the replay reproduces live diart on the development and test roles.
   ```
   python scripts/cache_frontend.py --role train
   python scripts/cache_frontend.py --role dev
   python scripts/cache_frontend.py --role test
   python scripts/check_replay.py --role dev
   python scripts/check_replay.py --role test
   ```
4. **Variant 1.** Run `notebooks/variant1_design_with_diart.ipynb` from top to bottom. It trains the three next-speaker priors, tunes the prior weight on the development role and evaluates the selected system on the test role.
5. **Variant 1B.** Run the stages in this order. The `fairness` stage tunes diart's new-speaker threshold, which every later comparison uses as the tuned baseline.
   ```
   python scripts/run_variant1b.py oracle
   python scripts/run_variant1b.py continuity
   python scripts/run_variant1b.py graph
   python scripts/run_variant1b.py fairness
   python scripts/run_variant1b.py test
   python scripts/run_variant1b.py bootstrap --role dev
   python scripts/run_variant1b.py bootstrap --role test
   python scripts/run_variant1b.py truehistory
   python scripts/run_variant1b.py errors
   python scripts/run_variant1b.py memory
   ```
6. **Variant 2, step 2.** Train the learned scorer with DAgger, select the round and offset on the development role, and evaluate on the test role.
   ```
   python scripts/run_variant2.py train
   python scripts/run_variant2.py dev
   python scripts/run_variant2.py test
   ```
7. **Variant 2, step 3.** The graph network with seed 42, with seed 7391, and with true turn-taking history.
   ```
   python scripts/run_variant2_graph.py train
   python scripts/run_variant2_graph.py dev
   python scripts/run_variant2_graph.py test
   python scripts/run_variant2_graph.py train --settings configs/variant2_graph_seed7391.yaml
   python scripts/run_variant2_graph.py dev --settings configs/variant2_graph_seed7391.yaml
   python scripts/run_variant2_graph.py test --settings configs/variant2_graph_seed7391.yaml
   python scripts/run_variant2_graph.py train --settings configs/variant2_graph_true.yaml
   python scripts/run_variant2_graph.py dev --settings configs/variant2_graph_true.yaml
   python scripts/run_variant2_graph.py test --settings configs/variant2_graph_true.yaml
   ```
8. **Latency.** Re-evaluate the selected systems at 1 s and 0.5 s latency from the same cache.
   ```
   python scripts/run_latency.py 1
   python scripts/run_latency.py 0.5
   ```
9. **Report numbers and figures.** Compute the pooled offline baselines and the controlled LS-EEND comparison, and draw Figures 2 to 4.
   ```
   python scripts/report_numbers.py
   python scripts/report_figures.py
   ```

## Resuming and stored results

The evaluation runner skips a recording whose outputs and scores already exist, and the training stages reuse a checkpoint that is already stored. Because the trained checkpoints and the selected outputs are tracked in `results/`, steps 5 to 9 can be re-run on top of the stored results without retraining. The stored results are described in [../results/README.md](../results/README.md).

## Scripts

| Script | Purpose |
|---|---|
| `download_data.py` | Downloads the selected corpora into `data/raw/`. |
| `prepare_data.py` | Converts the raw corpora to the common RTTM and UEM format in `data/prepared/`. |
| `organize_splits.py` | Arranges the prepared recordings into `data/splits/<role>/<corpus>/`. |
| `evaluate_baselines.py` | Runs and scores the reference systems. |
| `cache_frontend.py` | Stores diart's front-end outputs per recording in `cache/`. |
| `check_replay.py` | Replays diart from the cache and verifies that it matches live diart. |
| `run_variant1b.py` | Runs one stage of Variant 1B. |
| `run_variant2.py` | Trains, selects and tests the learned scorer of Variant 2, step 2. |
| `run_variant2_graph.py` | Trains, selects and tests the graph network of Variant 2, step 3. |
| `run_latency.py` | Evaluates the selected systems at a lower latency. |
| `report_numbers.py` | Computes the report values that are not stored by the workflows. |
| `report_figures.py` | Draws the result figures of the report. |
