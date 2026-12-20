# Results

This folder holds the outputs on which the report is based. Only the systems and tables that appear in the report are stored. The outputs of individual tuning configurations are not stored; their scores are kept in the summary tables, and the workflows regenerate the outputs when a stage is run again.

## Layout of one evaluated system

```
results/<group>/<system>/<role>/<corpus>/
  rttm/<recording>.rttm    system output
  timings.jsonl            processing time and duration per recording
  scores.json              DER and its components, overlap DER, speaker-count error, real-time factor
  fingerprint.json         experiment and split digests and the seed
```

## Groups

| Group | Content |
|---|---|
| `baselines/` | diart with its published AMI settings, pyannote 3.1, the turn-constrained clustering system and LS-EEND (AMI only), on the test role. |
| `variant1/` | The three next-speaker priors with their training histories, the predictor check, the tuning table and the evaluated system at the selected weight (`beta = 0`) for the `full` and `none` priors. |
| `variant1b/` | The replayed diart (`diart_replay`), the tuned diart (`v1b_c0.0_d0.975`), the selected Variant 1B systems, the selection files (`selection.json`, `selection_fair.json`), and the tuning, test, bootstrap, error-type, memory and true-history tables. |
| `variant2b/` | Variant 2, step 2: the trained scorers of the three DAgger rounds (`models/`), the selected system (`v2_round2_o1.0`), the expert policy and the replayed diart on the development role, and the development, test, bootstrap and error-type tables. |
| `variant2_graph/` | Variant 2, step 3 with seed 42: the trained `turn` and `noturn` networks of the three rounds (`models/`), the selected systems (`g_turn_round3_o1.0`, `g_noturn_round3_o1.0`), the expert policy (`g_oracle`), and the development, test, bootstrap and error-type tables. |
| `variant2_graph_seed7391/` | The same network trained with seed 7391, with the same structure. |
| `variant2_graph_true/` | The true-history diagnostic, with the same structure; its selected systems use offset 2.0, and `bootstrap_true_vs_predicted.csv` compares it with the predicted-history systems. |
| `latency/` | The selected systems and the expert at 1 s and 0.5 s latency, with test and bootstrap tables per latency. |
| `report/` | Written by `scripts/report_numbers.py` and `scripts/report_figures.py`: the pooled offline baselines, the controlled LS-EEND comparison and the figures. |

## Correspondence with the report

| Report item | Source |
|---|---|
| Table 1 (splits) | `data/splits/` |
| Table 2 (pooled test results) | `test_results.csv` and `bootstrap_test.csv` of each group, `variant1/variant1_test_results.csv`, and `report/offline_pooled_test.csv` for pyannote 3.1 and the turn-based system |
| Table 3 (bootstrap intervals) | `variant1b/bootstrap_test.csv`, `variant2b/bootstrap_test.csv`, `variant2_graph/bootstrap_test.csv`, `variant2_graph_seed7391/bootstrap_test.csv` |
| Table 4 (error types) | `variant2_graph/error_types_dev.csv` |
| Table 5 (confusion and overlap DER) | `variant2_graph/test_results.csv` |
| Table 6 (LS-EEND) | `baselines/lseend/`, `latency/graph_noturn_l1/` and `report/lseend_bootstrap_test.csv` |
| Table 7 and Figure 4 (turn-taking term) | `variant1/beta_tuning.csv`, `variant1b/graph.csv`, `variant1b/selection.json`, `variant2_graph*/bootstrap_test.csv` |
| Table 8 (true history) | `variant2_graph_true/test_results.csv`, `variant2_graph_true/bootstrap_true_vs_predicted.csv` |
| Figure 2 (DER by corpus) | `scores.json` of the selected systems and `variant2_graph/bootstrap_test.csv` |
| Figure 3 (latency) | `variant2_graph/bootstrap_test.csv`, `latency/bootstrap_test_l1.csv`, `latency/bootstrap_test_l0.5.csv` |
| Next-speaker average precision | `variant1/prior_check.csv` |

The folder `report/` does not exist until the two report scripts are run.
