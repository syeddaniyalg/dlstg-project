# Notebook

`variant1_design_with_diart.ipynb` implements and evaluates Variant 1, the turn-taking graph used as a next-speaker prior inside diart's matching cost. It uses the shared package for data access, evaluation and scoring, so its outputs follow the same protocol as every other system.

## Contents

1. **Activity tables.** For every training and development recording, the reference speaker activity is computed per 0.5 s step.
2. **Speaker graph.** At each step, five node features (speech share, log time since the speaker last spoke, last-step activity, turn share, inactivity flag) and three edge features (transition rate, overlap rate, log time since the last transition) are computed from the past only.
3. **Prior network.** Node and edge MLPs, additive edge-conditioned attention between speakers and a GRU per speaker slot predict which speakers are active at the next step. Three versions are trained for 10 epochs with binary cross-entropy: `full` (edge features), `uniform` (attention without edge features) and `none` (no messages). Each is scored as a next-speaker predictor with average precision.
4. **Integration into diart.** The clipped prior lowers diart's matching cost through its logit, `d(v,s) - beta * logit(p_s)`, while the new-speaker decision keeps using the voice distance alone. With `beta = 0` the system reproduces diart.
5. **Tuning and test.** `beta` is tuned on the development role over {0, 0.05, 0.1, 0.2, 0.3, 0.5}, and the selected setting is evaluated on the test role.

## Outputs

The notebook writes to `results/variant1/`: the trained priors (`prior_<version>.pt`), their training histories (`history_<version>.csv`), the predictor check (`prior_check.csv`), the tuning table (`beta_tuning.csv`) and the test results (`variant1_test_results.csv`), together with the evaluated outputs of each system. Intermediate activity tables and graph sequences are rebuilt when the notebook is run.
