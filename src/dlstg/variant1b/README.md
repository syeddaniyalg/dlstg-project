# Variant 1B: History of Each Voice

Variant 1B changes how diart decides which known speaker each local voice is. Variant 1 added a turn-taking prior that was the same for every voice, so it could not change which voice was matched to which speaker. Variant 1B gives each pair of local voice and known speaker its own history score. It runs on the cached front end of stage 0 (see [../replay/README.md](../replay/README.md)).

Three earlier versions were run on dev. None of them measured the idea correctly, and their tables are kept in `results/variant1b/` for the record:

1. **First version** (`continuity_before_fix.csv`). In 5 of the 20 dev meetings, two real speakers were merged into one label for the whole meeting.
2. **Margin as a hard limit** (`continuity_oversplit.csv`). The margin restricted which speakers a voice could take at all, so meetings of 4 people were split into 15 to 20 speakers. Its lower DER was not a valid gain.
3. **Margin limiting the bonus** (`continuity_prefilter.csv`). The merges of version 1 remained.

The cause of the merges in all three versions was the same implementation error. Speakers above diart's threshold were removed **before** the joint matching, while diart matches first and rejects afterwards. A new person's voice that diart would reject, and so turn into a new speaker, was instead matched to an existing speaker. The merges appeared even with a history weight of $10^{-9}$, which showed that they did not come from the history at all.

The current version matches exactly as diart does (section 2). It was verified before any run: with a history weight of $10^{-9}$, it reproduces diart byte for byte on all 20 dev recordings, for both history terms. History systems of this version are named with the prefix `v1b3`. Its results are in sections 9 to 13: dev results (9), fair tuning of diart (10), test results (11), true against predicted history (12), and the overall conclusion (13).

## 1. Matching cost

For local voice $k$ and known speaker $i$:

$$\text{cost}_{ki} = d(e_k, c_i) - \beta_c \cdot \text{continuity}_{ki} - \beta_g \cdot \text{graph}_{ki}$$

| Term | Meaning |
|---|---|
| $d(e_k, c_i)$ | diart's cosine distance between the voice embedding and the speaker centroid |
| $\text{continuity}_{ki}$ | In the 4.5 s that the current buffer shares with the previous one, the average activity of speaker $i$ as already decided, weighted by the activity of voice $k$. It is high when voice $k$ was speaker $i$ a moment ago. A voice with less than one frame of activity in the shared part gets no continuity score. |
| $\text{graph}_{ki}$ | The activity of voice $k$ in the newest 0.5 s, times the probability $p_i$ that speaker $i$ speaks now, given by the turn-taking model of variant 1 from the system's own past decisions |

Both history terms are bonuses in $[0, 1]$. They can only pull a voice toward a speaker, never push it away, so a speaker who has been silent for a long time is not penalized.

## 2. Rules that keep the voice in charge

- **diart's matching, with one change.** Every step of diart's online clustering is kept: the joint (Hungarian) matching, the rejection of matches whose voice distance is at or above $\delta_{new}$, the creation of new speakers from rejected voices, and the fallback of short voices to the closest free speaker. The only change is the cost used by the joint matching, which is the voice distance minus the history bonus.
- **History only at near-ties below the threshold.** The bonus is applied only to speakers whose voice distance is below $\delta_{new}$ and at most a margin $m$ above the voice's distance to its closest known speaker. A history-chosen speaker is therefore never rejected by the threshold, so the history cannot create a false new speaker, which was the flaw of variant 1.
- **Centroids learn from the voice alone.** A speaker's centroid is updated only when diart's voice-only matching gives the same pair as the final decision. The history may decide the output label, but it cannot move a centroid.
- **diart at zero weight.** With $\beta_c = \beta_g = 0$, diart's own code runs unchanged, and with a tiny weight the history code gives the same output as diart. Both are checked automatically (section 6).

## 3. Oracle assignment

A diagnostic, not a system. Each local voice is given the reference speaker it overlaps most in its chunk, with one voice per speaker. A voice that overlaps no reference speech is left unassigned. The result shows how much error any better matching could remove with diart's front end.

## 3b. True history against predicted history

A diagnostic, not a system. Both history terms normally use the system's own past decisions, which contain errors. The diagnostic gives the same terms the true history from the reference annotation instead, with all other settings unchanged:

- **True continuity.** In the 4.5 s shared with the previous step, the activity of each known speaker is taken from the reference instead of from the system's decisions.
- **True graph prior.** The turn-taking model is fed with who really spoke in each newest 0.5 s, instead of who the system said was speaking.

The reference names its speakers, while the system numbers them. A causal mapping links each system speaker to the reference person with whom its decided speech has overlapped most so far, one person per speaker, and the true history is translated through it. Errors of the mapping itself, for example two people merged into one system speaker, are kept: the diagnostic tests whether correct history content helps, not whether the system can become the oracle.

To give the history its full chance, the bonus may act on every speaker below $\delta_{new}$ (a margin of 2.0, the largest cosine distance), at diart's default and at the tuned threshold. If true history does not help either, the limit lies in the idea; if it helps only with true history, accumulated errors are the problem.

## 3c. Error types and the oracle new speaker

Two diagnostics show which kind of decision causes the remaining confusion. They prepare the design of variant 2.

**Error types.** Every unit of confusion is a pair of a reference person and a system label, as found by pyannote's own matching after its optimal mapping between people and labels. Each pair is classified:

| Type | Rule | Meaning |
|---|---|---|
| Merge | the person has no label of their own in the mapping | the person was absorbed into another person's label |
| Split | the person has a label, but the speech went to a label that belongs to nobody | the person's speech went to an extra label |
| Swap | the person has a label, but the speech went to another person's label | both exist, but this speech went to the wrong one |

The three types add up exactly to pyannote's confusion. The tables also report the number of people without a label of their own (missing people) and the number of labels that belong to nobody (extra labels).

**Oracle new speaker.** diart's clustering, in which only one decision is taken from the reference: whether a voice belongs to a person who does not yet have a speaker. Such a voice becomes a new speaker (if it is long enough, as in diart); a voice of a person who already has a speaker is never turned into a new one. Which existing speaker a voice is matched to remains diart's own decision from the voice. A person counts as having a speaker once the running mapping links them to one, or once the oracle has introduced them. Voices without any reference speech are left to diart's rule, and the threshold $\delta_{new}$ only affects these voices. The difference between this system and diart shows how much error a perfect new-speaker decision could remove.

## 3d. Cleaner predicted history

Section 12 shows that the history terms fail mainly because the system's own errors enter its history. Two ways of building the continuity term make the predicted history less sensitive to single errors, without any learning:

| Memory | Known activity in the shared 4.5 s |
|---|---|
| `previous` | The decision of the previous chunk only (the version used in all other sections) |
| `consensus` | The average of the decisions of the up to 9 earlier chunks that cover each frame. A single wrong decision counts for one vote instead of all of them, and frames on which the chunks disagree give a weaker history. |
| `weighted` | As `consensus`, but each chunk's decision for a speaker is multiplied by its confidence: the margin between the voice's distance to the next-closest speaker and to the chosen one, divided by 0.1 and limited to the range 0 to 1. A new speaker has confidence 1. |

The scale of 0.1 (`CONFIDENCE_SCALE` in `systems.py`) was fixed in advance and is not tuned. The comparison table reports, for each setting, the share of the gap between previous and true history that a memory closes: 100 means as good as true history, a value above 100 means better than true history, and a missing value means that true history was not better than previous history in that setting. Systems with these memories are named with the suffix `_consensus` or `_weighted`.

Before the stage was run, the memories were checked on five dev meetings at the tuned threshold, with the system's decisions left unchanged. Weighting hardly changes which speaker the history points to (80.9% correct for `previous`, 81.7% for `consensus`, 81.1% for `weighted`), but it makes the history weaker when it is wrong: its mean strength is 0.859 when it points to the right speaker and 0.636 when it points to a wrong one, against 0.931 and 0.855 for `previous`. The confidence itself is informative: decisions with confidence below 0.25 were correct in 20.3% of cases, decisions above 0.75 in 86.1%.

## 4. Modules

| Module | Content |
|---|---|
| `history.py` | The continuity score, the activity in the newest 0.5 s, and the tracker that feeds the turn-taking model with past decisions |
| `clustering.py` | `HistoryClustering`, diart's online clustering with the cost and rules above |
| `oracle.py` | Reference activity and `OracleClustering` |
| `true_history.py` | The causal mapping from system speakers to reference people, and `TrueHistoryClustering`, which feeds both history terms with the true history |
| `oracle_new.py` | `OracleNewClustering`, diart's clustering with the new-speaker decision taken from the reference |
| `systems.py` | Replay systems and their names, for example `v1b3_c0.2_t0.1` or `v1b3_c0.2_t0.1_full_g0.1`, where `c` is the continuity weight, `t` the near-tie margin and `g` the graph weight. A suffix `_d0.95` marks a system run with diart's new-speaker threshold $\delta_{new}$ set to 0.95. `v1b_c0.0` is diart. Folders of the earlier versions have other names (`v1b_c0.05`, `v1b_c0.05_m0.05`, `v1b_c0.05_t0.05`) and are never reused. |
| `tuning.py` | Runs several systems in parallel processes and pools their scores over datasets |
| `workflow.py` | The six stages, their checks and the selection of weights |

The paired bootstrap is in `src/dlstg/evaluation/bootstrap.py`, and the classification of confusion into error types in `src/dlstg/evaluation/error_types.py`, because neither is specific to this variant.

The turn-taking model and its graph features were moved without change from the variant 1 notebook to `src/dlstg/turntaking/`. The trained checkpoints of variant 1 are reused, not retrained.

## 5. Stages

| Stage | Role | Systems | Selection |
|---|---|---|---|
| `oracle` | dev | Oracle assignment, compared with replayed diart | none |
| `continuity` | dev | Every $\beta_c$ in `continuity_grid` with every $m$ in `margin_grid`, $\beta_g = 0$, plus diart | The pair $(\beta_c, m)$ with the lowest pooled DER. If diart is best, $\beta_c = 0$ and $m$ is taken from the best history system, for use by the graph stage. |
| `graph` | dev | Selected $\beta_c$ and $m$, $\beta_g$ in `graph_grid`, for the `none` and `full` models | $\beta_g$ for each model with the lowest pooled DER, where 0 switches the graph off |
| `fairness` | dev | diart with every $\delta_{new}$ in `delta_grid`, then the continuity grid again at the best $\delta_{new}$ | The $\delta_{new}$ with the lowest pooled DER for diart (ties go to the value closest to the default), then $(\beta_c, m)$ at that threshold with the same rule and guard as the `continuity` stage |
| `test` | test | The selected systems at diart's default threshold, and diart and variant 1B at the tuned threshold | none |
| `bootstrap` | test or dev | Paired comparisons: each selected variant 1B system against diart, tuned diart against diart, and tuned variant 1B against tuned diart | none |
| `memory` | dev | The four true-history settings of section 3b with `consensus` and `weighted` memory, next to `previous` and true history; and the continuity grid at the tuned threshold for each new memory | none (diagnostic); the best eligible system of each memory is compared with tuned diart by a paired bootstrap |
| `errors` | dev | Error types of diart, 1B, tuned diart, tuned 1B and oracle assignment, and the oracle new speaker at both thresholds | none (diagnostic) |
| `truehistory` | dev | At diart's default and at the tuned threshold: continuity alone ($\beta_c$ in 0.1, 0.4) and the `full` graph alone ($\beta_g$ in 0.1, 0.4), each with predicted and with true history, plus diart | none (diagnostic) |

The grids and checkpoint paths are in `configs/variant1b.yaml`. DER is pooled over the AMI and ICSI dev recordings, as in variant 1. The selected weights are stored in `results/variant1b/selection.json`.

**Speaker-count guard.** A system can only be selected if its mean speaker-count error is at most `max_extra_speaker_error` (0.5) above diart's on dev, at the same threshold $\delta_{new}$. DER alone can be lowered by splitting a meeting into many speakers, because diart often merges speakers in these meetings; the guard prevents such a system from being chosen. Each table marks the systems that pass in the column `eligible`.

**Fairness of the comparison.** diart's thresholds come from its authors' tuning on their own AMI setup and were never tuned on this project's dev role. The `fairness` stage tunes diart's new-speaker threshold $\delta_{new}$ on dev, and then tunes variant 1B again at that threshold, so that a tuned variant 1B is compared with an equally tuned diart. Only $\delta_{new}$ is tuned: it is the threshold that decides when a voice is a new speaker, which is where diart's confusion comes from. The other two thresholds also act on speech activity and are left at diart's values for both systems. The graph term is not tuned again, because it added nothing at the default threshold.

**Paired bootstrap.** The `bootstrap` stage gives a 95% confidence interval for the difference in DER and in confusion between two systems. Recordings are resampled with replacement, 10,000 times, and both systems are scored on the same resampled recordings, so the interval reflects how much the difference depends on which recordings happen to be in the test set. For all datasets together, recordings are resampled within each dataset, so that every dataset keeps its size. The seed is the project's seed, 42.

The interval is reliable only with enough recordings. In a simulation with a known true difference, the 95% interval contained it in 95.5% of the trials with 129 recordings, but in 92.5% with 30 recordings and 90.7% with 16. The intervals for NOTSOFAR-1 (129 recordings), VoxConverse (232) and all datasets together are therefore reliable; those for AMI (16) are too narrow, and those for ICSI (3) carry almost no information. Such rows are marked in the column `few_files`.

## 6. Checks before any result is used

| Check | Where |
|---|---|
| The ported graph features equal the stored ones, and the checkpoints reproduce the recorded average precision of variant 1 | `scripts/check_prior.py` |
| The replay reproduces diart on the role being used | `scripts/check_replay.py`, required by the `oracle` and `test` stages |
| $\beta_c = 0$ gives exactly diart's output | `continuity` stage |
| A continuity weight of $10^{-9}$ gives exactly diart's output, so the history code itself changes nothing | `continuity` stage |
| A graph weight of $10^{-9}$, for each model, gives exactly the output of the selected continuity system | `graph` stage |
| diart with $\delta_{new}$ set explicitly to its default value gives exactly diart's output | `fairness` stage |
| A continuity weight of $10^{-9}$ at the tuned $\delta_{new}$ gives exactly the output of diart at that threshold | `fairness` stage |
| With a weight of $10^{-9}$, true continuity and the true graph prior give exactly diart's output at the same threshold | `truehistory` stage |
| The error types add up to pyannote's confusion (column `unexplained_rate` must be 0) | `errors` stage |
| With a continuity weight of $10^{-9}$, both new memories give exactly diart's output at both thresholds | `memory` stage |
| The test front end is cached for every test dataset | `test` stage |
| The continuity, graph and fairness selections exist and belong to the current version | `test` and `bootstrap` stages |
| Both systems of a comparison have a complete output for every recording | `bootstrap` stage |
| Every recording has a complete output before scoring | shared runner |

## 7. Use

```
python scripts/check_prior.py
python scripts/run_variant1b.py oracle
python scripts/run_variant1b.py continuity --workers 3
python scripts/run_variant1b.py graph --workers 3
python scripts/run_variant1b.py fairness --workers 3
python scripts/cache_frontend.py --role test --workers 1
python scripts/check_replay.py --role test --reference results/baselines/diart
python scripts/run_variant1b.py test --workers 3
python scripts/run_variant1b.py bootstrap --role test
python scripts/run_variant1b.py bootstrap --role dev
python scripts/run_variant1b.py truehistory --workers 3
python scripts/run_variant1b.py errors --workers 3
python scripts/run_variant1b.py memory --workers 3
```

On the development laptop, one replay process peaks at about 0.84 GB of RAM, almost all of it for loading the libraries, and the process that starts the workers needs about 0.7 GB more. Three workers gave the highest throughput; four were slower in total. `--workers 3` therefore needs about 4 GB of free RAM.

`--limit N` runs a dev stage on the first N recordings per dataset as a quick trial, and selects nothing. Outputs of a system are reused when they exist. After any further change to `clustering.py` or `history.py`, the prefix `HISTORY_PREFIX` in `systems.py` must be changed, so that no earlier output is reused.

## 8. Outputs

```
results/variant1b/
  <system>/<role>/<dataset>/   rttm, timings, scores and fingerprint, as for the baselines
  oracle_dev.csv               oracle against replayed diart
  continuity.csv               dev results of the continuity grid
  continuity_before_fix.csv    dev results of the first version, kept for the record
  continuity_oversplit.csv     dev results of the version with the margin as a hard limit, kept for the record
  continuity_prefilter.csv     dev results of the version that removed speakers before matching, kept for the record
  graph.csv                    dev results of the graph grid
  selection.json               selected weights at diart's default threshold
  fairness_delta.csv           dev results of diart for each threshold
  fairness_continuity.csv      dev results of the continuity grid at the tuned threshold
  selection_fair.json          tuned threshold and the weights selected at it
  test_results.csv             test results of the selected systems, tuned diart and the diart baseline
  bootstrap_<role>.csv         differences with 95% confidence intervals for each comparison and dataset
  true_history.csv             dev results with predicted and with true history
  true_history_bootstrap.csv   true against predicted history, and true history against diart, with 95% intervals
  error_types_dev.csv          merge, split and swap shares of confusion for each system, and the oracle new speaker
  memory_comparison.csv        DER with previous, consensus, weighted and true history, and the share of the gap closed
  memory_grid.csv              continuity grid at the tuned threshold for each new memory
  memory_bootstrap.csv         best system of each new memory against tuned diart, with 95% intervals
```

## 9. Results on the dev role

The stages were run on 10 December 2026 with the current version. All numbers are pooled over the 20 dev recordings (AMI 18, ICSI 2), with the protocol of the baselines. Every built-in check passed: diart at zero weight, both tiny-weight checks, and the speaker-count guard.

### 9.1 Oracle assignment

| System | DER | False alarm | Missed | Confusion | Overlap DER | Speaker-count error |
|---|---|---|---|---|---|---|
| diart | 35.25 | 7.00 | 9.07 | 19.17 | 44.11 | 0.75 |
| Oracle assignment | 17.04 | 6.73 | 8.48 | 1.82 | 30.06 | 0.00 |

With diart's front end unchanged, a perfect matching step would cut confusion from 19.2% to 1.8% and DER by about half. Almost all of diart's error is therefore in deciding who each voice is, which is the step that variant 1B changes.

### 9.2 Continuity stage

The best four of the twelve history systems, and diart:

| System | $\beta_c$ | $m$ | DER | Confusion | Overlap DER | Speaker-count error |
|---|---|---|---|---|---|---|
| **v1b3_c0.2_t0.05 (selected)** | 0.2 | 0.05 | **34.62** | **18.65** | 43.96 | 0.75 |
| v1b3_c0.2_t0.1 | 0.2 | 0.1 | 34.71 | 18.80 | 43.04 | 0.70 |
| v1b3_c0.05_t0.1 | 0.05 | 0.1 | 34.80 | 18.83 | 43.73 | 0.75 |
| v1b3_c0.4_t0.05 | 0.4 | 0.05 | 34.82 | 18.83 | 44.04 | 0.80 |
| diart | 0 | | 35.25 | 19.17 | 44.11 | 0.75 |

- Eight of the twelve history systems are better than diart, including all four with $m = 0.05$. The worst are large margins combined with large weights (up to 37.01 DER).
- The selected system lowers DER by 0.63 and confusion by 0.53 points. False alarm, missed speech and the speaker count are almost unchanged, so the gain comes from the identity decisions.
- By dataset: AMI 31.89 to 31.14, ICSI 49.29 to 49.20.
- By meeting (confusion): 5 meetings improve by more than 0.5 points, 11 change by at most 0.5, and 4 become worse by 0.6 to 0.7. One meeting, IS1008c, improves from 19.0 to 8.5 and accounts for a large part of the gain. No meeting shows a merge of two speakers.

### 9.3 Graph stage

The turn-taking term was added on top of the selected continuity system.

| System | DER | Confusion |
|---|---|---|
| **Continuity only (selected)** | **34.62** | **18.65** |
| + `none` prior, $\beta_g = 0.05$ | 34.69 | 18.70 |
| + `full` graph, $\beta_g = 0.2$ | 34.90 | 18.93 |
| + `none` prior, $\beta_g = 0.2$ | 35.00 | 18.98 |
| + `full` graph, $\beta_g = 0.05$ | 35.21 | 19.18 |
| + `full` graph, $\beta_g = 0.1$ | 35.34 | 19.35 |
| + `none` prior, $\beta_g = 0.1$ | 35.40 | 19.40 |

- No graph setting improves on continuity alone, so $\beta_g = 0$ was selected for both models.
- The graph term changes decisions, but not in one direction: it helps in IB4010, IB4004 and ES2011d, and hurts in IS1008c (8.5 to 19.4), IB4002, TS3004a, ES2011c and ES2011a. The DER does not change steadily with $\beta_g$.
- The model with turn-taking edges (`full`) is not better than the model without them (`none`).

### 9.4 Interpretation

1. **The history of each voice helps a little.** Remembering which speaker a voice was in the shared 4.5 s lowers DER by about 0.6 points on dev, without merging or splitting speakers.
2. **The turn-taking graph adds nothing on top of it.** Both terms mainly say that the person who was speaking is still speaking. Continuity says this for each voice from direct evidence, so the prior adds little new information. The edges of the graph add no information over each speaker's own history, as already seen in the prediction quality of variant 1.
3. **Most of diart's error is untouched.** Confusion stays near 18.6%, against 1.8% for the oracle. A large part of the remaining error comes from merged speakers: diart often finds 3 of 4 people, and 2 of 4 in ES2011b. This is an error in deciding when a voice is a new speaker, which neither history term addresses.

### 9.5 Limitations

- The gain is small (about 2% relative) and is measured on 20 meetings, one of which contributes much of it. Its 95% confidence interval on dev is −1.62 to +0.05 DER points, so it is not significant.
- $\beta_c$ and $m$ were selected on the same dev recordings, so the dev result is optimistic. The test results in section 11 give the unbiased comparison.
- diart's thresholds were not tuned on the dev role in this section. Section 10 tunes the new-speaker threshold for both systems.

## 10. Fair tuning of diart on the dev role

The `fairness` stage was run on 10 December 2026. diart's new-speaker threshold $\delta_{new}$ was varied on the same 20 dev recordings, with every other setting unchanged.

| $\delta_{new}$ | DER | False alarm | Missed | Confusion | Speaker-count error |
|---|---|---|---|---|---|
| 0.8 | 33.79 | 6.06 | 11.63 | 16.10 | 12.50 |
| 0.85 | 31.03 | 6.09 | 11.52 | 13.42 | 12.65 |
| 0.9 | 31.43 | 6.12 | 11.17 | 14.14 | 8.50 |
| 0.925 | 28.82 | 6.23 | 10.81 | 11.78 | 6.30 |
| 0.95 | 27.26 | 6.35 | 10.62 | 10.28 | 4.30 |
| **0.975 (selected)** | **26.73** | 6.44 | 10.19 | **10.09** | 2.40 |
| 1.0 | 27.56 | 6.63 | 9.79 | 11.14 | 1.45 |
| 1.025 | 29.20 | 6.79 | 9.51 | 12.90 | 0.70 |
| 1.057 (diart's default) | 35.25 | 7.00 | 9.07 | 19.17 | 0.75 |
| 1.1 | 38.70 | 7.11 | 8.90 | 22.69 | 1.15 |
| 1.2 | 39.15 | 7.16 | 8.82 | 23.17 | 1.30 |

- diart's default threshold is set too high for this data: diart merges people who should be separate speakers. Lowering it to 0.975 lowers dev DER from 35.25 to 26.73 and confusion from 19.17 to 10.09.
- Lower thresholds split meetings into too many speakers: the speaker-count error rises sharply below 0.975, from 2.40 to 12.50 at 0.8.
- Variant 1B was tuned again at 0.975. Only one of its twelve history systems is better than tuned diart: $\beta_c = 0.05$, $m = 0.05$ reaches 26.49 against 26.73.

## 11. Results on the test role

The test stage was run on 10 December 2026 on all four test sets (380 recordings, 69 hours). The replay check reproduced the diart baseline exactly on every test set first. All systems share the same settings fingerprint and the same split.

| System | Settings | Role |
|---|---|---|
| diart | default thresholds | baseline |
| 1B | $\beta_c = 0.2$, $m = 0.05$, default threshold | selected in section 9 |
| tuned diart | $\delta_{new} = 0.975$ | selected in section 10 |
| tuned 1B | $\beta_c = 0.05$, $m = 0.05$, $\delta_{new} = 0.975$ | selected in section 10 |

### 11.1 DER and its components

DER / confusion / false alarm / missed speech, in percent.

| Dataset (files) | diart | 1B | tuned diart | tuned 1B |
|---|---|---|---|---|
| AMI (16) | 31.53 / 16.51 / 3.66 / 11.36 | 32.21 / 17.31 / 3.71 / 11.19 | 29.74 / 13.72 / 3.31 / 12.70 | 29.75 / 14.08 / 3.38 / 12.29 |
| ICSI (3) | 47.20 / 19.31 / 9.60 / 18.30 | 47.25 / 19.39 / 9.72 / 18.14 | 45.36 / 17.12 / 9.39 / 18.86 | 39.27 / 11.34 / 9.57 / 18.37 |
| NOTSOFAR-1 (129) | 49.96 / 24.10 / 2.77 / 23.09 | 50.36 / 24.60 / 2.81 / 22.96 | 43.87 / 16.72 / 2.25 / 24.90 | 44.01 / 17.19 / 2.31 / 24.50 |
| VoxConverse (232) | 30.09 / 22.42 / 3.79 / 3.88 | 30.38 / 22.75 / 3.84 / 3.79 | 25.08 / 17.34 / 3.64 / 4.09 | 25.08 / 17.39 / 3.71 / 3.98 |
| All (380) | 35.93 | 36.29 | 31.18 | 30.96 |

### 11.2 Paired bootstrap

Difference in DER (candidate minus reference) with its 95% confidence interval. A negative value means that the candidate is better. Rows with fewer than 30 recordings give intervals that are too narrow (section 5).

| Comparison | AMI | ICSI | NOTSOFAR-1 | VoxConverse | All |
|---|---|---|---|---|---|
| 1B vs diart | +0.68 [−0.92, +2.87] | +0.04 [−0.32, +0.22] | +0.40 [−0.09, +0.89] | +0.30 [−0.54, +1.12] | +0.36 [−0.21, +0.92] |
| tuned diart vs diart | −1.80 [−5.53, +1.95] | −1.84 [−16.13, +10.30] | **−6.10 [−7.64, −4.61]** | **−5.01 [−6.53, −3.56]** | **−4.75 [−5.95, −3.60]** |
| tuned 1B vs tuned diart | +0.01 [−1.61, +1.51] | −6.09 [−9.45, +1.64] | +0.14 [−0.38, +0.67] | +0.00 [−0.83, +0.77] | −0.22 [−0.82, +0.35] |

- **Variant 1B does not improve on diart on the test sets.** At the default threshold, it is slightly worse on all four sets, and the difference is not significant (+0.36 overall). The small gain on dev did not transfer. On NOTSOFAR-1, its confusion is slightly but significantly higher (+0.50, interval +0.03 to +0.98).
- **Tuning diart's threshold gives a large and significant gain** of 4.75 DER points overall, mainly in confusion (5.25 points). The gain transfers to the two datasets that were never used for tuning: 6.10 points on NOTSOFAR-1 and 5.01 on VoxConverse.
- **At the tuned threshold, variant 1B and diart are equal** (−0.22 overall, not significant). The large difference on ICSI comes from 3 recordings, and its interval includes zero.

## 12. True history against predicted history

The `truehistory` stage was run on 10 December 2026 on the dev role. Each setting was run once with the history predicted by the system and once with the true history (section 3b). Margin 2.0 throughout, `full` graph model.

### 12.1 Results

DER, with confusion in brackets.

| Setting | Default threshold, predicted | Default threshold, true | Tuned threshold, predicted | Tuned threshold, true |
|---|---|---|---|---|
| diart | 35.25 (19.17) | | 26.73 (10.09) | |
| Continuity, $\beta_c = 0.1$ | 36.73 (20.85) | 32.05 (16.09) | 27.20 (10.98) | 24.52 (8.21) |
| Continuity, $\beta_c = 0.4$ | 39.03 (23.40) | 31.61 (15.86) | 31.90 (16.03) | **21.05 (5.19)** |
| Graph prior, $\beta_g = 0.1$ | 34.74 (18.69) | 33.17 (17.11) | 26.16 (9.63) | 24.46 (7.85) |
| Graph prior, $\beta_g = 0.4$ | 35.52 (19.44) | 33.20 (16.97) | 27.57 (11.14) | 24.62 (7.73) |

The speaker-count error stays between 0.55 and 0.80 at the default threshold and between 1.95 and 2.55 at the tuned threshold, so the differences do not come from splitting or merging speakers.

### 12.2 Paired bootstrap, all dev recordings

| Setting | True vs predicted history | True history vs diart |
|---|---|---|
| Continuity 0.1, default threshold | −4.68 [−7.93, −1.83] | −3.20 [−5.56, −1.48] |
| Continuity 0.4, default threshold | −7.41 [−10.58, −4.29] | −3.64 [−6.20, −1.41] |
| Graph 0.1, default threshold | −1.57 [−3.89, −0.04] | −2.08 [−4.30, −0.65] |
| Graph 0.4, default threshold | −2.32 [−4.07, −0.92] | −2.05 [−3.39, −0.84] |
| Continuity 0.1, tuned threshold | −2.68 [−4.17, −0.99] | −2.20 [−3.60, −0.47] |
| Continuity 0.4, tuned threshold | −10.86 [−13.07, −8.74] | −5.68 [−7.79, −3.60] |
| Graph 0.1, tuned threshold | −1.71 [−2.70, −0.70] | −2.27 [−3.43, −1.19] |
| Graph 0.4, tuned threshold | −2.95 [−5.22, −0.91] | −2.10 [−4.07, −0.14] |

- **True history is significantly better than predicted history, and than diart, in all eight settings.** On AMI alone, true history is significantly better than predicted history in all eight settings and better than diart in six of them; ICSI has only 2 recordings.
- **The graph prior also helps when its history is true**, by about 2 DER points against diart at both thresholds.
- **A stronger weight helps with true history but hurts with predicted history.** At the tuned threshold, continuity with $\beta_c = 0.4$ gives 21.05 with true history and 31.90 with predicted history.

### 12.3 Interpretation

Following the logic of the diagnostic, the history terms are not the problem: with correct history, both the continuity of each voice and the turn-taking graph reduce speaker confusion clearly. They fail with predicted history because the system's own wrong decisions enter the history and are then reinforced, and the more the system trusts its history, the stronger this effect becomes. The limiting factor is therefore the accumulation of errors, not the idea.

This is a dev diagnostic on 20 recordings. The true history is an upper bound that a real system cannot have, and the mapping from system speakers to reference people keeps the system's own merge errors.

## 13. Conclusion

1. The prior of variant 1 increased speaker confusion for three reasons that were identified and fixed: it was the same for every voice, it caused false new speakers, and it penalized speakers who had been silent for a long time. After the fixes, the history terms no longer harm diart.
2. On the test sets, variant 1B with predicted history does not improve on diart, either at diart's default threshold or at a tuned threshold.
3. diart's default new-speaker threshold is poorly suited to this data. Tuning it on dev lowers test DER by 4.75 points, and the gain transfers to datasets that were not used for tuning.
4. With true history, both the continuity of each voice and the turn-taking graph lower DER significantly on dev. The ideas carry useful information; what prevents a gain is the accumulation of the system's own errors in its history.
5. A next model should therefore use the conversation history in a way that is robust to its own mistakes, for example by learning when to trust the history, or by being trained on its own noisy decisions. This is the motivation for variant 2.
