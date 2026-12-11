# Online Speaker Diarisation with a Dynamic Turn-Taking Graph

This project studies whether the structure of a conversation (who usually speaks after whom) can improve online speaker diarisation beyond voice similarity alone. Speakers are modelled as nodes of a graph whose turn-taking edges change during a meeting, and the system is compared with established online and offline baselines on four meeting and conversation corpora.

## Sections

- **Data**: the four datasets (AMI, ICSI, NOTSOFAR-1, VoxConverse), how they are downloaded and converted to one format, and the fixed train, dev and test splits. See [data/README.md](data/README.md).
- **Configuration**: the shared experiment settings (roles, front end, scoring) that every system uses, and the settings of each baseline. See [configs/README.md](configs/README.md).
- **Baseline evaluation and variant 1**: the baseline systems, the evaluation protocol, their results on the four test sets, and the notebook that trains and evaluates variant 1 of our model under the same protocol. See [notebooks/README.md](notebooks/README.md).
- **Front-end cache and replay**: stage 0 of variant 1B. diart's neural front end is computed once per recording, and only the speaker-matching step is repeated, with checks that prevent partial outputs from being saved or scored. See [src/dlstg/replay/README.md](src/dlstg/replay/README.md).
- **Variant 1B**: each pair of local voice and known speaker gets its own history score, from the decisions of the last 4.5 s and from the turn-taking model of variant 1, with the voice kept in charge of new speakers. Includes the oracle diagnostic, fair tuning of diart, the test results with bootstrap intervals, and a true-history diagnostic. With predicted history the variant does not beat diart on the test sets, tuning diart's threshold lowers test DER by 4.75 points, and with true history both history terms help significantly. See [src/dlstg/variant1b/README.md](src/dlstg/variant1b/README.md).
- **Variant 2**: a small learned model decides for each voice which known speaker it is or that it is new, using voice distance, history and confidence, and is trained on its own decisions over several rounds (DAgger). On the test sets it lowers DER by 3.74 points against tuned diart (significant), with no gain on NOTSOFAR-1. See [src/dlstg/variant2/README.md](src/dlstg/variant2/README.md).
