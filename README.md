# Online Speaker Diarisation with a Dynamic Turn-Taking Graph

This project studies whether the structure of a conversation (who usually speaks after whom) can improve online speaker diarisation beyond voice similarity alone. Speakers are modelled as nodes of a graph whose turn-taking edges change during a meeting, and the system is compared with established online and offline baselines on four meeting and conversation corpora.

## Sections

- **Data**: the four datasets (AMI, ICSI, NOTSOFAR-1, VoxConverse), how they are downloaded and converted to one format, and the fixed train, dev and test splits. See [data/README.md](data/README.md).
- **Configuration**: the shared experiment settings (roles, front end, scoring) that every system uses, and the settings of each baseline. See [configs/README.md](configs/README.md).
- **Baseline evaluation**: the baseline systems, the evaluation protocol, and their results on the four test sets, with the steps to reproduce them. See [notebooks/README.md](notebooks/README.md).
