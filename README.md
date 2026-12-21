# Online Speaker Diarization with a Dynamic Turn-Taking Graph Neural Network

This repository contains the code, configuration, data splits and results of the study reported in *Online Speaker Diarization with a Dynamic Turn Taking Graph Neural Network* (Fatima Khalid and Daniyal Hussain Shah). The study asks whether an explicit graph over the speakers of a conversation, with turn-taking edges that evolve during the meeting, improves the speaker-assignment step of an online diarization system.

## Sections

- **Data.** The four corpora (AMI, ICSI, NOTSOFAR-1 and VoxConverse), how they are obtained and converted to a common RTTM and UEM format, and the fixed train, development and test splits. See [data/README.md](data/README.md).
- **Configuration.** The shared experimental settings (roles, front end, scoring) and the settings of each baseline and variant. See [configs/README.md](configs/README.md).
- **Source code.** The `dlstg` package: data preparation, baselines, evaluation, the front-end cache, the turn-taking graph and the three variants. See [src/dlstg/README.md](src/dlstg/README.md).
- **Reproduction.** The command-line scripts and the order in which they reproduce every result of the report. See [scripts/README.md](scripts/README.md).
- **Notebook.** The notebook that trains and evaluates Variant 1. See [notebooks/README.md](notebooks/README.md).
- **Results.** The stored outputs, trained checkpoints and summary tables, with the table or figure of the report that each one supports. See [results/README.md](results/README.md).
- **Live demo.** A local web page that runs the main system on live microphone audio and draws the speakers on a growing timeline, with a speaker graph. See [demo/README.md](demo/README.md).
- **References and licences.** The publications cited and the licences of the data, models and software used. See [references/README.md](references/README.md).
