# References and Licences

This page lists the publications on which the study relies and the licences of the data, pretrained models and software it uses. Bibliographic details were checked against Crossref or the publisher's page. Licences were checked against the official distribution pages; each user is responsible for accepting the terms of every resource before use.

## Publications

### Systems compared in the report

1. J. M. Coria, H. Bredin, S. Ghannay and S. Rosset. Overlap-aware low-latency online speaker diarization based on end-to-end local segmentation. *IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)*, 2021, pp. 1139 to 1146. doi:10.1109/ASRU51503.2021.9688044.
2. H. Bredin. pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, and recipe. *Proc. Interspeech*, 2023, pp. 1983 to 1987. doi:10.21437/Interspeech.2023-105.
3. A. Plaquet and H. Bredin. Powerset multi-class cross entropy loss for neural speaker diarization. *Proc. Interspeech*, 2023, pp. 3222 to 3226. doi:10.21437/Interspeech.2023-205.
4. W. Xia, H. Lu, Q. Wang, A. Tripathi, Y. Huang, I. Lopez Moreno and H. Sak. Turn-to-Diarize: online speaker diarization constrained by transformer transducer speaker turn detection. *Proc. IEEE ICASSP*, 2022, pp. 8077 to 8081. doi:10.1109/ICASSP43922.2022.9746531.
5. D. Liang and X. Li. LS-EEND: long-form streaming end-to-end neural diarization with online attractor extraction. *IEEE Transactions on Audio, Speech and Language Processing*, vol. 33, 2025, pp. 3568 to 3581. doi:10.1109/TASLPRO.2025.3597446.

### Front end, evaluation and methods

6. H. Bredin and A. Laurent. End-to-end speaker segmentation for overlap-aware resegmentation. *Proc. Interspeech*, 2021, pp. 3111 to 3115. doi:10.21437/Interspeech.2021-560.
7. H. Bredin. pyannote.metrics: a toolkit for reproducible evaluation, diagnostic, and error analysis of speaker diarization systems. *Proc. Interspeech*, 2017, pp. 3587 to 3591. doi:10.21437/Interspeech.2017-411.
8. S. Ross, G. J. Gordon and J. A. Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning (DAgger). *Proc. AISTATS*, PMLR vol. 15, 2011, pp. 627 to 635.
9. H. W. Kuhn. The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, vol. 2, 1955, pp. 83 to 97. doi:10.1002/nav.3800020109.

### Corpora

10. J. Carletta et al. The AMI meeting corpus: a pre-announcement. *Machine Learning for Multimodal Interaction (MLMI 2005)*, LNCS, 2006, pp. 28 to 39. doi:10.1007/11677482_3.
11. A. Janin et al. The ICSI meeting corpus. *Proc. IEEE ICASSP*, 2003, pp. I-364 to I-367. doi:10.1109/ICASSP.2003.1198793.
12. A. Vinnikov et al. NOTSOFAR-1 challenge: new datasets, baseline, and tasks for distant meeting transcription. *Proc. Interspeech*, 2024, pp. 5003 to 5007. doi:10.21437/Interspeech.2024-1788.
13. J. S. Chung, J. Huh, A. Nagrani, T. Afouras and A. Zisserman. Spot the conversation: speaker diarisation in the wild. *Proc. Interspeech*, 2020, pp. 299 to 303. doi:10.21437/Interspeech.2020-2337.

## Licences

### Data

| Resource | Licence | Source |
|---|---|---|
| AMI meeting corpus (signals and transcription) | CC BY 4.0 | https://groups.inf.ed.ac.uk/ami/download |
| BUT AMI diarization setup (split lists and references) | Apache-2.0 | https://github.com/BUTSpeechFIT/AMI-diarization-setup |
| ICSI meeting corpus and annotations | CC BY 4.0 | https://groups.inf.ed.ac.uk/ami/icsi/license.shtml |
| NOTSOFAR-1 data | CC BY 4.0 | https://github.com/microsoft/NOTSOFAR1-Challenge |
| VoxConverse | CC BY 4.0 (copyright of the original videos remains with their owners) | https://github.com/joonson/voxconverse |

### Pretrained models

| Model | Licence | Access |
|---|---|---|
| `pyannote/segmentation`, `pyannote/embedding` (diart front end) | MIT | gated on Hugging Face |
| `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0` | MIT | gated on Hugging Face |
| `pyannote/wespeaker-voxceleb-resnet34-LM` | CC BY 4.0 | Hugging Face |
| LS-EEND AMI checkpoint and code (`Audio-WestlakeU/FS-EEND`) | no licence stated by the authors | https://github.com/Audio-WestlakeU/FS-EEND |

### Software

| Package | Licence |
|---|---|
| diart | MIT |
| pyannote.audio | MIT |
| spectralcluster | Apache-2.0 |
