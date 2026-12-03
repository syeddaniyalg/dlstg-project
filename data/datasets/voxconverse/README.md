# VoxConverse

VoxConverse contains English multi-speaker clips from YouTube, mostly political debates and news, with 1 to 21 speakers per recording. It is released under CC BY 4.0 for research.

## What is downloaded

| Item | Source | Local path |
|---|---|---|
| Dev and test audio | `voxconverse_dev_wav.zip` and `voxconverse_test_wav.zip` from the Oxford VGG website | `raw/voxconverse/audio/<split>/` |
| RTTM references, version 0.3 | `dev` and `test` folders of the `joonson/voxconverse` repository | `raw/voxconverse/annotations/` |

## Use

Testing only. These recordings are not meetings, so turn-taking differs from AMI and ICSI.

## Preparation

- URIs are the file names of the version 0.3 RTTM files.
- References are copied from those RTTM files.
- The audio was unpacked from the Hugging Face copy `diarizers-community/voxconverse` (CC BY 4.0), which stores the original WAV files. A file downloaded from the Oxford site works the same way.
- The scoring region covers the whole recording.
ckeck