# AMI

The AMI Meeting Corpus contains recorded English meetings, mostly with four participants and natural overlapping speech.

## What is downloaded

| Item | Source | Local path |
|---|---|---|
| Headset mix audio, one file per meeting | Edinburgh AMI mirror, `amicorpus/<meeting>/audio/<meeting>.Mix-Headset.wav` | `raw/ami/audio/` |
| Split lists, `only_words` RTTM references and UEM files | BUT AMI-diarization-setup repository (Apache 2.0) | `raw/ami/setup/` |

## Fallback

If a meeting cannot be downloaded from the Edinburgh mirror, it is taken from the Hugging Face dataset `diarizers-community/ami` (configuration `ihm`, CC BY 4.0). That dataset was built from the same `Mix-Headset.wav` files and the `only_words` references of the AMI-diarization-setup, with the same 136 / 18 / 16 meeting split. It is stored as parquet shards. Only the shards that contain missing meetings are downloaded. Their WAV files are written to `raw/ami/audio/`, and each shard is deleted afterwards.

## Splits

The train, dev and test meeting lists come from the BUT AMI-diarization-setup repository (`lists/<split>.meetings.txt`). The `only_words` references are the ones used on the pyannote model cards.

## Preparation

- URIs are the meeting names (for example `ES2011a`).
- References are copied from the `only_words` RTTM files, and the scoring regions from the official UEM files.
