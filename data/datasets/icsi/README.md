# ICSI

The ICSI Meeting Corpus contains 75 recorded English meetings with 3 to 10 participants (about 6 on average), about 72 hours of speech in total.

## What is downloaded

| Item | Source | Local path |
|---|---|---|
| Headset mix audio, one file per meeting | Edinburgh mirror, `ICSIsignals/NXT/<meeting>.interaction.wav` | `raw/icsi/audio/<meeting>.Mix-Headset.wav` |
| Core NXT annotations | Edinburgh mirror, `ICSICorpusAnnotations/ICSI_core_NXT.zip` | `raw/icsi/annotations/` |

If the Edinburgh mirror fails, the same files are taken from the Hugging Face dataset `aaronyee/icsi-meeting-corpus` (CC BY 4.0). It is an unofficial upload, not one by ICSI or Edinburgh. It contains all 75 `interaction.wav` files and the `ICSI/` annotation folder, with the same layout as the zip file.

The public mirror is used because the LDC release does not include the headset mix audio and names some sessions differently.

## Splits

ICSI has no official diarization split. The split follows Renals and Swietojanski (HSCMA 2014), as used in the lhotse recipe:

| Split | Meetings |
|---|---|
| train | 70 meetings |
| dev | Bmr021, Bns001 |
| test | Bmr013, Bmr018, Bro021 |

The dev and test sets are small (5 meetings in total). RTTM references are not provided and must be built from the NXT annotations.

## Preparation

- URIs are the meeting names (for example `Bmr021`).
- References are built from the NXT segment files (`ICSI/Segments/<meeting>.<channel>.segs.xml`). Each segment gives a start time, an end time and a participant. Segments without times are skipped.
- AMI's `only_words` references are built from word timings, and pauses between words split a speaker's speech into separate segments. ICSI segments are longer units (dialogue acts and transcript segments) and may include pauses. How much extra speech this adds was not measured.
- The scoring region covers the whole recording.
