# NOTSOFAR-1

The NOTSOFAR-1 recorded meeting dataset contains short English meetings (about 6 minutes each), recorded in many rooms with several distant devices. The dataset is described as having 4 to 8 participants per meeting, but in the evaluation set used here `NumParticipants` ranges from 3 to 7.

## What is downloaded

The full evaluation set with ground truth, `240825.1_eval_full_with_GT` (129 meetings), from the Hugging Face dataset `microsoft/NOTSOFAR`. For each meeting:

| Item | Local path |
|---|---|
| Single-channel device recordings (`sc_*/ch0.wav`) | `raw/notsofar/240825.1_eval_full_with_GT/MTG/<meeting>/sc_<device>/` |
| `devices.json`, `gt_meeting_metadata.json`, `gt_transcription.json` | `raw/notsofar/240825.1_eval_full_with_GT/MTG/<meeting>/` |

Multi-channel and close-talk recordings are not downloaded. The dataset is public. If the environment variable `HF_TOKEN` is set, it is sent with the requests.

## Use

Testing only. RTTM references are not provided and must be built from `gt_transcription.json`.

## Preparation

- Each single-channel device of a meeting becomes its own recording. URIs combine meeting and device, for example `MTG_32000_plaza_0`.
- References are the utterances in `gt_transcription.json` (start time, end time, speaker). All devices of a meeting share the same reference.
- The device recordings were checked to have the meeting's length (`MeetingDurationSec`), which suggests they share the reference's timeline. The alignment itself was not confirmed in the dataset documentation.
- The scoring region covers the whole recording.
- References come from utterance start and end times, so pauses inside an utterance count as speech. Overlap measured on these references is therefore higher than on word-level references.
