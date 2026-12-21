# Live Demo

A local web page that runs the main system of the report on live microphone audio and draws who is speaking as the conversation unfolds. The system is the graph matching network of Variant 2, step 3 (`noturn`, seed 42), at 1 s latency, the setting compared with LS-EEND in the report.

## What the page shows

- **Who spoke when.** One row per detected speaker. A block starts when a speaker is detected and grows along the time axis while the speaker continues; overlapping speakers appear as parallel blocks. The dashed line marks the decision point, and the shaded strip to its right is the last second of audio, which has been heard but not yet decided.
- **Speaker graph.** Speakers as nodes, sized by their share of speech. An arrow from A to B counts the times B started within 1 s after A stopped. A ring marks the current speaker. The graph is drawn from the system's output for illustration; the `noturn` model itself does not use speaker-to-speaker edges.
- **Controls.** Start opens the microphone and begins a new session, Pause suspends capture and resumes it in the same session, and Stop ends the session and keeps the final timeline on screen.

## Running it

The demo uses the environment of the main project (see [../scripts/README.md](../scripts/README.md)), the trained checkpoint in `results/variant2_graph/models/`, and the tuned threshold in `results/variant1b/selection_fair.json`. It also needs `aiohttp`.

```
pip install -e ".[eval,demo]"
python demo/server.py
```

Open http://127.0.0.1:8000 in Chrome or Edge, allow microphone access, and press Start. The first labels appear between 1 and 1.5 s after speech begins. Only one session is served at a time.

## Faithfulness to the evaluated system

The server runs diart's pipeline with its matching step replaced by the graph network, the same model files and the same thresholds as the stored 1 s results. Each live chunk is processed in a zero-padded batch of 32, which reproduces the front-end outputs of the evaluation run exactly; without it, the GPU gives slightly different numbers for a single chunk. Microphone audio is resampled to 16 kHz by the browser, and the stream starts with 4.5 s of silence so that the first decision is made after 0.5 s of speech.

`check_stream.py` streams a recorded test meeting through the live code in 0.25 s pieces and compares the output with the stored result:

```
python demo/check_stream.py --dataset ami --uri IS1009a
```

On the AMI meeting IS1009a, the live output differs from the stored output by 0.07 DER points, and its DER against the reference is 28.73, against 28.75 for the stored output.

## Files

| File | Purpose |
|---|---|
| `diarizer.py` | Builds the pipeline with the selected graph network and streams audio through it. |
| `server.py` | Serves the page and a WebSocket that receives audio and returns speaker segments. |
| `check_stream.py` | Compares the live code with the stored 1 s result on one test recording. |
| `static/` | The page: layout, style, audio capture worklet and the timeline and graph drawing. |
