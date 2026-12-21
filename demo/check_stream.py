import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dlstg.settings import configure_environment, seed_everything

configure_environment()

import numpy as np
import soundfile as sf
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate
from tqdm import tqdm

from diarizer import LATENCY, LiveStream, build_pipeline
from dlstg.evaluation.data import load_split
from dlstg.evaluation.metrics import load_rttm, load_uem
from dlstg.experiment import DEFAULT_EXPERIMENT, load_experiment

STORED_RUN = "latency/graph_noturn_l1"
PIECE = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream a test recording through the live demo pipeline in small "
                                                 "pieces and compare its output with the stored 1 s result.")
    parser.add_argument("--dataset", default="ami")
    parser.add_argument("--uri", default="IS1009a")
    return parser.parse_args()


def find_item(experiment, dataset: str, uri: str):
    items = [item for item in load_split(experiment, "test", dataset, None) if item.uri == uri]
    if not items:
        raise SystemExit(f"{uri} is not in the {dataset} test split")
    return items[0]


def stream_file(stream: LiveStream, audio: Path) -> Annotation:
    samples, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    if rate != stream.rate:
        raise SystemExit(f"expected {stream.rate} Hz audio, got {rate} Hz")
    samples = samples.mean(axis=1)
    size = int(PIECE * rate)
    annotation = Annotation()
    for start in tqdm(range(0, len(samples), size), desc="stream", unit="piece"):
        for segment in stream.push(samples[start:start + size]):
            annotation[Segment(segment["start"], segment["end"]), str(segment["speaker"])] = segment["speaker"]
    return annotation.support()


def der(reference: Annotation, hypothesis: Annotation, uem) -> float:
    return 100 * DiarizationErrorRate(collar=0.0, skip_overlap=False)(reference, hypothesis, uem=uem)


def main() -> None:
    args = parse_args()
    seed_everything()
    experiment = load_experiment(DEFAULT_EXPERIMENT)
    item = find_item(experiment, args.dataset, args.uri)
    stream = LiveStream(build_pipeline(latency=LATENCY), padding=0.0)
    live = stream_file(stream, item.audio)
    stored = load_rttm(experiment.results_root / STORED_RUN / "test" / args.dataset / "rttm" / f"{item.uri}.rttm", item.uri)
    reference = load_rttm(item.rttm, item.uri)
    uem = load_uem(item.uem, item.uri)
    end = min(stream.decided_until(), max(s.end for s in stored.get_timeline()))
    region = uem.crop(Segment(0, end))
    print(f"{item.uri}: compared region 0 to {end:.1f} s")
    print(f"DER of the live output against the stored output: {der(stored, live, region):.2f}")
    print(f"DER against the reference: live {der(reference, live, region):.2f}, stored {der(reference, stored, region):.2f}")


if __name__ == "__main__":
    main()
