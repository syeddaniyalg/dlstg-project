from pathlib import Path

from pyannote.core import Annotation

from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm
from dlstg.replay.cache import FrontendCache, FrontendRecord
from dlstg.replay.system import ReplaySystem
from dlstg.variant1b.oracle import ReferenceActivity
from dlstg.variant2.clustering import ORACLE, LearnedClustering, SampleRecorder
from dlstg.variant2.model import Scorer


class LearnedSystem(ReplaySystem):
    def __init__(self, name: str, options: dict, cache: FrontendCache, policy: str, scorer: Scorer | None = None,
                 record_every: int | None = None, new_offset: float = 0.0, cleaner: dict | None = None):
        super().__init__(name, options, cache, cleaner)
        self.policy, self.scorer = policy, scorer
        self.record_every, self.new_offset = record_every, new_offset
        self.recorder = None

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> LearnedClustering:
        options = self.options
        needs_reference = self.policy == ORACLE or self.record_every is not None
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri)) if needs_reference else None
        self.recorder = SampleRecorder(self.record_every) if self.record_every is not None else None
        return LearnedClustering(options["tau_active"], options["rho_update"], options["delta_new"], record.max_speakers,
                                 options["step"], options["duration"], self.policy, self.scorer, reference,
                                 record.timestamp_shift, self.recorder, self.new_offset)

    def collect(self, item: EvalItem, path: Path) -> Annotation:
        annotation = self.diarize_item(item)
        self.recorder.save(path)
        return annotation
