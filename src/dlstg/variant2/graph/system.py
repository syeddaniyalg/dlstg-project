from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm
from dlstg.replay.cache import FrontendRecord
from dlstg.variant1b.oracle import ReferenceActivity
from dlstg.variant2.clustering import ORACLE
from dlstg.variant2.graph.clustering import GraphClustering, GraphRecorder
from dlstg.variant2.system import LearnedSystem


class GraphSystem(LearnedSystem):
    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> GraphClustering:
        options = self.options
        needs_reference = self.policy == ORACLE or self.record_every is not None
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri)) if needs_reference else None
        self.recorder = GraphRecorder(self.record_every) if self.record_every is not None else None
        return GraphClustering(options["tau_active"], options["rho_update"], options["delta_new"], record.max_speakers,
                               options["step"], options["duration"], self.policy, self.scorer, reference,
                               record.timestamp_shift, self.recorder, self.new_offset)
