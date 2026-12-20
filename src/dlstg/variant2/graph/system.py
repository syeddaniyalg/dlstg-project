from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm
from dlstg.replay.cache import FrontendCache, FrontendRecord
from dlstg.variant1b.oracle import ReferenceActivity
from dlstg.variant2.clustering import ORACLE
from dlstg.variant2.graph.clustering import GraphClustering, GraphRecorder, TrueGraphClustering
from dlstg.variant2.graph.model import GraphScorer
from dlstg.variant2.system import LearnedSystem


class GraphSystem(LearnedSystem):
    def __init__(self, name: str, options: dict, cache: FrontendCache, policy: str, scorer: GraphScorer | None = None,
                 record_every: int | None = None, new_offset: float = 0.0, true_graph: bool = False):
        super().__init__(name, options, cache, policy, scorer, record_every, new_offset)
        self.true_graph = true_graph

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> GraphClustering:
        options = self.options
        needs_reference = self.policy == ORACLE or self.record_every is not None or self.true_graph
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri)) if needs_reference else None
        self.recorder = GraphRecorder(self.record_every) if self.record_every is not None else None
        clustering = TrueGraphClustering if self.true_graph else GraphClustering
        return clustering(options["tau_active"], options["rho_update"], options["delta_new"], record.max_speakers,
                          options["step"], options["duration"], self.policy, self.scorer, reference,
                          record.timestamp_shift, self.recorder, self.new_offset)
