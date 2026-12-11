from dataclasses import dataclass

from dlstg.evaluation.data import EvalItem
from dlstg.evaluation.metrics import load_rttm
from dlstg.replay.cache import FrontendCache, FrontendRecord
from dlstg.replay.system import ReplaySystem
from dlstg.turntaking.model import TurnTakingPrior
from dlstg.variant1b.clustering import MEMORY_MODES, PREVIOUS, WEIGHTED, HistoryClustering
from dlstg.variant1b.history import PriorTracker
from dlstg.variant1b.oracle import OracleClustering, ReferenceActivity
from dlstg.variant1b.oracle_new import OracleNewClustering
from dlstg.variant1b.true_history import TrueHistoryClustering

ORACLE_NAME = "oracle_assignment"
ORACLE_NEW_NAME = "oracle_new"
HISTORY_PREFIX = "v1b3"
TINY_WEIGHT = 1e-9
PREDICTED, TRUE = "predicted", "true"
HISTORIES = (PREDICTED, TRUE)
CONFIDENCE_SCALE = 0.1


@dataclass(frozen=True)
class HistorySpec:
    continuity: float
    graph: float = 0.0
    model: str | None = None
    margin: float | None = None
    delta: float | None = None
    history: str = PREDICTED
    memory: str = PREVIOUS

    def __post_init__(self):
        if (self.graph > 0) != (self.model is not None):
            raise ValueError("a graph weight above 0 needs a prior model, and a prior model needs a graph weight")
        if self.uses_history() != (self.margin is not None):
            raise ValueError("history weights above 0 need a voice margin, and a margin needs history weights")
        if self.history not in HISTORIES:
            raise ValueError(f"history must be one of {HISTORIES}")
        if self.history == TRUE and not self.uses_history():
            raise ValueError("true history needs a history weight above 0")
        if self.memory not in MEMORY_MODES:
            raise ValueError(f"memory must be one of {MEMORY_MODES}")
        if self.memory != PREVIOUS and (self.continuity == 0 or self.history == TRUE):
            raise ValueError("a memory mode other than previous needs predicted continuity above 0")

    def uses_history(self) -> bool:
        return self.continuity > 0 or self.graph > 0

    @property
    def name(self) -> str:
        if not self.uses_history():
            name = f"v1b_c{self.continuity}"
        else:
            name = f"{HISTORY_PREFIX}_c{self.continuity}_t{self.margin}"
            if self.graph > 0:
                name += f"_{self.model}_g{self.graph}"
            if self.memory != PREVIOUS:
                name += f"_{self.memory}"
        if self.delta is not None:
            name += f"_d{self.delta}"
        return name if self.history == PREDICTED else f"{name}_{TRUE}"

    def apply_delta(self, options: dict) -> dict:
        return options if self.delta is None else {**options, "delta_new": self.delta}


def history_spec(continuity: float, graph: float = 0.0, model: str | None = None, margin: float | None = None,
                 delta: float | None = None, history: str = PREDICTED, memory: str = PREVIOUS) -> HistorySpec:
    spec_model = model if graph > 0 else None
    spec_margin = margin if continuity > 0 or graph > 0 else None
    return HistorySpec(continuity, graph, spec_model, spec_margin, delta, history, memory)


class HistorySystem(ReplaySystem):
    def __init__(self, spec: HistorySpec, options: dict, cache: FrontendCache, prior: TurnTakingPrior | None = None):
        super().__init__(spec.name, options, cache)
        if spec.graph > 0 and prior is None:
            raise ValueError(f"{spec.name} needs a prior model")
        self.spec = spec
        self.prior = prior

    def make_tracker(self, record: FrontendRecord) -> PriorTracker | None:
        if self.spec.graph == 0:
            return None
        return PriorTracker(self.prior, record.max_speakers, self.options["step"], self.options["duration"])

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> HistoryClustering:
        options = self.options
        arguments = (options["tau_active"], options["rho_update"], options["delta_new"], record.max_speakers,
                     self.spec.continuity, self.spec.graph, self.spec.margin, self.make_tracker(record),
                     options["step"], options["duration"], self.spec.memory,
                     CONFIDENCE_SCALE if self.spec.memory == WEIGHTED else None)
        if self.spec.history == PREDICTED:
            return HistoryClustering(*arguments)
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri))
        return TrueHistoryClustering(reference, record.timestamp_shift, *arguments)


class OracleSystem(ReplaySystem):
    def __init__(self, options: dict, cache: FrontendCache):
        super().__init__(ORACLE_NAME, options, cache)

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> OracleClustering:
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri))
        return OracleClustering(self.options["tau_active"], record.max_speakers, reference, record.timestamp_shift)


@dataclass(frozen=True)
class OracleNewSpec:
    delta: float | None = None

    @property
    def name(self) -> str:
        return ORACLE_NEW_NAME if self.delta is None else f"{ORACLE_NEW_NAME}_d{self.delta}"

    def apply_delta(self, options: dict) -> dict:
        return options if self.delta is None else {**options, "delta_new": self.delta}


class OracleNewSystem(ReplaySystem):
    def __init__(self, spec: OracleNewSpec, options: dict, cache: FrontendCache):
        super().__init__(spec.name, options, cache)

    def make_clustering(self, record: FrontendRecord, item: EvalItem) -> OracleNewClustering:
        options = self.options
        reference = ReferenceActivity(load_rttm(item.rttm, item.uri))
        return OracleNewClustering(options["tau_active"], options["rho_update"], options["delta_new"],
                                   record.max_speakers, reference, record.timestamp_shift)
