from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class SOGFeatures:
    op_count: int
    mux_count: int
    reg_count: int
    depth_hint: int
    fanout_hint: int


@dataclass(frozen=True)
class PPAPrediction:
    wns: float
    area: float
    power: float


@dataclass(frozen=True)
class Evaluation:
    verilog: str
    valid: bool
    prediction: PPAPrediction
    reward: float
    failure_patterns: List[str] = field(default_factory=list)
    diagnostics: Dict[str, float] = field(default_factory=dict)
