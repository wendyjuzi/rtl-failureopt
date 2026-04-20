from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .failure_memory import FailureMemory, FailurePatternExtractor
from .mcts import MCTSConfig, MCTSOptimizer
from .policy import LLMPolicyMock
from .sog import VerilogToSOG
from .surrogate import PPASurrogateModel, RTLTimerBackendConfig, RTLTimerSurrogateAdapter
from .types import Evaluation


@dataclass
class EngineConfig:
    iterations: int = 120
    rollout_depth: int = 3
    w_wns: float = 3.0
    w_area: float = 0.03
    w_power: float = 0.2
    invalid_penalty: float = 2.0
    bad_ppa_threshold: float = -0.6
    timing_violation_threshold: float = -0.15
    enable_semantic_penalty: bool = True
    surrogate_backend: str = "heuristic"
    rtl_timer_timing_model: str = ""
    rtl_timer_area_model: str = ""
    rtl_timer_power_model: str = ""
    memory_path: str = ".masterrtl/failure_memory.json"
    random_seed: int = 42


@dataclass(frozen=True)
class OptimizationResult:
    best_code: str
    best_reward: float
    best_action: str
    explored_nodes: int
    stored_fail_patterns: list[str]


class MasterRTLEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.compiler = VerilogToSOG()
        if self.config.surrogate_backend in {"heuristic", "rtl_timer_xgb"}:
            self.surrogate = RTLTimerSurrogateAdapter(
                RTLTimerBackendConfig(
                    backend=self.config.surrogate_backend,
                    timing_model_path=self.config.rtl_timer_timing_model,
                    area_model_path=self.config.rtl_timer_area_model,
                    power_model_path=self.config.rtl_timer_power_model,
                )
            )
        else:
            self.surrogate = PPASurrogateModel()
        self.policy = LLMPolicyMock(seed=self.config.random_seed)
        self.pattern_extractor = FailurePatternExtractor()
        self.failure_memory = FailureMemory(Path(self.config.memory_path))

    def optimize(self, initial_verilog: str) -> OptimizationResult:
        mcts_config = MCTSConfig(
            iterations=self.config.iterations,
            rollout_depth=self.config.rollout_depth,
            seed=self.config.random_seed,
        )
        optimizer = MCTSOptimizer(
            config=mcts_config,
            evaluate=self.evaluate,
            policy=self.policy,
            global_failure_patterns=set(self.failure_memory.patterns),
        )
        root = optimizer.search(initial_verilog)
        best = optimizer.best_leaf(root)
        return OptimizationResult(
            best_code=best.code,
            best_reward=best.evaluation.reward if best.evaluation else float("-inf"),
            best_action=best.action_name,
            explored_nodes=self._count_nodes(root),
            stored_fail_patterns=sorted(self.failure_memory.patterns),
        )

    def evaluate(self, verilog_code: str) -> Evaluation:
        ast_findings = self.failure_memory.analyze(verilog_code)
        if self.failure_memory.should_prune(verilog_code, ast_findings):
            sog = self.compiler.compile(verilog_code)
            prediction = self.surrogate.predict(sog.features)
            return Evaluation(
                verilog=verilog_code,
                valid=False,
                prediction=prediction,
                reward=-100.0,
                failure_patterns=["pruned_by_failure_memory"],
                diagnostics={
                    "pruned": 1.0,
                    "ast_parse_ok": 1.0 if ast_findings.parse_ok else 0.0,
                },
            )

        compile_ok = self._quick_compile_check(verilog_code)
        sog = self.compiler.compile(verilog_code)
        pred = self.surrogate.predict(sog.features)
        semantic_penalty = (
            self.failure_memory.semantic_penalty(verilog_code, sog.features, ast_findings)
            if self.config.enable_semantic_penalty
            else 0.0
        )
        reward = self._calc_reward(pred.wns, pred.area, pred.power, compile_ok) - semantic_penalty
        bad_ppa = reward < self.config.bad_ppa_threshold
        timing_violation = pred.wns < self.config.timing_violation_threshold
        if timing_violation and sog.features.depth_hint >= 3:
            self.failure_memory.add_critical_path_signature(sog.features)
        failure_patterns = self.pattern_extractor.extract(
            verilog_code,
            compile_ok=compile_ok,
            bad_ppa=bad_ppa,
            ast_findings=ast_findings,
        )
        if failure_patterns:
            self.failure_memory.add_patterns(failure_patterns)
        return Evaluation(
            verilog=verilog_code,
            valid=compile_ok,
            prediction=pred,
            reward=reward,
            failure_patterns=failure_patterns,
            diagnostics={
                "wns": pred.wns,
                "area": pred.area,
                "power": pred.power,
                "semantic_penalty": semantic_penalty,
                "timing_violation": 1.0 if timing_violation else 0.0,
                "ast_parse_ok": 1.0 if ast_findings.parse_ok else 0.0,
            },
        )

    def _calc_reward(self, wns: float, area: float, power: float, valid: bool) -> float:
        reward = (
            self.config.w_wns * wns
            - self.config.w_area * area
            - self.config.w_power * power
        )
        if not valid:
            reward -= self.config.invalid_penalty
        return reward

    @staticmethod
    def _quick_compile_check(verilog_code: str) -> bool:
        required_tokens = ["module", "endmodule"]
        if not all(tok in verilog_code for tok in required_tokens):
            return False
        stack = 0
        for ch in verilog_code:
            if ch == "(":
                stack += 1
            elif ch == ")":
                stack -= 1
                if stack < 0:
                    return False
        if stack != 0:
            return False
        begin_count = len(re.findall(r"\bbegin\b", verilog_code))
        end_count = len(re.findall(r"\bend\b", verilog_code))
        if begin_count != end_count:
            return False
        return True

    @staticmethod
    def _count_nodes(root) -> int:
        count = 0
        stack = [root]
        while stack:
            cur = stack.pop()
            count += 1
            stack.extend(cur.children)
        return count
