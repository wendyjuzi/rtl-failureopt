from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .failure_memory import FailureMemory, FailurePatternExtractor
from .mcts import MCTSConfig, MCTSOptimizer
from .policy import LLMPolicyMock, MultiAgentPolicyMock
from .sog import VerilogToSOG
from .surrogate import PPASurrogateModel, RTLTimerBackendConfig, RTLTimerSurrogateAdapter
from .types import Evaluation
from .yosys_calibration import YosysCalibrationConfig, YosysCalibrator

RE_LINE_COMMENT = re.compile(r"//.*?$", flags=re.MULTILINE)
RE_BLOCK_COMMENT = re.compile(r"/\*[\s\S]*?\*/")
RE_BEGIN = re.compile(r"\bbegin\b")
RE_END = re.compile(r"\bend\b")
RE_BAD_CONT_ASSIGN_NB = re.compile(r"^\s*assign\b[^;\n]*<=.*?;", flags=re.MULTILINE)
RE_PREPROC = re.compile(r"^\s*`(ifdef|ifndef|elsif|else|endif)\b", flags=re.MULTILINE)


@dataclass
class EngineConfig:
    iterations: int = 120
    rollout_depth: int = 3
    mcts_exploration: float = 1.2
    mcts_rollout_policy: str = "greedy"
    mcts_rollout_branching: int = 3
    w_wns: float = 3.0
    w_area: float = 0.03
    w_power: float = 0.2
    invalid_penalty: float = 2.0
    bad_ppa_threshold: float = -0.6
    timing_violation_threshold: float = -0.15
    enable_semantic_penalty: bool = False
    semantic_penalty_scale: float = 0.0
    surrogate_backend: str = "heuristic"
    rtl_timer_timing_model: str = ""
    rtl_timer_area_model: str = ""
    rtl_timer_power_model: str = ""
    enable_yosys_calibration: bool = False
    yosys_sample_every: int = 50
    yosys_max_samples: int = 40
    yosys_bin: str = "yosys"
    yosys_target_logic_levels: int = 35
    memory_path: str = ".masterrtl/failure_memory.json"
    random_seed: int = 42
    policy_mode: str = "single"


@dataclass(frozen=True)
class OptimizationResult:
    best_code: str
    best_reward: float
    best_action: str
    explored_nodes: int
    stored_fail_patterns: list[str]
    best_valid: bool = False
    best_wns: float = math.nan
    best_area: float = math.nan
    best_power: float = math.nan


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
        if self.config.policy_mode in {"multi_agent", "hdlforge_baseline"}:
            self.policy = MultiAgentPolicyMock(seed=self.config.random_seed)
        else:
            self.policy = LLMPolicyMock(seed=self.config.random_seed)
        self.pattern_extractor = FailurePatternExtractor()
        self.failure_memory = FailureMemory(Path(self.config.memory_path))
        self.yosys_calibrator = YosysCalibrator(
            YosysCalibrationConfig(
                enabled=self.config.enable_yosys_calibration,
                sample_every=self.config.yosys_sample_every,
                max_samples=self.config.yosys_max_samples,
                yosys_bin=self.config.yosys_bin,
                target_logic_levels=self.config.yosys_target_logic_levels,
            )
        )
        self._eval_counter = 0

    def optimize(self, initial_verilog: str) -> OptimizationResult:
        try:
            mcts_config = MCTSConfig(
                iterations=self.config.iterations,
                rollout_depth=self.config.rollout_depth,
                exploration=self.config.mcts_exploration,
                rollout_policy=self.config.mcts_rollout_policy,
                rollout_branching=self.config.mcts_rollout_branching,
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
                best_valid=(best.evaluation.valid if best.evaluation else False),
                best_wns=(
                    best.evaluation.diagnostics.get("wns", math.nan)
                    if best.evaluation
                    else math.nan
                ),
                best_area=(
                    best.evaluation.diagnostics.get("area", math.nan)
                    if best.evaluation
                    else math.nan
                ),
                best_power=(
                    best.evaluation.diagnostics.get("power", math.nan)
                    if best.evaluation
                    else math.nan
                ),
            )
        finally:
            # Batch-persist failure memory once per optimization run.
            self.failure_memory.save()

    def evaluate(self, verilog_code: str) -> Evaluation:
        self._eval_counter += 1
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
                    "wns": prediction.wns,
                    "area": prediction.area,
                    "power": prediction.power,
                    "raw_wns": prediction.wns,
                    "raw_area": prediction.area,
                    "raw_power": prediction.power,
                },
            )

        compile_ok = self._quick_compile_check(verilog_code)
        sog = self.compiler.compile(verilog_code)
        pred_raw = self.surrogate.predict(sog.features)
        pred, calibration_info = self.yosys_calibrator.maybe_calibrate(
            verilog_code, pred_raw, self._eval_counter
        )
        semantic_penalty_raw = 0.0
        semantic_penalty = 0.0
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
                "raw_wns": pred_raw.wns,
                "raw_area": pred_raw.area,
                "raw_power": pred_raw.power,
                "semantic_penalty": semantic_penalty,
                "semantic_penalty_raw": semantic_penalty_raw,
                "timing_violation": 1.0 if timing_violation else 0.0,
                "ast_parse_ok": 1.0 if ast_findings.parse_ok else 0.0,
                "eval_counter": float(self._eval_counter),
                **calibration_info,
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
        verilog_code = RE_BLOCK_COMMENT.sub("", verilog_code)
        verilog_code = RE_LINE_COMMENT.sub("", verilog_code)
        required_tokens = ["module", "endmodule"]
        if not all(tok in verilog_code for tok in required_tokens):
            return False
        if RE_BAD_CONT_ASSIGN_NB.search(verilog_code):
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
        begin_count = len(RE_BEGIN.findall(verilog_code))
        end_count = len(RE_END.findall(verilog_code))
        if begin_count != end_count:
            return False
        # Preprocessor balance check: unmatched `ifdef/`ifndef often breaks real compilers.
        pp_depth = 0
        for m in RE_PREPROC.finditer(verilog_code):
            key = m.group(1)
            if key in {"ifdef", "ifndef"}:
                pp_depth += 1
            elif key == "endif":
                pp_depth -= 1
                if pp_depth < 0:
                    return False
        if pp_depth != 0:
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
