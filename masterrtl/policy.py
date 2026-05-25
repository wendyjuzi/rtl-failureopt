from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, Iterable, List

from .ast_utils import ASTFindings, PyverilogASTAnalyzer
from .failure_memory import has_incomplete_if_without_else

RE_NESTED_IF = re.compile(r"if\s*\(([^)]*)\)\s*begin\s*if\s*\(([^)]*)\)")
RE_BLOCKING_ASSIGN_IN_CLOCKED = re.compile(
    r"(always\s*@\s*\(posedge[^)]*\)[\s\S]*?)(?<!<)="
)
RE_CASE_HEAD = re.compile(r"case\s*\(([^)]+)\)")
RE_REDUNDANT_WIRE = re.compile(r"\n\s*wire\s+[a-zA-Z_]\w*\s*;\s*\n")
RE_INCOMPLETE_IF_BLOCK = re.compile(r"(if\s*\([^)]*\)\s*begin[\s\S]*?end)(?!\s*else)")
RE_ASSIGN_OP = re.compile(r"(?<![<>=!])=(?!=)")
RE_ELSE_WORD = re.compile(r"\belse\b")
RE_INDENT = re.compile(r"\s*")
RE_ALWAYS_BLOCKING = re.compile(r"always\s*@\s*\(posedge[^)]*\)[\s\S]*?(?<!<)=")
RE_CASE_WORD = re.compile(r"\bcase\s*\(")
RE_MODULE_SIG = re.compile(r"module\s+([a-zA-Z_]\w*)\s*\((.*?)\)\s*;", re.DOTALL)
RE_MULTI_SPACE = re.compile(r"\s+")
RE_POSEDGE_CLOCK = re.compile(r"always\s*@\s*\(\s*posedge\s+([a-zA-Z_]\w*)")
RE_QUICK_LINE_COMMENT = re.compile(r"//.*?$", flags=re.MULTILINE)
RE_QUICK_BLOCK_COMMENT = re.compile(r"/\*[\s\S]*?\*/")
RE_QUICK_BEGIN = re.compile(r"\bbegin\b")
RE_QUICK_END = re.compile(r"\bend\b")
RE_ASSIGN_LINE = re.compile(r"^\s*assign\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class CandidateAction:
    name: str
    transformed_code: str


@dataclass(frozen=True)
class HDLForgeDiagnostics:
    s_comp: float
    s_lint: float
    s_smoke: float
    s_trace: float
    s_budget: float
    z_score: float
    attempts_used: int
    should_escalate: bool


class LLMPolicyMock:
    def __init__(self, seed: int = 7) -> None:
        self._rng = random.Random(seed)
        self.ast_analyzer = PyverilogASTAnalyzer()

    def propose(self, verilog_code: str, *, max_actions: int = 6) -> List[CandidateAction]:
        actions = [
            self._add_pipeline_register,
            self._flatten_nested_if,
            self._convert_blocking_to_nonblocking,
            self._replace_case_with_if,
            self._remove_redundant_wire,
            self._introduce_temp_signal,
        ]
        self._rng.shuffle(actions)
        output: list[CandidateAction] = []
        for fn in actions[:max_actions]:
            new_code = fn(verilog_code)
            if new_code != verilog_code:
                output.append(CandidateAction(name=fn.__name__, transformed_code=new_code))
        return output

    def repair_from_patterns(
        self,
        verilog_code: str,
        patterns: set[str],
        *,
        max_actions: int = 3,
    ) -> List[CandidateAction]:
        findings = self.ast_analyzer.analyze(verilog_code)
        out: list[CandidateAction] = []
        if "blocking_assignment_in_clocked" in patterns:
            code = self._fix_blocking_assignments_with_ast(verilog_code, findings)
            if code != verilog_code:
                out.append(CandidateAction("repair_blocking_assignment", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "incomplete_if_without_else" in patterns:
            code = self._fix_incomplete_if_with_ast(verilog_code, findings)
            if code != verilog_code:
                out.append(CandidateAction("repair_incomplete_if_else", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "multiple_drivers_same_signal" in patterns:
            code = self._remove_duplicate_drivers_with_ast(verilog_code, findings)
            if code != verilog_code:
                out.append(CandidateAction("repair_duplicate_drivers", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "deep_control_datapath_chain" in patterns or "generic_bad_ppa" in patterns:
            code = self._insert_simple_pipeline_near_hotspot(verilog_code, findings)
            if code != verilog_code:
                out.append(CandidateAction("repair_pipeline_for_timing", code))
        return out[:max_actions]

    @staticmethod
    def _add_pipeline_register(code: str) -> str:
        if "module" not in code or "endmodule" not in code:
            return code
        if "pipeline_r" in code:
            return code
        clk_name = LLMPolicyMock._detect_clock_signal(code)
        snippet = (
            f"\n  reg [31:0] pipeline_r;\n"
            f"  always @(posedge {clk_name}) pipeline_r <= 32'b0;\n"
        )
        return code.replace("endmodule", snippet + "endmodule")

    @staticmethod
    def _flatten_nested_if(code: str) -> str:
        return RE_NESTED_IF.sub(r"if ((\1) && (\2))", code)

    @staticmethod
    def _convert_blocking_to_nonblocking(code: str) -> str:
        return RE_BLOCKING_ASSIGN_IN_CLOCKED.sub(r"\1<=", code, count=1)

    @staticmethod
    def _replace_case_with_if(code: str) -> str:
        if "case" not in code:
            return code
        return RE_CASE_HEAD.sub(r"if (\1 == 0)", code, count=1)

    @staticmethod
    def _remove_redundant_wire(code: str) -> str:
        return RE_REDUNDANT_WIRE.sub("\n", code, count=1)

    @staticmethod
    def _introduce_temp_signal(code: str) -> str:
        if "assign" not in code:
            return code
        return code.replace("assign", "wire tmp_opt;\n  assign", 1)

    @staticmethod
    def _complete_if_else(code: str) -> str:
        match = RE_INCOMPLETE_IF_BLOCK.search(code)
        if not match:
            return code
        fixed = match.group(1) + " else begin end"
        return code[: match.start()] + fixed + code[match.end() :]

    @staticmethod
    def _insert_simple_pipeline(code: str) -> str:
        if "endmodule" not in code:
            return code
        if "pipeline_stage_r" in code:
            return code
        clk_name = LLMPolicyMock._detect_clock_signal(code)
        snippet = (
            f"\n  reg [31:0] pipeline_stage_r;\n"
            f"  always @(posedge {clk_name}) pipeline_stage_r <= 32'b0;\n"
        )
        return code.replace("endmodule", snippet + "endmodule")

    @staticmethod
    def _detect_clock_signal(code: str) -> str:
        m = RE_POSEDGE_CLOCK.search(code)
        if m:
            return m.group(1)
        return "clk"

    @staticmethod
    def _replace_assignment_ops_at_lines(code: str, line_numbers: list[int]) -> str:
        if not line_numbers:
            return code
        lines = code.splitlines()
        for lineno in line_numbers:
            idx = lineno - 1
            if idx < 0 or idx >= len(lines):
                continue
            line = lines[idx]
            # Guard: never rewrite continuous assignments (invalid as "<=").
            if RE_ASSIGN_LINE.search(line):
                continue
            line = RE_ASSIGN_OP.sub("<=", line, count=1)
            lines[idx] = line
        return "\n".join(lines) + ("\n" if code.endswith("\n") else "")

    def _fix_blocking_assignments_with_ast(self, code: str, findings: ASTFindings) -> str:
        if findings.parse_ok and findings.blocking_assignment_linenos:
            return self._replace_assignment_ops_at_lines(code, findings.blocking_assignment_linenos)
        return self._convert_blocking_to_nonblocking(code)

    def _remove_duplicate_drivers_with_ast(self, code: str, findings: ASTFindings) -> str:
        if not (findings.parse_ok and findings.duplicate_driver_linenos):
            return code
        lines = code.splitlines()
        for lineno in sorted(set(findings.duplicate_driver_linenos), reverse=True):
            idx = lineno - 1
            if idx < 0 or idx >= len(lines):
                continue
            if "assign" not in lines[idx]:
                continue
            lines.pop(idx)
        return "\n".join(lines) + ("\n" if code.endswith("\n") else "")

    def _fix_incomplete_if_with_ast(self, code: str, findings: ASTFindings) -> str:
        if not (findings.parse_ok and findings.incomplete_if_linenos):
            return self._complete_if_else(code)
        patched = code
        for lineno in findings.incomplete_if_linenos[:2]:
            patched = self._insert_else_stub_for_if_line(patched, lineno)
        return patched

    @staticmethod
    def _insert_else_stub_for_if_line(code: str, if_lineno: int) -> str:
        lines = code.splitlines()
        idx = if_lineno - 1
        if idx < 0 or idx >= len(lines):
            return code
        if "if" not in lines[idx]:
            return code

        depth = 0
        end_idx = idx
        started = False
        for j in range(idx, len(lines)):
            line = lines[j]
            if "begin" in line:
                depth += line.count("begin")
                started = True
            if "end" in line:
                depth -= line.count("end")
            if started and depth <= 0:
                end_idx = j
                break
            if not started and ";" in line:
                end_idx = j
                break

        if end_idx + 1 < len(lines) and RE_ELSE_WORD.search(lines[end_idx + 1]):
            return code

        indent = RE_INDENT.match(lines[end_idx]).group(0)
        lines.insert(end_idx + 1, f"{indent}else begin")
        lines.insert(end_idx + 2, f"{indent}end")
        return "\n".join(lines) + ("\n" if code.endswith("\n") else "")

    def _insert_simple_pipeline_near_hotspot(self, code: str, findings: ASTFindings) -> str:
        if "pipeline_stage_r" in code:
            return code
        clk_name = self._detect_clock_signal(code)
        lines = code.splitlines()
        hotspot = findings.deep_path_linenos[0] if findings.deep_path_linenos else -1
        if hotspot > 0 and hotspot <= len(lines):
            idx = hotspot - 1
            indent = RE_INDENT.match(lines[idx]).group(0)
            lines.insert(idx, f"{indent}reg [31:0] pipeline_stage_r;")
            lines.insert(
                idx + 1,
                f"{indent}always @(posedge {clk_name}) pipeline_stage_r <= 32'b0;",
            )
            return "\n".join(lines) + ("\n" if code.endswith("\n") else "")
        return self._insert_simple_pipeline(code)


class MultiAgentPolicyMock(LLMPolicyMock):
    """HDLFORGE-like two-stage baseline with adaptive escalation controller."""

    def __init__(
        self,
        seed: int = 7,
        *,
        stage_a_plans: int = 3,
        stage_a_candidates_per_plan: int = 4,
        stage_a_attempt_cap: int = 5,
        escalation_threshold: float = 0.5,
        lint_warning_cap: int = 30,
        smoke_window: int = 100,
        trace_window: int = 64,
    ) -> None:
        super().__init__(seed=seed)
        self.stage_a_plans = stage_a_plans
        self.stage_a_candidates_per_plan = stage_a_candidates_per_plan
        self.stage_a_attempt_cap = stage_a_attempt_cap
        self.escalation_threshold = escalation_threshold
        self.lint_warning_cap = max(1, lint_warning_cap)
        self.smoke_window = max(1, smoke_window)
        self.trace_window = max(1, trace_window)

        # Z = w0 + sum(w_i * s_i), aligned with HDLFORGE Section 2.4.
        self._z_weights = (-0.20, 0.42, 0.18, 0.18, 0.16, 0.16)

        self._attempts_by_task: dict[str, int] = {}
        self._micro_tests_by_task: dict[str, set[str]] = {}
        self._last_failure_sig_by_task: dict[str, tuple[str, int]] = {}
        self._last_diag_by_task: dict[str, HDLForgeDiagnostics] = {}

    def propose(self, verilog_code: str, *, max_actions: int = 6) -> List[CandidateAction]:
        findings = self.ast_analyzer.analyze(verilog_code)
        task_key = self._task_key(verilog_code)
        attempts = self._attempts_by_task.get(task_key, 0) + 1
        self._attempts_by_task[task_key] = attempts

        safe_candidate = self._safe_repair_candidate(verilog_code, findings)
        stage_a = self._stage_a_generate_candidates(verilog_code, findings)
        if safe_candidate.transformed_code != verilog_code:
            stage_a.insert(0, safe_candidate)
        if not stage_a:
            stage_a = [
                CandidateAction(
                    name=f"stage_a.explorer.{a.name}",
                    transformed_code=a.transformed_code,
                )
                for a in super().propose(
                    verilog_code, max_actions=max(2, self.stage_a_candidates_per_plan)
                )
            ]

        ranked_a = self._judge_rank(stage_a, task_key=task_key, attempts_used=attempts)
        selected = ranked_a[: max(1, min(max_actions, self.stage_a_candidates_per_plan))]

        best_diag = (
            self._compute_diagnostics(
                selected[0].transformed_code, task_key=task_key, attempts_used=attempts
            )
            if selected
            else self._compute_diagnostics(verilog_code, task_key=task_key, attempts_used=attempts)
        )
        self._last_diag_by_task[task_key] = best_diag

        out: list[CandidateAction] = list(selected)
        if best_diag.should_escalate:
            stage_b = self._stage_b_generate_candidate(verilog_code, findings, task_key)
            if stage_b.transformed_code != verilog_code:
                out.insert(0, stage_b)

        return unique_actions(out)[:max_actions]

    def repair_from_patterns(
        self,
        verilog_code: str,
        patterns: set[str],
        *,
        max_actions: int = 3,
    ) -> List[CandidateAction]:
        task_key = self._task_key(verilog_code)
        micro_pool = self._micro_tests_by_task.setdefault(task_key, set())
        micro_pool.update(p for p in patterns if p)

        findings = self.ast_analyzer.analyze(verilog_code)
        repaired: list[CandidateAction] = []

        if "blocking_assignment_in_clocked" in patterns:
            code = self._fix_blocking_assignments_with_ast(verilog_code, findings)
            if code != verilog_code:
                repaired.append(CandidateAction("repair_agent.blocking_assignment", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "incomplete_if_without_else" in patterns:
            code = self._fix_incomplete_if_with_ast(verilog_code, findings)
            if code != verilog_code:
                repaired.append(CandidateAction("repair_agent.incomplete_if_else", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "multiple_drivers_same_signal" in patterns:
            code = self._remove_duplicate_drivers_with_ast(verilog_code, findings)
            if code != verilog_code:
                repaired.append(CandidateAction("repair_agent.duplicate_drivers", code))
                verilog_code = code
                findings = self.ast_analyzer.analyze(verilog_code)
        if "deep_control_datapath_chain" in patterns or "generic_bad_ppa" in patterns:
            code = self._insert_simple_pipeline_near_hotspot(verilog_code, findings)
            if code != verilog_code:
                repaired.append(CandidateAction("timing_agent.pipeline_stage", code))
        attempts = self._attempts_by_task.get(task_key, 1)
        ranked = self._judge_rank(repaired, task_key=task_key, attempts_used=attempts)
        return ranked[:max_actions]

    def _safe_repair_candidate(self, verilog_code: str, findings: ASTFindings) -> CandidateAction:
        candidate = self._apply_bundle(
            verilog_code,
            findings,
            ["fix_blocking", "complete_if_else", "drop_duplicate_drivers"],
        )
        return CandidateAction("stage_a.safe_repair", candidate)

    def _stage_a_generate_candidates(
        self, verilog_code: str, findings: ASTFindings
    ) -> list[CandidateAction]:
        plans = self._planner_make_plans(findings)[: self.stage_a_plans]
        out: list[CandidateAction] = []
        for plan_name, bundles in plans:
            for idx, bundle in enumerate(bundles[: self.stage_a_candidates_per_plan]):
                candidate = self._apply_bundle(verilog_code, findings, bundle)
                if candidate != verilog_code:
                    out.append(
                        CandidateAction(
                            name=f"stage_a.{plan_name}.{idx + 1}",
                            transformed_code=candidate,
                        )
                    )
        return out

    def _stage_b_generate_candidate(
        self,
        verilog_code: str,
        findings: ASTFindings,
        task_key: str,
    ) -> CandidateAction:
        # Stage B emulates a stronger model by applying multi-step targeted repair.
        micro_tests = self._micro_tests_by_task.get(task_key, set())
        chain: list[str] = [
            "fix_blocking",
            "complete_if_else",
            "drop_duplicate_drivers",
            "insert_pipeline",
            "flatten_if",
            "remove_redundant_wire",
        ]
        if "generic_bad_ppa" in micro_tests:
            chain.insert(0, "insert_pipeline")
        candidate = self._apply_bundle(verilog_code, findings, chain)
        if candidate == verilog_code:
            candidate = self._apply_bundle(
                verilog_code, findings, ["replace_case_if", "introduce_temp_signal"]
            )
        return CandidateAction("stage_b.escalated_specialist", candidate)

    def _planner_make_plans(self, findings: ASTFindings) -> list[tuple[str, list[list[str]]]]:
        repair_bundle = ["fix_blocking", "complete_if_else", "drop_duplicate_drivers"]
        timing_bundle = ["insert_pipeline", "flatten_if"]
        cleanup_bundle = ["remove_redundant_wire", "replace_case_if", "introduce_temp_signal"]

        if "deep_control_datapath_chain" in findings.patterns:
            timing_bundle = ["insert_pipeline", "insert_pipeline", "flatten_if"]
        if "multiple_drivers_same_signal" in findings.patterns:
            repair_bundle.insert(0, "drop_duplicate_drivers")
        if "blocking_assignment_in_clocked" in findings.patterns:
            repair_bundle.insert(0, "fix_blocking")

        plans = [
            ("plan_safety", [repair_bundle, cleanup_bundle, timing_bundle, ["fix_blocking", "flatten_if"]]),
            ("plan_timing", [timing_bundle, repair_bundle, ["insert_pipeline", "remove_redundant_wire"], cleanup_bundle]),
            ("plan_cleanup", [cleanup_bundle, repair_bundle, ["remove_redundant_wire", "fix_blocking"], timing_bundle]),
        ]
        return plans

    def _apply_bundle(self, code: str, findings: ASTFindings, bundle: list[str]) -> str:
        # Lazily sync between text and line buffer so multi-step line edits
        # don't repeatedly split/join long RTL strings.
        cur_code = code
        cur_lines: list[str] | None = None
        has_trailing_newline = code.endswith("\n")

        def ensure_lines() -> list[str]:
            nonlocal cur_lines
            if cur_lines is None:
                cur_lines = cur_code.splitlines()
            return cur_lines

        def ensure_code() -> str:
            nonlocal cur_code, cur_lines
            if cur_lines is not None:
                cur_code = "\n".join(cur_lines) + ("\n" if has_trailing_newline else "")
                cur_lines = None
            return cur_code

        def set_code(new_code: str) -> None:
            nonlocal cur_code, cur_lines, has_trailing_newline
            cur_code = new_code
            cur_lines = None
            has_trailing_newline = new_code.endswith("\n")

        for op in bundle:
            if op == "fix_blocking":
                if findings.parse_ok and findings.blocking_assignment_linenos:
                    self._replace_assignment_ops_in_lines(
                        ensure_lines(),
                        findings.blocking_assignment_linenos,
                    )
                else:
                    set_code(self._convert_blocking_to_nonblocking(ensure_code()))
                continue
            if op == "complete_if_else":
                if findings.parse_ok and findings.incomplete_if_linenos:
                    lines = ensure_lines()
                    for lineno in findings.incomplete_if_linenos[:2]:
                        self._insert_else_stub_for_if_line_in_lines(lines, lineno)
                else:
                    set_code(self._complete_if_else(ensure_code()))
                continue
            if op == "drop_duplicate_drivers":
                if findings.parse_ok and findings.duplicate_driver_linenos:
                    self._remove_duplicate_drivers_in_lines(
                        ensure_lines(),
                        findings.duplicate_driver_linenos,
                    )
                continue
            if op == "insert_pipeline":
                if "pipeline_stage_r" in ensure_code():
                    continue
                clk_name = self._detect_clock_signal(ensure_code())
                if findings.deep_path_linenos:
                    lines = ensure_lines()
                    hotspot = findings.deep_path_linenos[0]
                    idx = hotspot - 1
                    if 0 <= idx < len(lines):
                        indent = RE_INDENT.match(lines[idx]).group(0)
                        lines.insert(idx, f"{indent}reg [31:0] pipeline_stage_r;")
                        lines.insert(
                            idx + 1,
                            f"{indent}always @(posedge {clk_name}) pipeline_stage_r <= 32'b0;",
                        )
                    else:
                        set_code(self._insert_simple_pipeline(ensure_code()))
                else:
                    set_code(self._insert_simple_pipeline(ensure_code()))
                continue
            if op == "flatten_if":
                set_code(self._flatten_nested_if(ensure_code()))
                continue
            if op == "remove_redundant_wire":
                set_code(self._remove_redundant_wire(ensure_code()))
                continue
            if op == "replace_case_if":
                set_code(self._replace_case_with_if(ensure_code()))
                continue
            if op == "introduce_temp_signal":
                set_code(self._introduce_temp_signal(ensure_code()))
                continue

        return ensure_code()

    @staticmethod
    def _replace_assignment_ops_in_lines(lines: list[str], line_numbers: list[int]) -> None:
        if not line_numbers:
            return
        for lineno in line_numbers:
            idx = lineno - 1
            if idx < 0 or idx >= len(lines):
                continue
            lines[idx] = RE_ASSIGN_OP.sub("<=", lines[idx], count=1)

    @staticmethod
    def _remove_duplicate_drivers_in_lines(lines: list[str], line_numbers: list[int]) -> None:
        for lineno in sorted(set(line_numbers), reverse=True):
            idx = lineno - 1
            if idx < 0 or idx >= len(lines):
                continue
            if "assign" not in lines[idx]:
                continue
            lines.pop(idx)

    @staticmethod
    def _insert_else_stub_for_if_line_in_lines(lines: list[str], if_lineno: int) -> None:
        idx = if_lineno - 1
        if idx < 0 or idx >= len(lines):
            return
        if "if" not in lines[idx]:
            return
        depth = 0
        end_idx = idx
        started = False
        for j in range(idx, len(lines)):
            line = lines[j]
            if "begin" in line:
                depth += line.count("begin")
                started = True
            if "end" in line:
                depth -= line.count("end")
            if started and depth <= 0:
                end_idx = j
                break
            if not started and ";" in line:
                end_idx = j
                break
        if end_idx + 1 < len(lines) and RE_ELSE_WORD.search(lines[end_idx + 1]):
            return
        indent = RE_INDENT.match(lines[end_idx]).group(0)
        lines.insert(end_idx + 1, f"{indent}else begin")
        lines.insert(end_idx + 2, f"{indent}end")

    def _judge_rank(
        self,
        candidates: list[CandidateAction],
        *,
        task_key: str,
        attempts_used: int,
    ) -> list[CandidateAction]:
        if not candidates:
            return []

        def score(action: CandidateAction) -> float:
            diag = self._compute_diagnostics(
                action.transformed_code,
                task_key=task_key,
                attempts_used=attempts_used,
                update_trace=False,
            )
            noise = self._rng.random() * 0.02
            return diag.z_score + noise

        return sorted(candidates, key=score, reverse=True)

    def _compute_diagnostics(
        self,
        candidate_code: str,
        *,
        task_key: str,
        attempts_used: int,
        update_trace: bool = True,
    ) -> HDLForgeDiagnostics:
        findings = self.ast_analyzer.analyze(candidate_code)
        s_comp = 1.0 if self._quick_static_sanity(candidate_code) else 0.0

        lint_warnings = self._estimate_lint_warnings(candidate_code, findings)
        s_lint = 1.0 - min(lint_warnings, self.lint_warning_cap) / self.lint_warning_cap

        s_smoke = self._estimate_smoke_score(
            candidate_code,
            findings,
            task_key=task_key,
            compile_ok=(s_comp > 0.5),
        )

        signature = self._failure_signature(candidate_code, findings)
        s_trace = self._trace_stability_score(task_key, signature)
        if update_trace and signature:
            self._last_failure_sig_by_task[task_key] = signature

        s_budget = max(0.0, 1.0 - attempts_used / max(1, self.stage_a_attempt_cap))

        w0, w_comp, w_lint, w_smoke, w_trace, w_budget = self._z_weights
        z = (
            w0
            + w_comp * s_comp
            + w_lint * s_lint
            + w_smoke * s_smoke
            + w_trace * s_trace
            + w_budget * s_budget
        )
        escalate = (z < self.escalation_threshold) or (attempts_used >= self.stage_a_attempt_cap)

        return HDLForgeDiagnostics(
            s_comp=s_comp,
            s_lint=s_lint,
            s_smoke=s_smoke,
            s_trace=s_trace,
            s_budget=s_budget,
            z_score=z,
            attempts_used=attempts_used,
            should_escalate=escalate,
        )

    def _estimate_lint_warnings(self, code: str, findings: ASTFindings) -> int:
        warnings = 0
        if findings.parse_ok:
            warnings += len(findings.patterns) * 2
        if RE_ALWAYS_BLOCKING.search(code):
            warnings += 6
        if has_incomplete_if_without_else(code):
            warnings += 3
        if RE_CASE_WORD.search(code):
            warnings += 1
        return warnings

    def _estimate_smoke_score(
        self,
        code: str,
        findings: ASTFindings,
        *,
        task_key: str,
        compile_ok: bool,
    ) -> float:
        if not compile_ok:
            return 0.0
        micro_tests = self._micro_tests_by_task.setdefault(task_key, set())
        if not micro_tests:
            # U0: tiny default smoke checker proxy.
            return 0.55 if "assign" in code else 0.50
        fail = 0
        for p in micro_tests:
            if p == "blocking_assignment_in_clocked" and "blocking_assignment_in_clocked" in findings.patterns:
                fail += 1
            elif p == "multiple_drivers_same_signal" and "multiple_drivers_same_signal" in findings.patterns:
                fail += 1
            elif p == "incomplete_if_without_else" and "incomplete_if_without_else" in findings.patterns:
                fail += 1
            elif p == "deep_control_datapath_chain" and "deep_control_datapath_chain" in findings.patterns:
                fail += 1
        return max(0.0, 1.0 - fail / max(1, len(micro_tests)))

    def _trace_stability_score(
        self, task_key: str, signature: tuple[str, int] | None
    ) -> float:
        prev = self._last_failure_sig_by_task.get(task_key)
        if signature is None and prev is None:
            return 0.5
        if signature is None or prev is None:
            return 0.5
        same_signal = 1.0 if signature[0] == prev[0] else 0.0
        dt = abs(signature[1] - prev[1])
        near_time = 1.0 - min(dt, self.trace_window) / self.trace_window
        return 0.5 * same_signal + 0.5 * near_time

    @staticmethod
    def _failure_signature(
        code: str, findings: ASTFindings
    ) -> tuple[str, int] | None:
        if findings.blocking_assignment_linenos:
            return ("blocking", findings.blocking_assignment_linenos[0])
        if findings.incomplete_if_linenos:
            return ("if_else", findings.incomplete_if_linenos[0])
        if findings.duplicate_driver_linenos:
            return ("drivers", findings.duplicate_driver_linenos[0])
        if findings.deep_path_linenos:
            return ("deep_path", findings.deep_path_linenos[0])
        # fallback: coarse parse-based signature
        if not findings.parse_ok:
            return ("parse", len(code.splitlines()))
        return None

    @staticmethod
    def _task_key(verilog_code: str) -> str:
        m = RE_MODULE_SIG.search(verilog_code)
        if not m:
            return verilog_code[:120]
        mod = m.group(1)
        ports = RE_MULTI_SPACE.sub(" ", m.group(2)).strip()
        return f"{mod}:{ports}"

    @staticmethod
    def _quick_static_sanity(verilog_code: str) -> bool:
        verilog_code = RE_QUICK_BLOCK_COMMENT.sub("", verilog_code)
        verilog_code = RE_QUICK_LINE_COMMENT.sub("", verilog_code)
        if "module" not in verilog_code or "endmodule" not in verilog_code:
            return False
        begin_count = len(RE_QUICK_BEGIN.findall(verilog_code))
        end_count = len(RE_QUICK_END.findall(verilog_code))
        if begin_count != end_count:
            return False
        stack = 0
        for ch in verilog_code:
            if ch == "(":
                stack += 1
            elif ch == ")":
                stack -= 1
                if stack < 0:
                    return False
        return stack == 0


def unique_actions(actions: Iterable[CandidateAction]) -> List[CandidateAction]:
    seen = set()
    out: list[CandidateAction] = []
    for action in actions:
        if action.transformed_code in seen:
            continue
        seen.add(action.transformed_code)
        out.append(action)
    return out
