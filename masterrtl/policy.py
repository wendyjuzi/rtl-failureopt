from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterable, List

from .ast_utils import ASTFindings, PyverilogASTAnalyzer


@dataclass(frozen=True)
class CandidateAction:
    name: str
    transformed_code: str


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
        if "module" not in code or "endmodule" not in code or "always @(posedge" in code:
            return code
        snippet = "\n  reg [31:0] pipeline_r;\n  always @(posedge clk) pipeline_r <= 32'b0;\n"
        return code.replace("endmodule", snippet + "endmodule")

    @staticmethod
    def _flatten_nested_if(code: str) -> str:
        return re.sub(r"if\s*\(([^)]*)\)\s*begin\s*if\s*\(([^)]*)\)", r"if ((\1) && (\2))", code)

    @staticmethod
    def _convert_blocking_to_nonblocking(code: str) -> str:
        return re.sub(r"(always\s*@\s*\(posedge[^)]*\)[\s\S]*?)(?<!<)=", r"\1<=", code, count=1)

    @staticmethod
    def _replace_case_with_if(code: str) -> str:
        if "case" not in code:
            return code
        return re.sub(r"case\s*\(([^)]+)\)", r"if (\1 == 0)", code, count=1)

    @staticmethod
    def _remove_redundant_wire(code: str) -> str:
        return re.sub(r"\n\s*wire\s+[a-zA-Z_]\w*\s*;\s*\n", "\n", code, count=1)

    @staticmethod
    def _introduce_temp_signal(code: str) -> str:
        if "assign" not in code:
            return code
        return code.replace("assign", "wire tmp_opt;\n  assign", 1)

    @staticmethod
    def _complete_if_else(code: str) -> str:
        pattern = re.compile(r"(if\s*\([^)]*\)\s*begin[\s\S]*?end)(?!\s*else)")
        match = pattern.search(code)
        if not match:
            return code
        fixed = match.group(1) + " else begin end"
        return code[: match.start()] + fixed + code[match.end() :]

    @staticmethod
    def _insert_simple_pipeline(code: str) -> str:
        if "always @(posedge" not in code or "endmodule" not in code:
            return code
        if "pipeline_stage_r" in code:
            return code
        snippet = "\n  reg [31:0] pipeline_stage_r;\n  always @(posedge clk) pipeline_stage_r <= 32'b0;\n"
        return code.replace("endmodule", snippet + "endmodule")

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
            line = re.sub(r"(?<![<>=!])=(?!=)", "<=", line, count=1)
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

        if end_idx + 1 < len(lines) and re.search(r"\belse\b", lines[end_idx + 1]):
            return code

        indent = re.match(r"\s*", lines[end_idx]).group(0)
        lines.insert(end_idx + 1, f"{indent}else begin")
        lines.insert(end_idx + 2, f"{indent}end")
        return "\n".join(lines) + ("\n" if code.endswith("\n") else "")

    def _insert_simple_pipeline_near_hotspot(self, code: str, findings: ASTFindings) -> str:
        if "pipeline_stage_r" in code:
            return code
        lines = code.splitlines()
        hotspot = findings.deep_path_linenos[0] if findings.deep_path_linenos else -1
        if hotspot > 0 and hotspot <= len(lines):
            idx = hotspot - 1
            indent = re.match(r"\s*", lines[idx]).group(0)
            lines.insert(idx, f"{indent}reg [31:0] pipeline_stage_r;")
            lines.insert(idx + 1, f"{indent}always @(posedge clk) pipeline_stage_r <= 32'b0;")
            return "\n".join(lines) + ("\n" if code.endswith("\n") else "")
        return self._insert_simple_pipeline(code)


def unique_actions(actions: Iterable[CandidateAction]) -> List[CandidateAction]:
    seen = set()
    out: list[CandidateAction] = []
    for action in actions:
        if action.transformed_code in seen:
            continue
        seen.add(action.transformed_code)
        out.append(action)
    return out
