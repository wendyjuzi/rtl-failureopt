from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Set

from .ast_utils import ASTFindings, PyverilogASTAnalyzer
from .types import SOGFeatures

RE_IF_TOKEN = re.compile(r"\bif\b|\belse\b|\bbegin\b|\bend\b|;")
RE_BLOCKING_IN_CLOCKED = re.compile(
    r"always\s*@\s*\(posedge[^)]*\)[\s\S]*?(?<!<)=",
    flags=re.IGNORECASE,
)
RE_ASSIGN_TARGET = re.compile(r"assign\s+([a-zA-Z_]\w*)\s*=")
RE_IF_KEYWORD = re.compile(r"\bif\b")
RE_MUL = re.compile(r"\*")


def has_incomplete_if_without_else(verilog_code: str) -> bool:
    """
    Lightweight fallback checker for missing-else branches when AST is unavailable.
    It tracks begin/end and else pairing for if-statements.
    """
    stack: list[str] = []

    for m in RE_IF_TOKEN.finditer(verilog_code):
        tok = m.group(0)
        if tok == "if":
            stack.append("wait_if")
            continue

        if tok == "begin":
            if stack and stack[-1] == "wait_if":
                stack[-1] = "if_block"
            else:
                stack.append("block")
            continue

        if tok == ";":
            if stack and stack[-1] == "wait_if":
                # Single-statement if is closed; it may still need an else.
                stack[-1] = "closed_if"
            continue

        if tok == "end":
            if not stack:
                continue
            top = stack.pop()
            if top == "if_block":
                stack.append("closed_if")
            continue

        if tok == "else":
            # Attach else to nearest recently closed if marker.
            for i in range(len(stack) - 1, -1, -1):
                if stack[i] == "closed_if":
                    stack.pop(i)
                    break
            continue

    # Unmatched if states indicate missing else.
    for item in stack:
        if item in {"wait_if", "if_block", "closed_if"}:
            return True
    return False


@dataclass
class FailureMemory:
    storage_path: Path
    patterns: Set[str] = field(default_factory=set)
    pattern_counts: Dict[str, int] = field(default_factory=dict)
    critical_path_signatures: Set[str] = field(default_factory=set)
    ast_analyzer: PyverilogASTAnalyzer = field(default_factory=PyverilogASTAnalyzer, repr=False)
    _dirty: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        if self.storage_path.exists():
            self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.patterns = set(raw.get("patterns", []))
            self.pattern_counts = dict(raw.get("pattern_counts", {}))
            self.critical_path_signatures = set(raw.get("critical_path_signatures", []))
            self._dirty = False
        except Exception:
            self.patterns = set()
            self.pattern_counts = {}
            self.critical_path_signatures = set()
            self._dirty = False

    def save(self) -> None:
        if not self._dirty:
            return
        payload = {
            "patterns": sorted(self.patterns),
            "pattern_counts": self.pattern_counts,
            "critical_path_signatures": sorted(self.critical_path_signatures),
        }
        self.storage_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._dirty = False

    def add_patterns(self, patterns: Iterable[str], *, auto_save: bool = False) -> None:
        changed = False
        for p in patterns:
            if p:
                if p not in self.patterns:
                    changed = True
                self.patterns.add(p)
                old = self.pattern_counts.get(p, 0)
                new = old + 1
                if new != old:
                    changed = True
                self.pattern_counts[p] = new
        if changed:
            self._dirty = True
        if auto_save:
            self.save()

    def add_critical_path_signature(self, features: SOGFeatures, *, auto_save: bool = False) -> None:
        signature = self._feature_signature(features)
        if signature not in self.critical_path_signatures:
            self.critical_path_signatures.add(signature)
            self._dirty = True
        if auto_save:
            self.save()

    def analyze(self, verilog_code: str) -> ASTFindings:
        return self.ast_analyzer.analyze(verilog_code)

    def should_prune(self, verilog_code: str, ast_findings: ASTFindings | None = None) -> bool:
        findings = ast_findings or self.analyze(verilog_code)
        if not findings.parse_ok:
            return False
        matched = [p for p in self.patterns if self._match_pattern(p, verilog_code, findings)]
        if not matched:
            return False
        # Conservative pruning: avoid early lock-in on complex designs where
        # broad patterns (e.g. deep datapaths) naturally remain present.
        matched_set = set(matched)
        hard_pair = {"multiple_drivers_same_signal", "blocking_assignment_in_clocked"}
        if hard_pair.issubset(matched_set):
            return True
        if "incomplete_if_without_else" in matched_set and len(matched_set) >= 2:
            return True
        return len(matched_set) >= 3

    def semantic_penalty(
        self,
        verilog_code: str,
        features: SOGFeatures,
        ast_findings: ASTFindings | None = None,
    ) -> float:
        findings = ast_findings or self.analyze(verilog_code)
        penalty = 0.0
        for p in self.patterns:
            if self._match_pattern(p, verilog_code, findings):
                penalty += 0.4 + min(0.9, 0.08 * self.pattern_counts.get(p, 1))
        if self._feature_signature(features) in self.critical_path_signatures:
            penalty += 1.2
        return penalty

    @staticmethod
    def _feature_signature(features: SOGFeatures) -> str:
        depth_bucket = min(6, max(1, features.depth_hint))
        mux_bucket = min(6, max(0, features.mux_count // 2))
        op_bucket = min(10, max(1, features.op_count // 3))
        return f"d{depth_bucket}_m{mux_bucket}_o{op_bucket}"

    @staticmethod
    def _match_pattern(pattern: str, code: str, ast_findings: ASTFindings | None = None) -> bool:
        if ast_findings and ast_findings.parse_ok:
            if pattern in ast_findings.patterns:
                return True
            if pattern in {
                "blocking_assignment_in_clocked",
                "multiple_drivers_same_signal",
                "incomplete_if_without_else",
                "deep_control_datapath_chain",
            }:
                return False
        if pattern == "blocking_assignment_in_clocked":
            return bool(RE_BLOCKING_IN_CLOCKED.search(code))
        if pattern == "multiple_drivers_same_signal":
            assigns = RE_ASSIGN_TARGET.findall(code)
            return len(assigns) != len(set(assigns))
        if pattern == "incomplete_if_without_else":
            return has_incomplete_if_without_else(code)
        return False


class FailurePatternExtractor:
    def extract(
        self,
        verilog_code: str,
        *,
        compile_ok: bool,
        bad_ppa: bool,
        ast_findings: ASTFindings | None = None,
    ) -> list[str]:
        patterns: list[str] = []
        if ast_findings and ast_findings.parse_ok:
            patterns.extend(sorted(ast_findings.patterns))
        else:
            if RE_BLOCKING_IN_CLOCKED.search(verilog_code):
                patterns.append("blocking_assignment_in_clocked")
            assigns = RE_ASSIGN_TARGET.findall(verilog_code)
            if len(assigns) != len(set(assigns)):
                patterns.append("multiple_drivers_same_signal")
            if has_incomplete_if_without_else(verilog_code):
                patterns.append("incomplete_if_without_else")
            if len(RE_IF_KEYWORD.findall(verilog_code)) >= 4 and len(RE_MUL.findall(verilog_code)) >= 1:
                patterns.append("deep_control_datapath_chain")
        if not compile_ok:
            patterns.append("generic_compile_failure")
        if bad_ppa:
            patterns.append("generic_bad_ppa")
        return sorted(set(patterns))
