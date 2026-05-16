from __future__ import annotations

import os
from dataclasses import dataclass, field
from tempfile import NamedTemporaryFile
from typing import Dict, Iterable, List, Set


@dataclass(frozen=True)
class ASTFindings:
    parse_ok: bool
    patterns: Set[str] = field(default_factory=set)
    blocking_assignment_linenos: List[int] = field(default_factory=list)
    incomplete_if_linenos: List[int] = field(default_factory=list)
    duplicate_driver_linenos: List[int] = field(default_factory=list)
    deep_path_linenos: List[int] = field(default_factory=list)
    metrics: Dict[str, int] = field(default_factory=dict)
    error: str | None = None


class PyverilogASTAnalyzer:
    def __init__(self) -> None:
        self._parser_module = None
        self._verilog_parser = None
        self._parser_error: str | None = None
        self._parser_outputdir = os.path.join(
            os.getcwd(),
            ".masterrtl",
            "pyverilog_cache",
        )
        try:
            from pyverilog.vparser import parser as pyverilog_parser  # type: ignore

            self._parser_module = pyverilog_parser
            os.makedirs(self._parser_outputdir, exist_ok=True)
            if hasattr(pyverilog_parser, "VerilogParser"):
                # Reuse one parser instance to avoid rebuilding LALR tables per call.
                self._verilog_parser = pyverilog_parser.VerilogParser(
                    outputdir=self._parser_outputdir,
                    debug=False,
                )
        except Exception as exc:
            self._parser_error = str(exc)

    @property
    def available(self) -> bool:
        return self._parser_module is not None

    def analyze(self, verilog_code: str) -> ASTFindings:
        if not self.available:
            return ASTFindings(parse_ok=False, error=self._parser_error or "pyverilog not available")

        parsed = self._parse_code(verilog_code)
        if parsed is None:
            return ASTFindings(parse_ok=False, error="pyverilog parse failed")

        (
            root,
            parse_error,
        ) = parsed
        if root is None:
            return ASTFindings(parse_ok=False, error=parse_error)
        return self._extract_findings(root)

    def _parse_code(self, verilog_code: str):
        parser_mod = self._parser_module
        if parser_mod is None:
            return None
        if self._verilog_parser is not None:
            try:
                root = self._verilog_parser.parse(verilog_code)
                return root, None
            except Exception as exc:
                # Fast-fail on malformed candidates; avoid costly fallback parser rebuild.
                return None, str(exc)

        try:
            with NamedTemporaryFile("w", suffix=".v", encoding="utf-8", delete=False) as tmp:
                tmp.write(verilog_code)
                tmp.flush()
                temp_path = tmp.name
            root, _ = parser_mod.parse(
                [temp_path],
                outputdir=self._parser_outputdir,
                debug=False,
            )
            try:
                os.unlink(temp_path)
            except OSError:
                pass
            return root, None
        except Exception as exc:
            try:
                if "temp_path" in locals():
                    os.unlink(temp_path)
            except OSError:
                pass
            return None, str(exc)

    def _extract_findings(self, root) -> ASTFindings:
        blocking_lines: list[int] = []
        incomplete_if_lines: list[int] = []
        deep_lines: list[int] = []
        assign_target_lines: Dict[str, list[int]] = {}
        if_count = 0
        math_op_count = 0
        max_if_depth = 0

        def walk(node, in_clocked_always: bool, if_depth: int) -> None:
            nonlocal if_count, math_op_count, max_if_depth
            node_name = node.__class__.__name__
            lineno = int(getattr(node, "lineno", -1) or -1)

            current_clocked = in_clocked_always
            current_if_depth = if_depth
            if node_name == "Always":
                current_clocked = self._is_clocked_always(node)
            if node_name == "IfStatement":
                if_count += 1
                current_if_depth += 1
                max_if_depth = max(max_if_depth, current_if_depth)
                if getattr(node, "false_statement", None) is None and lineno > 0:
                    incomplete_if_lines.append(lineno)

            if node_name in {"Times", "Plus", "Minus", "Divide", "Mod"}:
                math_op_count += 1
                if lineno > 0:
                    deep_lines.append(lineno)

            if node_name == "BlockingSubstitution" and current_clocked and lineno > 0:
                blocking_lines.append(lineno)

            if node_name == "Assign":
                targets = self._extract_identifiers(getattr(node, "left", None))
                if lineno > 0:
                    for target in targets:
                        assign_target_lines.setdefault(target, []).append(lineno)

            for child in self._children(node):
                walk(child, current_clocked, current_if_depth)

        walk(root, False, 0)

        duplicate_lines: list[int] = []
        for _, lines in assign_target_lines.items():
            if len(lines) > 1:
                duplicate_lines.extend(lines[1:])

        patterns: set[str] = set()
        if blocking_lines:
            patterns.add("blocking_assignment_in_clocked")
        if duplicate_lines:
            patterns.add("multiple_drivers_same_signal")
        if incomplete_if_lines:
            patterns.add("incomplete_if_without_else")
        if max_if_depth >= 4 and math_op_count >= 1:
            patterns.add("deep_control_datapath_chain")

        return ASTFindings(
            parse_ok=True,
            patterns=patterns,
            blocking_assignment_linenos=sorted(set(blocking_lines)),
            incomplete_if_linenos=sorted(set(incomplete_if_lines)),
            duplicate_driver_linenos=sorted(set(duplicate_lines)),
            deep_path_linenos=sorted(set(deep_lines)),
            metrics={
                "if_count": if_count,
                "math_op_count": math_op_count,
                "max_if_depth": max_if_depth,
            },
        )

    @staticmethod
    def _children(node) -> Iterable:
        if node is None or not hasattr(node, "children"):
            return []
        out = []
        for child in node.children():
            if child is None:
                continue
            if isinstance(child, (list, tuple)):
                out.extend([c for c in child if c is not None])
            else:
                out.append(child)
        return out

    @staticmethod
    def _is_clocked_always(always_node) -> bool:
        sens = getattr(always_node, "sens_list", None) or getattr(always_node, "senslist", None)
        if sens is None:
            return False
        sens_items = getattr(sens, "list", None) or []
        for item in sens_items:
            sens_type = getattr(item, "type", "")
            if sens_type in {"posedge", "negedge"}:
                return True
        return False

    def _extract_identifiers(self, node) -> list[str]:
        if node is None:
            return []
        names: list[str] = []

        def walk_ident(cur) -> None:
            if cur is None:
                return
            if cur.__class__.__name__ == "Identifier":
                name = getattr(cur, "name", "")
                if name:
                    names.append(name)
            for child in self._children(cur):
                walk_ident(child)

        walk_ident(node)
        return names
