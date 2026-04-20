from __future__ import annotations

import re
from dataclasses import dataclass

from .types import SOGFeatures


@dataclass(frozen=True)
class SimpleOperatorGraph:
    features: SOGFeatures


class VerilogToSOG:
    _re_always = re.compile(r"\balways\b", re.IGNORECASE)
    _re_assign = re.compile(r"\bassign\b", re.IGNORECASE)
    _re_if = re.compile(r"\bif\b", re.IGNORECASE)
    _re_case = re.compile(r"\bcase\b", re.IGNORECASE)
    _re_and = re.compile(r"&")
    _re_or = re.compile(r"\|")
    _re_xor = re.compile(r"\^")
    _re_add = re.compile(r"\+")
    _re_mul = re.compile(r"\*")
    _re_nonblock = re.compile(r"<=")
    _re_block = re.compile(r"(?<!<)=")
    _re_wire = re.compile(r"\bwire\b", re.IGNORECASE)
    _re_reg = re.compile(r"\breg\b", re.IGNORECASE)

    def compile(self, verilog_code: str) -> SimpleOperatorGraph:
        op_count = (
            len(self._re_assign.findall(verilog_code))
            + len(self._re_if.findall(verilog_code))
            + len(self._re_case.findall(verilog_code))
            + len(self._re_and.findall(verilog_code))
            + len(self._re_or.findall(verilog_code))
            + len(self._re_xor.findall(verilog_code))
            + len(self._re_add.findall(verilog_code))
            + len(self._re_mul.findall(verilog_code))
        )
        mux_count = len(self._re_if.findall(verilog_code)) + len(
            self._re_case.findall(verilog_code)
        )
        reg_count = len(self._re_reg.findall(verilog_code)) + len(
            self._re_nonblock.findall(verilog_code)
        )
        depth_hint = max(1, len(self._re_if.findall(verilog_code)) + len(self._re_mul.findall(verilog_code)))
        fanout_hint = max(1, len(self._re_wire.findall(verilog_code)) + len(self._re_block.findall(verilog_code)))
        features = SOGFeatures(
            op_count=op_count,
            mux_count=mux_count,
            reg_count=reg_count,
            depth_hint=depth_hint,
            fanout_hint=fanout_hint,
        )
        return SimpleOperatorGraph(features=features)
