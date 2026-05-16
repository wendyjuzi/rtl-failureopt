from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from .types import PPAPrediction


@dataclass
class YosysCalibrationConfig:
    enabled: bool = False
    sample_every: int = 50
    max_samples: int = 40
    yosys_bin: str = "yosys"
    working_dir: str = ".masterrtl/yosys_calibration"
    target_logic_levels: int = 35
    level_to_wns_scale: float = 0.02
    timeout_sec: int = 30


@dataclass(frozen=True)
class YosysObservation:
    ok: bool
    area_cells: float | None = None
    logic_levels: int | None = None
    wns_proxy: float | None = None
    error: str | None = None


@dataclass
class AffineOnlineCalibrator:
    x_vals: list[float] = field(default_factory=list)
    y_vals: list[float] = field(default_factory=list)
    slope: float = 1.0
    intercept: float = 0.0

    def add(self, x: float, y: float) -> None:
        self.x_vals.append(float(x))
        self.y_vals.append(float(y))
        if len(self.x_vals) < 2:
            self.slope = 1.0
            self.intercept = self.y_vals[0] - self.x_vals[0]
            return
        n = len(self.x_vals)
        mean_x = sum(self.x_vals) / n
        mean_y = sum(self.y_vals) / n
        denom = sum((value - mean_x) ** 2 for value in self.x_vals)
        if abs(denom) < 1e-12:
            self.slope = 1.0
            self.intercept = mean_y - mean_x
            return
        numer = sum(
            (xv - mean_x) * (yv - mean_y)
            for xv, yv in zip(self.x_vals, self.y_vals, strict=False)
        )
        self.slope = numer / denom
        self.intercept = mean_y - self.slope * mean_x

    def calibrate(self, x: float) -> float:
        return self.slope * float(x) + self.intercept

    @property
    def sample_count(self) -> int:
        return len(self.x_vals)


class YosysCalibrator:
    def __init__(self, config: YosysCalibrationConfig | None = None) -> None:
        self.config = config or YosysCalibrationConfig()
        self.area_cal = AffineOnlineCalibrator()
        self.wns_cal = AffineOnlineCalibrator()
        self._sample_count = 0
        self._available = shutil.which(self.config.yosys_bin) is not None
        Path(self.config.working_dir).mkdir(parents=True, exist_ok=True)

    def maybe_calibrate(
        self,
        verilog_code: str,
        predicted: PPAPrediction,
        eval_index: int,
    ) -> tuple[PPAPrediction, dict[str, float | str]]:
        info: dict[str, float | str] = {
            "yosys_enabled": 1.0 if self.config.enabled else 0.0,
            "yosys_available": 1.0 if self._available else 0.0,
            "yosys_sample_count": float(self._sample_count),
        }
        if not self.config.enabled or not self._available:
            return self._apply_calibration_only(predicted, info)
        if self._sample_count >= self.config.max_samples:
            return self._apply_calibration_only(predicted, info)
        if eval_index <= 0 or (eval_index % self.config.sample_every) != 0:
            return self._apply_calibration_only(predicted, info)

        obs = self._run_yosys_observation(verilog_code)
        if not obs.ok:
            if obs.error:
                info["yosys_error"] = obs.error
            return self._apply_calibration_only(predicted, info)

        self._sample_count += 1
        if obs.area_cells is not None:
            self.area_cal.add(predicted.area, obs.area_cells)
            info["yosys_observed_area"] = obs.area_cells
        if obs.wns_proxy is not None:
            self.wns_cal.add(predicted.wns, obs.wns_proxy)
            info["yosys_observed_wns"] = obs.wns_proxy
        if obs.logic_levels is not None:
            info["yosys_logic_levels"] = float(obs.logic_levels)
        info["yosys_sample_count"] = float(self._sample_count)
        info["yosys_sampled_now"] = 1.0
        return self._apply_calibration_only(predicted, info)

    def _apply_calibration_only(
        self, predicted: PPAPrediction, info: dict[str, float | str]
    ) -> tuple[PPAPrediction, dict[str, float | str]]:
        calibrated_area = self.area_cal.calibrate(predicted.area)
        calibrated_wns = self.wns_cal.calibrate(predicted.wns)
        calibrated = PPAPrediction(
            wns=calibrated_wns,
            area=max(1.0, calibrated_area),
            power=predicted.power,
        )
        info["area_cal_slope"] = self.area_cal.slope
        info["area_cal_intercept"] = self.area_cal.intercept
        info["area_cal_samples"] = float(self.area_cal.sample_count)
        info["wns_cal_slope"] = self.wns_cal.slope
        info["wns_cal_intercept"] = self.wns_cal.intercept
        info["wns_cal_samples"] = float(self.wns_cal.sample_count)
        return calibrated, info

    def _run_yosys_observation(self, verilog_code: str) -> YosysObservation:
        top_module = self._extract_top_module(verilog_code)
        timestamp = int(time.time() * 1000)
        work_dir = Path(self.config.working_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            suffix=f"_{timestamp}.v",
            delete=False,
            encoding="utf-8",
            dir=str(work_dir),
        ) as temp_v:
            temp_v.write(verilog_code)
            temp_path = Path(temp_v.name)

        try:
            cmd = [
                self.config.yosys_bin,
                "-q",
                "-p",
                self._build_yosys_script(temp_path, top_module),
            ]
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.config.timeout_sec,
                check=False,
            )
            output = (result.stdout or "") + "\n" + (result.stderr or "")
            if result.returncode != 0:
                return YosysObservation(ok=False, error="yosys_nonzero_return")

            area_cells = self._parse_area_cells(output)
            logic_levels = self._parse_logic_levels(output)
            wns_proxy = None
            if logic_levels is not None:
                wns_proxy = (
                    (self.config.target_logic_levels - logic_levels)
                    * self.config.level_to_wns_scale
                )
            if area_cells is None and logic_levels is None:
                return YosysObservation(ok=False, error="yosys_parse_failed")
            return YosysObservation(
                ok=True,
                area_cells=area_cells,
                logic_levels=logic_levels,
                wns_proxy=wns_proxy,
            )
        except subprocess.TimeoutExpired:
            return YosysObservation(ok=False, error="yosys_timeout")
        except Exception:
            return YosysObservation(ok=False, error="yosys_exception")
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _extract_top_module(verilog_code: str) -> str:
        match = re.search(r"\bmodule\s+([A-Za-z_]\w*)", verilog_code)
        return match.group(1) if match else "top"

    @staticmethod
    def _build_yosys_script(verilog_path: Path, top_module: str) -> str:
        normalized_path = str(verilog_path).replace("\\", "/")
        return (
            f"read_verilog \"{normalized_path}\"; "
            f"hierarchy -top {top_module}; "
            "proc; opt; fsm; opt; "
            "techmap; opt; "
            "abc -g AND,OR,XOR,NAND,NOR,NOT; "
            "stat"
        )

    @staticmethod
    def _parse_area_cells(output: str) -> float | None:
        match = re.search(r"Number of cells:\s+(\d+)", output)
        if match:
            return float(match.group(1))
        return None

    @staticmethod
    def _parse_logic_levels(output: str) -> int | None:
        patterns = [
            r"\blev\s*=\s*(\d+)\b",
            r"\blevels?\s*[:=]\s*(\d+)\b",
            r"ABC RESULTS:.*?lev\s*=\s*(\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, output, flags=re.IGNORECASE | re.DOTALL)
            if match:
                return int(match.group(1))
        return None
