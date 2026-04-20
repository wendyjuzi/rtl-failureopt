from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .types import PPAPrediction, SOGFeatures


@dataclass
class SurrogateWeights:
    wns_bias: float = 0.35
    wns_depth_penalty: float = 0.08
    wns_mux_penalty: float = 0.02
    wns_reg_bonus: float = 0.015
    area_bias: float = 30.0
    area_op_coeff: float = 1.9
    area_reg_coeff: float = 1.2
    area_mux_coeff: float = 0.8
    power_bias: float = 2.0
    power_area_coeff: float = 0.02
    power_toggle_coeff: float = 0.04


class PPASurrogateModel:
    def __init__(self, weights: SurrogateWeights | None = None) -> None:
        self.weights = weights or SurrogateWeights()

    def predict(self, feat: SOGFeatures) -> PPAPrediction:
        w = self.weights
        wns = (
            w.wns_bias
            - w.wns_depth_penalty * feat.depth_hint
            - w.wns_mux_penalty * feat.mux_count
            + w.wns_reg_bonus * feat.reg_count
        )
        area = (
            w.area_bias
            + w.area_op_coeff * feat.op_count
            + w.area_reg_coeff * feat.reg_count
            + w.area_mux_coeff * feat.mux_count
        )
        power = w.power_bias + w.power_area_coeff * area + w.power_toggle_coeff * feat.fanout_hint
        return PPAPrediction(wns=wns, area=area, power=power)


@dataclass
class RTLTimerBackendConfig:
    backend: str = "heuristic"
    timing_model_path: str = ""
    area_model_path: str = ""
    power_model_path: str = ""


class RTLTimerSurrogateAdapter:
    def __init__(self, config: RTLTimerBackendConfig | None = None) -> None:
        self.config = config or RTLTimerBackendConfig()
        self.fallback = PPASurrogateModel()
        self._xgb = None
        self._timing_model = None
        self._area_model = None
        self._power_model = None
        if self.config.backend == "rtl_timer_xgb":
            self._load_xgb_models()

    def _load_xgb_models(self) -> None:
        try:
            import xgboost as xgb  # type: ignore
        except Exception:
            return
        self._xgb = xgb
        self._timing_model = self._load_model(self.config.timing_model_path)
        self._area_model = self._load_model(self.config.area_model_path)
        self._power_model = self._load_model(self.config.power_model_path)

    def _load_model(self, model_path: str):
        if not model_path:
            return None
        path = Path(model_path)
        if not path.exists() or self._xgb is None:
            return None
        try:
            booster = self._xgb.Booster()
            booster.load_model(str(path))
            return booster
        except Exception:
            return None

    @staticmethod
    def _feature_vector(feat: SOGFeatures) -> list[float]:
        return [
            float(feat.op_count),
            float(feat.mux_count),
            float(feat.reg_count),
            float(feat.depth_hint),
            float(feat.fanout_hint),
        ]

    def predict(self, feat: SOGFeatures) -> PPAPrediction:
        if self.config.backend != "rtl_timer_xgb" or self._xgb is None:
            return self._predict_rtl_timer_style(feat)

        vec = self._feature_vector(feat)
        dmat = self._xgb.DMatrix([vec])
        fallback = self.fallback.predict(feat)

        wns = fallback.wns
        area = fallback.area
        power = fallback.power
        if self._timing_model is not None:
            wns = float(self._timing_model.predict(dmat)[0])
        if self._area_model is not None:
            area = float(self._area_model.predict(dmat)[0])
        if self._power_model is not None:
            power = float(self._power_model.predict(dmat)[0])
        else:
            power = 0.08 * area + max(0.0, -wns) * 0.5 + 0.04 * feat.fanout_hint
        return PPAPrediction(wns=wns, area=area, power=power)

    def _predict_rtl_timer_style(self, feat: SOGFeatures) -> PPAPrediction:
        base = self.fallback.predict(feat)
        wns = base.wns - 0.02 * max(0, feat.depth_hint - 2) - 0.01 * feat.fanout_hint
        area = base.area + 0.6 * feat.mux_count + 0.3 * feat.reg_count
        power = 0.08 * area + max(0.0, -wns) * 0.5 + 0.04 * feat.fanout_hint
        return PPAPrediction(wns=wns, area=area, power=power)
