"""
AeroTwin - Remaining Useful Life (RUL) Prediction Model (v2 - Leak-Free)
=======================================================================
Predicts remaining engine operating hours before overhaul/failure using ONLY
observable telemetry over a rolling window.

Key Changes in v2 (Anti-Leakage Refactoring):
--------------------------------------------
1. ZERO DATA LEAKAGE: Simulator's hidden `degradation` state is strictly isolated
   inside the simulator and used only for ground-truth RUL labeling.
   An assertion error is raised if 'degradation' appears in feature columns.
2. OBSERVABLE ROLLING FEATURES: Extracted over a 50-hour rolling window:
   - Temperature slope and delta vs. early-life baseline
   - Oil-pressure slope and delta vs. baseline
   - Vibration slope and delta vs. baseline
   - RPM instability (rolling standard deviation)
   - Fuel-flow change vs. baseline
   - Observable health_index (current, slope, and value from ~100 hours ago)
   - Observable wear_index (stress integral above vibration/temperature thresholds)
   - Operating hours
3. QUANTILE REGRESSION & CONFORMAL CALIBRATION:
   - 10th, 50th, and 90th percentile models trained via Gradient Boosting.
   - Conformal calibration applied on a held-out calibration set for ~80% coverage.
4. ENGINE-LEVEL DATA SPLIT: Train/calibration/test split strictly BY ENGINE.
5. MODEL VALIDITY & CONFIDENCE:
   - Validity check returning VALID / DEGRADED / INVALID (history length, sensor bounds,
     standardized Mahalanobis out-of-distribution distance).
   - Confidence level (High / Medium / Low) derived from interval width and validity.
6. DIAGNOSTIC MAIN EVIDENCE:
   - Directional ranking of leading physical deviations vs. early-life baseline.
7. STRUCTURED OUTPUT FORMAT:
   Estimated RUL: 220 hours
   Confidence interval: 185-260 hours
   Confidence: Medium
   Model validity: VALID
   Main evidence: increasing vibration and declining oil pressure
"""

import os
import sys
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


# ---------------------------------------------------------------------------
# 1. Zero Data Leakage Guardrail
# ---------------------------------------------------------------------------

def assert_no_degradation_leak(feature_names: Sequence[str]) -> None:
    """
    Ensures no hidden simulator degradation values exist in feature columns.
    Raises AssertionError if 'degradation' appears in any column name.
    """
    leaked = [col for col in feature_names if "degradation" in str(col).lower()]
    if leaked:
        raise AssertionError(
            f"DATA LEAKAGE ERROR: Features must NOT contain hidden simulator "
            f"'degradation' or derived variables! Leaked columns found: {leaked}"
        )


# ---------------------------------------------------------------------------
# 2. Physics & Sensor Constants (Rotax 914/915iS Class)
# ---------------------------------------------------------------------------

OBSERVABLE_SENSORS = [
    "cht_c",
    "egt_c",
    "oil_temp_c",
    "oil_press_bar",
    "vibration_g",
    "fuel_flow_lph",
    "rpm",
]

# Physical plausibility bounds (for validity checking)
SENSOR_BOUNDS: Dict[str, Tuple[float, float]] = {
    "cht_c": (-40.0, 300.0),          # deg C
    "egt_c": (50.0, 1050.0),          # deg C
    "oil_temp_c": (-40.0, 180.0),      # deg C
    "oil_press_bar": (0.0, 10.0),      # bar
    "vibration_g": (0.0, 15.0),        # g RMS
    "fuel_flow_lph": (0.0, 80.0),      # L/h
    "rpm": (0.0, 7200.0),              # RPM
}

# Nominal early-life healthy baseline reference (fallback if engine baseline unavailable)
DEFAULT_BASELINE_MEANS: Dict[str, float] = {
    "cht_c": 120.0,
    "egt_c": 700.0,
    "oil_temp_c": 85.0,
    "oil_press_bar": 4.2,
    "vibration_g": 0.9,
    "fuel_flow_lph": 18.0,
    "rpm": 4500.0,
}

DEFAULT_BASELINE_STDS: Dict[str, float] = {
    "cht_c": 4.0,
    "egt_c": 15.0,
    "oil_temp_c": 3.0,
    "oil_press_bar": 0.15,
    "vibration_g": 0.08,
    "fuel_flow_lph": 0.8,
    "rpm": 35.0,
}

# Clean feature columns used by the leak-free RUL model
CLEAN_FEATURE_COLS = [
    "temp_delta_vs_base",
    "temp_slope",
    "oil_press_delta_vs_base",
    "oil_press_slope",
    "vibration_delta_vs_base",
    "vibration_slope",
    "rpm_instability",
    "fuel_flow_change_vs_base",
    "health_index",
    "health_index_slope",
    "health_index_lag100h",
    "wear_index",
    "operating_hours",
]


# ---------------------------------------------------------------------------
# 3. Observable Health & Wear Index Calculations
# ---------------------------------------------------------------------------

def compute_observable_health_index(
    row_or_df: Union[Dict[str, float], pd.DataFrame],
    base_means: Optional[Dict[str, float]] = None,
    base_stds: Optional[Dict[str, float]] = None,
) -> Union[float, np.ndarray]:
    """
    Computes engine Health Index [0, 100] from sensors ONLY,
    using a weighted z-score deviation from early-life baseline.
    Does NOT use simulator degradation.
    """
    bm = base_means or DEFAULT_BASELINE_MEANS
    bs = base_stds or DEFAULT_BASELINE_STDS

    is_df = isinstance(row_or_df, pd.DataFrame)
    if is_df:
        df = row_or_df
        z_vib = np.maximum(0.0, (df.get("vibration_g", bm["vibration_g"]) - bm["vibration_g"]) / max(1e-3, bs["vibration_g"]))
        z_op  = np.maximum(0.0, (bm["oil_press_bar"] - df.get("oil_press_bar", bm["oil_press_bar"])) / max(1e-3, bs["oil_press_bar"]))
        z_cht = np.maximum(0.0, (df.get("cht_c", bm["cht_c"]) - bm["cht_c"]) / max(1e-3, bs["cht_c"]))
        z_ot  = np.maximum(0.0, (df.get("oil_temp_c", bm["oil_temp_c"]) - bm["oil_temp_c"]) / max(1e-3, bs["oil_temp_c"]))
        z_egt = np.maximum(0.0, (df.get("egt_c", bm["egt_c"]) - bm["egt_c"]) / max(1e-3, bs["egt_c"]))
        z_ff  = np.maximum(0.0, (df.get("fuel_flow_lph", bm["fuel_flow_lph"]) - bm["fuel_flow_lph"]) / max(1e-3, bs["fuel_flow_lph"]))
    else:
        d = row_or_df
        z_vib = max(0.0, (d.get("vibration_g", bm["vibration_g"]) - bm["vibration_g"]) / max(1e-3, bs["vibration_g"]))
        z_op  = max(0.0, (bm["oil_press_bar"] - d.get("oil_press_bar", bm["oil_press_bar"])) / max(1e-3, bs["oil_press_bar"]))
        z_cht = max(0.0, (d.get("cht_c", bm["cht_c"]) - bm["cht_c"]) / max(1e-3, bs["cht_c"]))
        z_ot  = max(0.0, (d.get("oil_temp_c", bm["oil_temp_c"]) - bm["oil_temp_c"]) / max(1e-3, bs["oil_temp_c"]))
        z_egt = max(0.0, (d.get("egt_c", bm["egt_c"]) - bm["egt_c"]) / max(1e-3, bs["egt_c"]))
        z_ff  = max(0.0, (d.get("fuel_flow_lph", bm["fuel_flow_lph"]) - bm["fuel_flow_lph"]) / max(1e-3, bs["fuel_flow_lph"]))

    # Weight physical severity: vibration and oil pressure are strong wear signals
    weighted_z = (
        0.30 * z_vib +
        0.25 * z_op +
        0.15 * z_cht +
        0.15 * z_ot +
        0.05 * z_egt +
        0.10 * z_ff
    )
    score = 100.0 - 15.0 * weighted_z
    return np.clip(score, 0.0, 100.0)


def compute_observable_wear_index(
    df_engine: pd.DataFrame,
    vib_threshold_g: float = 1.4,
    cht_threshold_c: float = 135.0,
    oil_temp_threshold_c: float = 95.0,
    oil_press_low_bar: float = 3.2,
) -> np.ndarray:
    """
    Computes an observable Wear Index [0, 100] strictly from telemetry history:
    Cumulative time/stress above vibration and temperature thresholds,
    and below oil pressure floor. Does NOT access hidden degradation.
    """
    dt_hours = df_engine["operating_hours"].diff().fillna(1.0).clip(lower=0.1, upper=5.0).values
    vib = df_engine.get("vibration_g", pd.Series(0.9, index=df_engine.index)).values
    cht = df_engine.get("cht_c", pd.Series(120.0, index=df_engine.index)).values
    ot  = df_engine.get("oil_temp_c", pd.Series(85.0, index=df_engine.index)).values
    op  = df_engine.get("oil_press_bar", pd.Series(4.2, index=df_engine.index)).values

    stress_vib = np.maximum(0.0, vib - vib_threshold_g) * 1.5
    stress_temp = (np.maximum(0.0, cht - cht_threshold_c) * 0.05 +
                   np.maximum(0.0, ot - oil_temp_threshold_c) * 0.05)
    stress_op = np.maximum(0.0, oil_press_low_bar - op) * 0.8

    incremental_stress = (stress_vib + stress_temp + stress_op) * dt_hours
    cum_wear = np.cumsum(incremental_stress) / 12.0
    return np.clip(cum_wear, 0.0, 100.0)


# ---------------------------------------------------------------------------
# 4. Rolling Window Feature Extraction (No Leakage)
# ---------------------------------------------------------------------------

def extract_engine_features(
    engine_df: pd.DataFrame,
    window_hours: float = 50.0,
    baseline_hours: float = 20.0,
) -> pd.DataFrame:
    """
    Builds RUL features ONLY from observable telemetry over a rolling window (50 hours):
      - temperature slope and delta vs. early-life baseline
      - oil-pressure slope and delta vs. baseline
      - vibration slope and delta vs. baseline
      - RPM instability (rolling standard deviation)
      - fuel-flow change vs. baseline
      - health_index: current value, slope, and value from ~100 hours ago
      - observable wear_index
      - operating hours

    Guarantees that `degradation` is NEVER passed into the returned feature set.
    """
    df = engine_df.sort_values("operating_hours").copy()

    # 1. Compute early-life baseline stats (first 20 operating hours)
    base_mask = df["operating_hours"] <= max(baseline_hours, df["operating_hours"].iloc[min(5, len(df) - 1)])
    base_data = df[base_mask]

    base_means: Dict[str, float] = {}
    base_stds: Dict[str, float] = {}
    for col in OBSERVABLE_SENSORS:
        if col in df.columns:
            base_means[col] = float(base_data[col].mean())
            base_stds[col] = float(max(1e-4, base_data[col].std()))
        else:
            base_means[col] = DEFAULT_BASELINE_MEANS[col]
            base_stds[col] = DEFAULT_BASELINE_STDS[col]

    # 2. Add observable health index and wear index series
    df["health_index"] = compute_observable_health_index(df, base_means, base_stds)
    df["wear_index"] = compute_observable_wear_index(df)

    # 3. Rolling window feature extraction
    times = df["operating_hours"].values
    n_rows = len(df)
    feature_rows: List[Dict[str, Any]] = []

    for i in range(n_rows):
        t_curr = float(times[i])
        t_start = max(0.0, t_curr - window_hours)
        win_mask = (times >= t_start) & (times <= t_curr)
        win_df = df.iloc[win_mask]

        # Time variance for slope estimation
        w_t = win_df["operating_hours"].values
        dt = w_t - w_t.mean()
        var_t = float(np.sum(dt ** 2))

        def _calc_slope(y_vals: np.ndarray) -> float:
            if len(y_vals) < 2 or var_t < 1e-6:
                return 0.0
            return float(np.sum(dt * (y_vals - y_vals.mean())) / var_t)

        # Temperature (CHT) slope and delta vs baseline
        cht_mean = float(win_df["cht_c"].mean()) if "cht_c" in win_df else base_means["cht_c"]
        temp_delta = cht_mean - base_means["cht_c"]
        temp_slope = _calc_slope(win_df["cht_c"].values) if "cht_c" in win_df else 0.0

        # Oil pressure slope and delta vs baseline
        op_mean = float(win_df["oil_press_bar"].mean()) if "oil_press_bar" in win_df else base_means["oil_press_bar"]
        op_delta = op_mean - base_means["oil_press_bar"]
        op_slope = _calc_slope(win_df["oil_press_bar"].values) if "oil_press_bar" in win_df else 0.0

        # Vibration slope and delta vs baseline
        vib_mean = float(win_df["vibration_g"].mean()) if "vibration_g" in win_df else base_means["vibration_g"]
        vib_delta = vib_mean - base_means["vibration_g"]
        vib_slope = _calc_slope(win_df["vibration_g"].values) if "vibration_g" in win_df else 0.0

        # RPM instability (rolling standard deviation)
        if "rpm" in win_df and len(win_df) > 1:
            rpm_instab = float(win_df["rpm"].std())
        else:
            rpm_instab = float(base_stds.get("rpm", 25.0))

        # Fuel-flow change vs baseline
        ff_mean = float(win_df["fuel_flow_lph"].mean()) if "fuel_flow_lph" in win_df else base_means["fuel_flow_lph"]
        ff_delta = ff_mean - base_means["fuel_flow_lph"]

        # Health index: current value, slope, and value from ~100 hours ago
        hi_curr = float(df["health_index"].iloc[i])
        hi_slope = _calc_slope(win_df["health_index"].values)

        t_100ago = t_curr - 100.0
        if t_100ago <= 0:
            hi_lag100 = 100.0
        else:
            idx_100 = int((np.abs(times - t_100ago)).argmin())
            hi_lag100 = float(df["health_index"].iloc[idx_100])

        wear_idx = float(df["wear_index"].iloc[i])

        row_dict = {
            "engine_id": df["engine_id"].iloc[i] if "engine_id" in df else "ENG_001",
            "operating_hours": t_curr,
            "temp_delta_vs_base": temp_delta,
            "temp_slope": temp_slope,
            "oil_press_delta_vs_base": op_delta,
            "oil_press_slope": op_slope,
            "vibration_delta_vs_base": vib_delta,
            "vibration_slope": vib_slope,
            "rpm_instability": rpm_instab,
            "fuel_flow_change_vs_base": ff_delta,
            "health_index": hi_curr,
            "health_index_slope": hi_slope,
            "health_index_lag100h": hi_lag100,
            "wear_index": wear_idx,
        }

        # Include ground truth label if present (target only, NOT a feature!)
        if "rul_hours" in df.columns:
            row_dict["rul_hours"] = float(df["rul_hours"].iloc[i])

        feature_rows.append(row_dict)

    res_df = pd.DataFrame(feature_rows)

    # STRICT ASSERTION: Feature set must have zero leakage
    feature_only_cols = [c for c in res_df.columns if c not in ("engine_id", "rul_hours")]
    assert_no_degradation_leak(feature_only_cols)

    return res_df


# ---------------------------------------------------------------------------
# 5. Prediction Result Representation
# ---------------------------------------------------------------------------

@dataclass
class RULPredictionResult:
    """
    Structured RUL prediction output conforming to Requirement 9:
      Estimated RUL: 220 hours
      Confidence interval: 185-260 hours
      Confidence: Medium
      Model validity: VALID
      Main evidence: increasing vibration and declining oil pressure
    """
    estimated_rul: float
    lower_bound: float
    upper_bound: float
    confidence: str
    validity: str
    validity_reason: str
    main_evidence: str
    mahalanobis_dist: float
    operating_hours: float

    def __str__(self) -> str:
        est_int = int(round(self.estimated_rul))
        lo_int = int(round(self.lower_bound))
        hi_int = int(round(self.upper_bound))
        return (
            f"Estimated RUL: {est_int} hours\n"
            f"Confidence interval: {lo_int}-{hi_int} hours\n"
            f"Confidence: {self.confidence}\n"
            f"Model validity: {self.validity}\n"
            f"Main evidence: {self.main_evidence}"
        )

    def __getitem__(self, idx: int) -> float:
        # Backwards compatibility with legacy code calling predict(X)[0]
        if idx == 0:
            return float(self.estimated_rul)
        raise IndexError(f"Index {idx} out of range for RULPredictionResult")

    def __float__(self) -> float:
        return float(self.estimated_rul)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "estimated_rul": round(self.estimated_rul, 1),
            "lower_bound": round(self.lower_bound, 1),
            "upper_bound": round(self.upper_bound, 1),
            "confidence": self.confidence,
            "validity": self.validity,
            "validity_reason": self.validity_reason,
            "main_evidence": self.main_evidence,
            "mahalanobis_dist": round(self.mahalanobis_dist, 2),
            "operating_hours": round(self.operating_hours, 1),
            "formatted": str(self),
        }


# ---------------------------------------------------------------------------
# 6. Leak-Free RULPredictor with Conformal Quantiles
# ---------------------------------------------------------------------------

class RULPredictor:
    """
    Quantile regression RUL Predictor with Conformal Calibration
    and Model Validity Guardrails.

    - Models: Gradient Boosting Regressors for 10th, 50th, 90th percentiles
    - Conformal Calibration: Held-out calibration set guarantees ~80% coverage
    - Validity: Physical bounds, operational history length, standardized Mahalanobis OOD
    - Evidence: Physical directional attribution
    """

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        random_state: int = 42,
    ):
        self.feature_cols = list(CLEAN_FEATURE_COLS)
        self.target_col = "rul_hours"

        self.q10_model = GradientBoostingRegressor(
            loss="quantile", alpha=0.10,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
        )
        self.q50_model = GradientBoostingRegressor(
            loss="quantile", alpha=0.50,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
        )
        self.q90_model = GradientBoostingRegressor(
            loss="quantile", alpha=0.90,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
        )

        # Conformal calibration adjustment factor Q_conf
        self.conformal_q: float = 0.0
        self.target_coverage: float = 0.80

        # Standardized Mahalanobis Out-Of-Distribution (OOD) detector state
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.feature_inv_corr: Optional[np.ndarray] = None
        self.d95_threshold: float = 4.8
        self.d99_threshold: float = 5.5

        # Minimum history thresholds
        self.min_history_valid_hours: float = 25.0
        self.min_history_degraded_hours: float = 5.0

    def fit(
        self,
        train_df: pd.DataFrame,
        cal_df: Optional[pd.DataFrame] = None,
        feature_cols: Optional[List[str]] = None,
        target_col: str = "rul_hours",
    ) -> "RULPredictor":
        """
        Fits 10th, 50th, 90th quantile models and applies conformal calibration
        on the held-out calibration set.
        """
        cols = feature_cols or self.feature_cols
        # Guardrail check
        assert_no_degradation_leak(cols)
        self.feature_cols = list(cols)
        self.target_col = target_col

        X_train = train_df[self.feature_cols].values
        y_train = train_df[self.target_col].values

        # 1. Fit quantile models
        self.q10_model.fit(X_train, y_train)
        self.q50_model.fit(X_train, y_train)
        self.q90_model.fit(X_train, y_train)

        # 2. Conformal Calibration on held-out calibration set
        if cal_df is not None and len(cal_df) > 0:
            X_cal = cal_df[self.feature_cols].values
            y_cal = cal_df[self.target_col].values

            q10_cal = self.q10_model.predict(X_cal)
            q90_cal = self.q90_model.predict(X_cal)

            # CQR non-conformity score: distance outside the raw [q10, q90] interval
            scores = np.maximum(q10_cal - y_cal, y_cal - q90_cal)
            n_cal = len(scores)
            p_level = min(1.0, float(np.ceil((n_cal + 1) * self.target_coverage) / n_cal))
            self.conformal_q = float(np.quantile(scores, p_level, method="higher"))
        else:
            self.conformal_q = 0.0

        # 3. Fit Standardized Mahalanobis OOD Detector on training features
        self.feature_mean = np.mean(X_train, axis=0)
        self.feature_std = np.std(X_train, axis=0) + 1e-5

        # Standardized correlation matrix
        Z_train = (X_train - self.feature_mean) / self.feature_std
        R = np.cov(Z_train, rowvar=False) + np.eye(len(self.feature_cols)) * 1e-3
        self.feature_inv_corr = np.linalg.pinv(R)

        train_dists = np.sqrt(np.sum((Z_train @ self.feature_inv_corr) * Z_train, axis=1))
        self.d95_threshold = float(np.percentile(train_dists, 95))
        self.d99_threshold = float(np.percentile(train_dists, 99.5))

        return self

    def _compute_mahalanobis(self, x_vec: np.ndarray) -> float:
        """Compute standardized Mahalanobis distance from training feature distribution."""
        if (
            self.feature_mean is None or
            self.feature_std is None or
            self.feature_inv_corr is None
        ):
            return 1.0
        z = (x_vec - self.feature_mean) / self.feature_std
        d2 = float((z @ self.feature_inv_corr) @ z.T)
        return float(np.sqrt(max(0.0, d2)))

    def check_model_validity(
        self,
        features_dict: Dict[str, float],
        raw_sensors: Optional[Dict[str, float]] = None,
        operating_hours: Optional[float] = None,
    ) -> Tuple[str, str, float]:
        """
        Validates whether current engine state is fit for RUL inference:
        Checks:
          1. Sensor plausibility bounds (missing or out-of-range)
          2. Minimum operational history length
          3. Mahalanobis distance from nominal training distribution
        Returns:
          (status: 'VALID' | 'DEGRADED' | 'INVALID', reason: str, d_m: float)
        """
        # 1. Missing or out-of-range sensor checks
        if raw_sensors:
            for s_name, (lo, hi) in SENSOR_BOUNDS.items():
                if s_name in raw_sensors:
                    val = raw_sensors[s_name]
                    if val is None or np.isnan(val) or np.isinf(val):
                        return "INVALID", f"sensor '{s_name}' is missing or NaN", 99.0
                    if not (lo <= val <= hi):
                        return "INVALID", f"sensor '{s_name}'={val:.1f} physically out of range [{lo}, {hi}]", 99.0

        # Check feature values themselves for NaN
        for k, v in features_dict.items():
            if v is None or np.isnan(v) or np.isinf(v):
                return "INVALID", f"feature '{k}' contains invalid/NaN value", 99.0

        # 2. History length checks
        hours = operating_hours if operating_hours is not None else features_dict.get("operating_hours", 50.0)
        if hours < self.min_history_degraded_hours:
            return "INVALID", f"insufficient operational history ({hours:.1f}h < {self.min_history_degraded_hours}h)", 0.0

        # 3. Standardized Mahalanobis distance OOD check
        x_vec = np.array([features_dict.get(col, 0.0) for col in self.feature_cols], dtype=float)
        d_m = self._compute_mahalanobis(x_vec)

        if d_m > self.d99_threshold:
            return "INVALID", f"severe out-of-distribution anomaly (Mahalanobis D={d_m:.1f} > {self.d99_threshold:.1f})", d_m

        if hours < self.min_history_valid_hours:
            return "DEGRADED", f"limited operational history ({hours:.1f}h < {self.min_history_valid_hours}h); early-life variance", d_m

        if d_m > self.d95_threshold:
            return "DEGRADED", f"mild out-of-distribution feature distance (Mahalanobis D={d_m:.1f} > {self.d95_threshold:.1f})", d_m

        return "VALID", "nominal operating history and feature distribution", d_m

    def compute_confidence(self, rel_width: float, validity: str) -> str:
        """Derives Confidence level (High/Medium/Low) from interval width and validity."""
        if validity == "INVALID":
            return "Low"
        if validity == "DEGRADED":
            return "Medium" if rel_width <= 0.45 else "Low"
        # For VALID status:
        if rel_width <= 0.35:
            return "High"
        elif rel_width <= 0.70:
            return "Medium"
        return "Low"

    def generate_main_evidence(self, features_dict: Dict[str, float]) -> str:
        """
        Ranks which observable features deviate most from baseline,
        stating physical direction (e.g. 'increasing vibration and declining oil pressure').
        """
        deviations: List[Tuple[float, str]] = []

        # 1. Vibration
        vib_delta = features_dict.get("vibration_delta_vs_base", 0.0)
        if vib_delta > 0.12:
            z = vib_delta / 0.08
            deviations.append((z, "increasing vibration"))
        elif vib_delta < -0.15:
            deviations.append((abs(vib_delta) / 0.08, "reduced vibration"))

        # 2. Oil pressure (drop is the classic wear indicator)
        op_delta = features_dict.get("oil_press_delta_vs_base", 0.0)
        if op_delta < -0.15:
            z = abs(op_delta) / 0.12
            deviations.append((z, "declining oil pressure"))
        elif op_delta > 0.3:
            deviations.append((op_delta / 0.15, "elevated oil pressure"))

        # 3. Temperature (CHT)
        temp_delta = features_dict.get("temp_delta_vs_base", 0.0)
        if temp_delta > 3.0:
            z = temp_delta / 3.0
            deviations.append((z, "rising cylinder head temperature"))

        # 4. RPM instability
        rpm_instab = features_dict.get("rpm_instability", 20.0)
        if rpm_instab > 28.0:
            z = (rpm_instab - 20.0) / 10.0
            deviations.append((z, "increasing RPM instability"))

        # 5. Fuel flow
        ff_delta = features_dict.get("fuel_flow_change_vs_base", 0.0)
        if ff_delta > 0.6:
            z = ff_delta / 0.6
            deviations.append((z, "elevated fuel flow"))

        # 6. Health index
        hi = features_dict.get("health_index", 100.0)
        if hi < 75.0:
            z = (100.0 - hi) / 15.0
            deviations.append((z, "declining health index"))

        # 7. Wear index
        wear = features_dict.get("wear_index", 0.0)
        if wear > 20.0:
            z = wear / 15.0
            deviations.append((z, "accumulated stress wear"))

        deviations.sort(key=lambda item: item[0], reverse=True)

        if not deviations:
            return "all monitored parameters near early-life baseline"

        top_phrases = [item[1] for item in deviations[:2]]
        if len(top_phrases) == 1:
            return top_phrases[0]
        return f"{top_phrases[0]} and {top_phrases[1]}"

    def predict_single(
        self,
        features_or_sample: Union[Dict[str, float], pd.DataFrame, pd.Series],
        raw_sensors: Optional[Dict[str, float]] = None,
    ) -> RULPredictionResult:
        """
        Generates calibrated RUL prediction for a single operating point.
        Returns a rich RULPredictionResult with formatted string and properties.
        """
        if isinstance(features_or_sample, pd.DataFrame):
            f_dict = features_or_sample.iloc[0].to_dict()
        elif isinstance(features_or_sample, pd.Series):
            f_dict = features_or_sample.to_dict()
        else:
            f_dict = dict(features_or_sample)

        # Guardrail check
        assert_no_degradation_leak(f_dict.keys())

        # If raw tick/residual row passed (e.g. from backend), map to rolling features
        clean_dict = self._ensure_clean_features(f_dict)
        op_hours = clean_dict.get("operating_hours", 50.0)

        # 1. Check validity
        validity, reason, d_m = self.check_model_validity(
            clean_dict, raw_sensors=raw_sensors, operating_hours=op_hours
        )

        # 2. Extract feature vector and predict quantiles
        x_vec = np.array([[clean_dict.get(c, 0.0) for c in self.feature_cols]], dtype=float)
        raw_q10 = float(self.q10_model.predict(x_vec)[0])
        raw_q50 = float(self.q50_model.predict(x_vec)[0])
        raw_q90 = float(self.q90_model.predict(x_vec)[0])

        # 3. Conformal calibration
        cal_lo = max(0.0, raw_q10 - self.conformal_q)
        cal_hi = max(cal_lo + 1.0, raw_q90 + self.conformal_q)
        est = float(np.clip(raw_q50, cal_lo, cal_hi))

        # 4. Confidence level
        rel_width = (cal_hi - cal_lo) / max(est, 1.0)
        confidence = self.compute_confidence(rel_width, validity)

        # 5. Main evidence
        main_evidence = self.generate_main_evidence(clean_dict)

        return RULPredictionResult(
            estimated_rul=est,
            lower_bound=cal_lo,
            upper_bound=cal_hi,
            confidence=confidence,
            validity=validity,
            validity_reason=reason,
            main_evidence=main_evidence,
            mahalanobis_dist=d_m,
            operating_hours=op_hours,
        )

    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
    ) -> List[RULPredictionResult]:
        """
        Batch prediction over a DataFrame or 2D array.
        Returns a list of RULPredictionResult objects.
        Supports indexing `predict(X)[0]` and `float(predict(X)[0])`.
        """
        if isinstance(X, pd.DataFrame):
            assert_no_degradation_leak(X.columns)
            results = []
            for i in range(len(X)):
                results.append(self.predict_single(X.iloc[i]))
            return results
        else:
            # 2D numpy array
            results = []
            for i in range(len(X)):
                f_dict = dict(zip(self.feature_cols, X[i]))
                results.append(self.predict_single(f_dict))
            return results

    def _ensure_clean_features(self, f_dict: Dict[str, Any]) -> Dict[str, float]:
        """Maps raw tick/telemetry rows to the clean rolling feature schema if needed."""
        # If already clean features
        if "temp_delta_vs_base" in f_dict and "vibration_delta_vs_base" in f_dict:
            return {k: float(f_dict[k]) for k in self.feature_cols if k in f_dict}

        # Otherwise map from raw/residual sensors
        temp_delta = f_dict.get("resid_cht_c", f_dict.get("cht_c", 120.0) - 120.0)
        op_delta   = f_dict.get("resid_oil_press_bar", f_dict.get("oil_press_bar", 4.2) - 4.2)
        vib_delta  = f_dict.get("resid_vibration_g", f_dict.get("vibration_g", 0.9) - 0.9)
        ff_delta   = f_dict.get("resid_fuel_flow_lph", f_dict.get("fuel_flow_lph", 18.0) - 18.0)
        rpm_instab = float(f_dict.get("rpm_instability", 22.0))
        op_hours   = float(f_dict.get("operating_hours", f_dict.get("t_s", 3600.0) / 3600.0))

        hi = compute_observable_health_index(f_dict)
        wear = float(f_dict.get("wear_index", max(0.0, vib_delta * 10.0)))

        return {
            "temp_delta_vs_base": float(temp_delta),
            "temp_slope": float(f_dict.get("temp_slope", 0.0)),
            "oil_press_delta_vs_base": float(op_delta),
            "oil_press_slope": float(f_dict.get("oil_press_slope", 0.0)),
            "vibration_delta_vs_base": float(vib_delta),
            "vibration_slope": float(f_dict.get("vibration_slope", 0.0)),
            "rpm_instability": rpm_instab,
            "fuel_flow_change_vs_base": float(ff_delta),
            "health_index": float(hi),
            "health_index_slope": float(f_dict.get("health_index_slope", 0.0)),
            "health_index_lag100h": float(f_dict.get("health_index_lag100h", 100.0)),
            "wear_index": wear,
            "operating_hours": op_hours,
        }

    def save(self, path: str = "models/artifacts/rul_predictor.joblib") -> None:
        """Persists trained model and calibration parameters safely."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {
            "q10_model": self.q10_model,
            "q50_model": self.q50_model,
            "q90_model": self.q90_model,
            "conformal_q": self.conformal_q,
            "target_coverage": self.target_coverage,
            "feature_cols": self.feature_cols,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "feature_inv_corr": self.feature_inv_corr,
            "d95_threshold": self.d95_threshold,
            "d99_threshold": self.d99_threshold,
            "min_history_valid_hours": self.min_history_valid_hours,
            "min_history_degraded_hours": self.min_history_degraded_hours,
        }
        joblib.dump(state, path)

    @classmethod
    def load(cls, path: str = "models/artifacts/rul_predictor.joblib") -> "RULPredictor":
        """Loads serialized model bundle safely across modules."""
        state = joblib.load(path)
        obj = cls()
        if isinstance(state, dict) and "q50_model" in state:
            obj.q10_model = state["q10_model"]
            obj.q50_model = state["q50_model"]
            obj.q90_model = state["q90_model"]
            obj.conformal_q = state.get("conformal_q", 0.0)
            obj.target_coverage = state.get("target_coverage", 0.80)
            obj.feature_cols = state.get("feature_cols", CLEAN_FEATURE_COLS)
            obj.feature_mean = state.get("feature_mean")
            obj.feature_std = state.get("feature_std")
            obj.feature_inv_corr = state.get("feature_inv_corr")
            obj.d95_threshold = state.get("d95_threshold", 4.8)
            obj.d99_threshold = state.get("d99_threshold", 5.5)
            obj.min_history_valid_hours = state.get("min_history_valid_hours", 25.0)
            obj.min_history_degraded_hours = state.get("min_history_degraded_hours", 5.0)
        else:
            # Direct instance fallback
            return state
        return obj


# ---------------------------------------------------------------------------
# 7. Simulator & Fleet Lifespan Generation (Ground Truth Isolation)
# ---------------------------------------------------------------------------

def simulate_engine_fleet(
    n_engines: int = 35,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulates operational lifetimes of Rotax 914/915-class aero engines.
    
    IMPORTANT: `degradation` is computed strictly inside the simulator to
    produce physical sensor responses and ground-truth `rul_hours`.
    It is kept isolated and NEVER used as an input feature for the RUL model.
    """
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    for eng_idx in range(n_engines):
        eng_id = f"ENG_{eng_idx + 1:03d}"
        # Lifespan: overhaul or failure occurs between 250 and 420 flight hours
        t_fail = float(rng.uniform(260.0, 420.0))
        # Telemetry logged at regular intervals
        sample_hours = np.arange(1.0, t_fail, 2.0)

        # Baseline individual engine variations (tolerance differences)
        b_cht = float(rng.normal(120.0, 2.5))
        b_egt = float(rng.normal(700.0, 10.0))
        b_ot  = float(rng.normal(85.0, 2.0))
        b_op  = float(rng.normal(4.2, 0.08))
        b_vib = float(rng.normal(0.9, 0.04))
        b_ff  = float(rng.normal(18.0, 0.4))
        b_rpm = float(rng.normal(4500.0, 20.0))

        # Nonlinear wear trajectory parameter
        wear_exponent = float(rng.uniform(1.6, 2.1))

        for hr in sample_hours:
            life_frac = hr / t_fail
            # Simulator's internal degradation (0.0 -> 1.0 at failure)
            sim_degradation = min(1.0, life_frac ** wear_exponent)
            ground_truth_rul = max(0.0, t_fail - hr)

            # Physics-based observable sensor telemetry responses:
            # 1. Thermal: CHT & EGT rise as piston ring seal and cooling degrade
            cht = b_cht + sim_degradation * 28.0 + rng.normal(0, 1.2)
            egt = b_egt + sim_degradation * 42.0 + rng.normal(0, 3.0)
            oil_temp = b_ot + sim_degradation * 22.0 + rng.normal(0, 1.0)

            # 2. Lubrication: Oil pressure drops as bearing clearance increases
            oil_press = b_op - sim_degradation * 1.5 + rng.normal(0, 0.04)

            # 3. Mechanical: Vibration increases exponentially with bearing wear
            vib = b_vib + (sim_degradation ** 1.4) * 1.9 + rng.normal(0, 0.03)

            # 4. Combustion: Fuel flow increases with loss of thermal efficiency
            fuel_flow = b_ff + sim_degradation * 3.8 + rng.normal(0, 0.2)

            # 5. Speed instability: Micro-misfires and governor slop increase RPM jitter
            rpm_noise = 15.0 + (sim_degradation ** 2) * 45.0
            rpm = b_rpm + rng.normal(0, rpm_noise)

            records.append({
                "engine_id": eng_id,
                "operating_hours": hr,
                "cht_c": cht,
                "egt_c": egt,
                "oil_temp_c": oil_temp,
                "oil_press_bar": oil_press,
                "vibration_g": vib,
                "fuel_flow_lph": fuel_flow,
                "rpm": rpm,
                # Simulator internal truth (USED ONLY FOR RUL LABEL AND LEAK COMPARISON TEST)
                "degradation": sim_degradation,
                "rul_hours": ground_truth_rul,
            })

    return pd.DataFrame(records)


def split_by_engine(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    test_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset strictly BY ENGINE, never by row.
    Guarantees no engine's operational data leaks across splits.
    """
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)

    n_total = len(engine_ids)
    n_train = max(1, int(round(n_total * train_frac)))
    n_cal = max(1, int(round(n_total * cal_frac)))

    train_engines = engine_ids[:n_train]
    cal_engines = engine_ids[n_train:n_train + n_cal]
    test_engines = engine_ids[n_train + n_cal:]

    train_df = df[df["engine_id"].isin(train_engines)].copy()
    cal_df = df[df["engine_id"].isin(cal_engines)].copy()
    test_df = df[df["engine_id"].isin(test_engines)].copy()

    return train_df, cal_df, test_df


# ---------------------------------------------------------------------------
# 8. Evaluation & Comparison: Leaky vs. Leak-Free (Requirement 10)
# ---------------------------------------------------------------------------

def evaluate_models_comparison(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Compares:
      1. Leaky Model (trained with simulator's hidden degradation state)
      2. Refactored Leak-Free Model (trained ONLY on observable telemetry)
    Evaluates on unseen test engines and demonstrates that the leak is eliminated.
    """
    # 1. Train Leaky Baseline (using hidden degradation)
    leaky_features = [
        "vibration_delta_vs_base",
        "oil_press_delta_vs_base",
        "temp_delta_vs_base",
        "degradation",  # <--- THE CHEAT / LEAK
    ]
    leaky_model = GradientBoostingRegressor(
        n_estimators=120, max_depth=4, learning_rate=0.05, random_state=42
    )
    leaky_model.fit(train_df[leaky_features], train_df["rul_hours"])
    leaky_preds = leaky_model.predict(test_df[leaky_features])
    leaky_mae = float(mean_absolute_error(test_df["rul_hours"], leaky_preds))

    # 2. Train Leak-Free Refactored Model (Observable Features Only)
    clean_predictor = RULPredictor()
    clean_predictor.fit(train_df, cal_df=cal_df, feature_cols=CLEAN_FEATURE_COLS)

    test_preds = clean_predictor.predict(test_df[CLEAN_FEATURE_COLS])
    clean_estimates = np.array([res.estimated_rul for res in test_preds])
    clean_lowers = np.array([res.lower_bound for res in test_preds])
    clean_uppers = np.array([res.upper_bound for res in test_preds])

    clean_mae = float(mean_absolute_error(test_df["rul_hours"], clean_estimates))
    covered = (test_df["rul_hours"].values >= clean_lowers) & (test_df["rul_hours"].values <= clean_uppers)
    coverage = float(np.mean(covered))
    avg_width = float(np.mean(clean_uppers - clean_lowers))

    print("\n" + "=" * 78)
    print("RUL MODEL EVALUATION ON UNSEEN TEST ENGINES (Split Strictly by Engine)")
    print("=" * 78)
    print(f"{'Metric':<35} | {'Leaky Model (Old)':<20} | {'Leak-Free Model (v2)':<20}")
    print("-" * 78)
    print(f"{'Input Features':<35} | {'Telemetry + degradation':<20} | {'Observable Telemetry Only':<20}")
    print(f"{'Test Engines Evaluated':<35} | {len(test_df['engine_id'].unique()):<20} | {len(test_df['engine_id'].unique()):<20}")
    print(f"{'Test Sample Count':<35} | {len(test_df):<20} | {len(test_df):<20}")
    print(f"{'Mean Absolute Error (MAE)':<35} | {leaky_mae:.2f} hours{'':<10} | {clean_mae:.2f} hours{'':<10}")
    print(f"{'80% Conformal Interval Coverage':<35} | {'N/A (point estimate)':<20} | {coverage:.1%}{'':<14}")
    print(f"{'Average Interval Width':<35} | {'N/A':<20} | {avg_width:.1f} hours{'':<10}")
    print("=" * 78)
    print("\nInterpretation:")
    print(" • The old Leaky Model had artificially optimistic error because it cheated by reading")
    print("   the simulator's internal `degradation` variable — impossible on a physical engine.")
    print(" • The refactored Leak-Free Model produces an honest, realistic error based strictly")
    print(f"   on observable sensors, with calibrated ~{coverage:.1%} coverage on unseen test engines.")
    print("=" * 78 + "\n")

    return {
        "leaky_mae": leaky_mae,
        "clean_mae": clean_mae,
        "coverage": coverage,
        "avg_width": avg_width,
        "clean_predictor": clean_predictor,
    }


# ---------------------------------------------------------------------------
# 9. Main Demo Execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 78)
    print("AeroTwin Leak-Free RUL Pipeline — Demo & Benchmark")
    print("=" * 78)

    # 1. Simulate multi-engine fleet with isolated degradation in simulator
    print("\n[1/5] Simulating fleet of 35 aero engines across full operating lifespans...")
    raw_fleet_df = simulate_engine_fleet(n_engines=35, seed=42)
    print(f"      Generated {len(raw_fleet_df)} telemetry snapshots across 35 engines.")

    # 2. Extract observable rolling features per engine (Zero Leakage)
    print("\n[2/5] Extracting 50-hour rolling window features (observable sensors only)...")
    feature_dfs = []
    for eng_id, g in raw_fleet_df.groupby("engine_id"):
        feat_df = extract_engine_features(g, window_hours=50.0, baseline_hours=20.0)
        # Preserve ground truth degradation only for comparison demo
        feat_df["degradation"] = g.sort_values("operating_hours")["degradation"].values
        feature_dfs.append(feat_df)
    full_df = pd.concat(feature_dfs, ignore_index=True)
    print(f"      Extracted {len(full_df)} clean feature rows.")

    # 3. Split strictly BY ENGINE (60% Train, 20% Cal, 20% Test)
    print("\n[3/5] Splitting dataset BY ENGINE (21 train, 7 calibration, 7 test)...")
    train_df, cal_df, test_df = split_by_engine(full_df, train_frac=0.60, cal_frac=0.20, test_frac=0.20, seed=42)
    print(f"      Train engines: {sorted(train_df['engine_id'].unique())[:4]} ... ({len(train_df)} rows)")
    print(f"      Cal engines:   {sorted(cal_df['engine_id'].unique())[:4]} ... ({len(cal_df)} rows)")
    print(f"      Test engines:  {sorted(test_df['engine_id'].unique())[:4]} ... ({len(test_df)} rows)")

    # 4. Evaluate and compare leaky vs. clean
    print("\n[4/5] Training models and evaluating on held-out test engines...")
    eval_results = evaluate_models_comparison(train_df, cal_df, test_df)
    clean_predictor = eval_results["clean_predictor"]

    # 5. Persist artifact safely
    artifacts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)
    artifact_path = os.path.join(artifacts_dir, "rul_predictor.joblib")
    clean_predictor.save(artifact_path)
    print(f"[5/5] Saved clean RUL model to: {artifact_path}")

    # 6. Showcase required prediction output formats
    print("\n" + "=" * 78)
    print("DEMO: RUL PREDICTION FORMAT (Requirement 9)")
    print("=" * 78)

    # Case A: Nominal early/mid-life engine
    print("\n--- Example A: Healthy Engine at 80 Operating Hours ---")
    sample_healthy = {
        "operating_hours": 80.0,
        "temp_delta_vs_base": 0.5,
        "temp_slope": 0.01,
        "oil_press_delta_vs_base": -0.05,
        "oil_press_slope": -0.001,
        "vibration_delta_vs_base": 0.02,
        "vibration_slope": 0.0005,
        "rpm_instability": 16.5,
        "fuel_flow_change_vs_base": 0.1,
        "health_index": 96.0,
        "health_index_slope": -0.02,
        "health_index_lag100h": 100.0,
        "wear_index": 2.5,
    }
    res_a = clean_predictor.predict_single(sample_healthy)
    print(res_a)

    # Case B: Engine with advanced wear (increasing vibration and declining oil pressure)
    print("\n--- Example B: Engine Showing Structural & Lubrication Wear ---")
    worn_matches = test_df[
        (test_df["vibration_delta_vs_base"] > 0.15) &
        (test_df["oil_press_delta_vs_base"] < -0.20) &
        (test_df["operating_hours"] > 150.0)
    ]
    if len(worn_matches) > 0:
        sample_worn = worn_matches.iloc[len(worn_matches) // 2].to_dict()
    else:
        sample_worn = test_df.iloc[-1].to_dict()

    # Filter out ground-truth target / simulation labels so features are clean
    clean_sample_worn = {k: v for k, v in sample_worn.items() if k not in ("degradation", "rul_hours")}

    res_b = clean_predictor.predict_single(clean_sample_worn)
    print(res_b)

    # Case C: Model validity check trigger (severe sensor out-of-range & OOD anomaly)
    print("\n--- Example C: Corrupted/Out-of-Range Sensor (Validity Trigger) ---")
    sample_invalid = dict(clean_sample_worn)
    raw_faulty_sensors = {"oil_press_bar": -9.9, "cht_c": 550.0} # physically impossible
    res_c = clean_predictor.predict_single(sample_invalid, raw_sensors=raw_faulty_sensors)
    print(res_c)
    print(f"(Validity Reason: {res_c.validity_reason})")

    # Case D: Verify Anti-Leak Assertion
    print("\n--- Example D: Verify Zero-Leakage Assertion ---")
    try:
        leaky_features = dict(sample_worn)
        leaky_features["degradation"] = 0.55  # Attempt to pass forbidden degradation
        clean_predictor.predict_single(leaky_features)
        print("FAIL: Leaked degradation was not caught!")
    except AssertionError as e:
        print(f"PASS: Assertion successfully caught data leak -> {e}")

    print("\n" + "=" * 78)
    print("Demo completed successfully.")
    print("=" * 78)
