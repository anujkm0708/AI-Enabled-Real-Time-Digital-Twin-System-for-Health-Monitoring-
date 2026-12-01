"""
AeroTwin - RUL Predictor Acceptance Tests
==========================================
Tests the leak-free RUL prediction model conforming to all 10 requirements:
1. Zero data leakage (strict assertion against 'degradation' in features)
2. Observable rolling window features (temperature, oil pressure, vibration, RPM instability, fuel flow, health index, operating hours)
3. Observable health and wear indices (sensors only, weighted z-score & stress integral)
4. Quantile regression (10th, 50th, 90th) + conformal calibration (~80% coverage)
5. Train/calibration/test split strictly BY ENGINE
6. Model validity check (VALID / DEGRADED / INVALID)
7. Confidence derivation (High / Medium / Low)
8. Main evidence physical directional attribution
9. Structured 5-line output format
10. Leaky vs. leak-free comparison evaluation

Run with: pytest tests/test_rul_predictor.py -v
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

# Path setup
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ML = os.path.join(_ROOT, "aerotwin_ml")
if _ML not in sys.path:
    sys.path.insert(0, _ML)

from sklearn.metrics import mean_absolute_error
from models.rul_predictor import (
    RULPredictor,
    RULPredictionResult,
    assert_no_degradation_leak,
    compute_observable_health_index,
    compute_observable_wear_index,
    extract_engine_features,
    simulate_engine_fleet,
    split_by_engine,
    evaluate_models_comparison,
    CLEAN_FEATURE_COLS,
    DEFAULT_BASELINE_MEANS,
)


# ---------------------------------------------------------------------------
# Requirement 1: Zero Data Leakage Guardrail
# ---------------------------------------------------------------------------

def test_1_zero_data_leakage_assertion():
    """Asserts that 'degradation' in feature columns raises AssertionError."""
    # Forbidden columns must be caught
    with pytest.raises(AssertionError) as exc_info:
        assert_no_degradation_leak(["vibration_g", "degradation", "rpm"])
    assert "DATA LEAKAGE ERROR" in str(exc_info.value)
    assert "degradation" in str(exc_info.value)

    # Substrings must also be caught
    with pytest.raises(AssertionError):
        assert_no_degradation_leak(["engine_degradation_rate"])

    # Clean feature columns must pass without error
    assert_no_degradation_leak(CLEAN_FEATURE_COLS)

    # RULPredictor.fit and predict must raise if degradation is passed
    predictor = RULPredictor()
    dummy_df = pd.DataFrame({
        "vibration_delta_vs_base": [0.1, 0.2],
        "degradation": [0.3, 0.4], # LEAK
        "rul_hours": [150.0, 140.0],
    })
    with pytest.raises(AssertionError):
        predictor.fit(dummy_df, feature_cols=["vibration_delta_vs_base", "degradation"])

    with pytest.raises(AssertionError):
        predictor.predict_single({"vibration_delta_vs_base": 0.1, "degradation": 0.3})


# ---------------------------------------------------------------------------
# Requirement 2: Observable Rolling Window Features
# ---------------------------------------------------------------------------

def test_2_observable_rolling_features():
    """Verifies all required rolling features are extracted from telemetry without leakage."""
    raw_fleet = simulate_engine_fleet(n_engines=2, seed=7)
    eng_sample = raw_fleet[raw_fleet["engine_id"] == "ENG_001"]

    feat_df = extract_engine_features(eng_sample, window_hours=50.0, baseline_hours=20.0)

    # Required feature checklist from Requirement 2
    required_features = [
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
    for feat in required_features:
        assert feat in feat_df.columns, f"Missing required feature: {feat}"
        assert not feat_df[feat].isna().any(), f"Feature {feat} contains NaN values"

    # Confirm degradation was NOT extracted as a feature
    feature_cols = [c for c in feat_df.columns if c not in ("engine_id", "rul_hours")]
    assert "degradation" not in feature_cols
    assert_no_degradation_leak(feature_cols)


# ---------------------------------------------------------------------------
# Requirement 3: Observable Health & Wear Indices (Sensors Only)
# ---------------------------------------------------------------------------

def test_3_health_and_wear_indices():
    """Verifies health_index and wear_index are derived strictly from sensors."""
    # Health Index: 100 at baseline, drops when sensors deviate
    nominal_sample = dict(DEFAULT_BASELINE_MEANS)
    hi_nominal = compute_observable_health_index(nominal_sample)
    assert abs(hi_nominal - 100.0) < 1.0, f"Expected ~100 for nominal, got {hi_nominal}"

    degraded_sample = dict(DEFAULT_BASELINE_MEANS)
    degraded_sample["vibration_g"] += 0.8  # elevated vibration
    degraded_sample["oil_press_bar"] -= 1.0  # dropping oil pressure
    degraded_sample["cht_c"] += 25.0  # hotter cylinder
    hi_degraded = compute_observable_health_index(degraded_sample)
    assert hi_degraded < 70.0, f"Expected health index to drop significantly, got {hi_degraded}"
    assert 0.0 <= hi_degraded <= 100.0

    # Wear Index: cumulative stress integral above physical thresholds
    eng_df = pd.DataFrame({
        "operating_hours": [10.0, 20.0, 30.0, 40.0],
        "vibration_g": [0.9, 1.2, 1.8, 2.2], # exceeds 1.4g at t=30,40
        "cht_c": [120.0, 125.0, 142.0, 155.0], # exceeds 135C at t=30,40
        "oil_temp_c": [85.0, 88.0, 98.0, 105.0], # exceeds 95C at t=30,40
        "oil_press_bar": [4.2, 4.0, 3.0, 2.5], # drops below 3.2 bar at t=30,40
    })
    wear_series = compute_observable_wear_index(eng_df)
    assert len(wear_series) == 4
    # Wear index should monotonically increase as stress accumulates
    assert wear_series[0] == 0.0
    assert wear_series[-1] > wear_series[1]
    assert np.all(np.diff(wear_series) >= 0.0)


# ---------------------------------------------------------------------------
# Requirement 4 & 10: Quantile Regression & Conformal Calibration (~80% Coverage)
# ---------------------------------------------------------------------------

def test_4_quantile_regression_and_conformal_calibration():
    """Trains 10th, 50th, 90th percentiles and verifies ~80% conformal coverage."""
    raw_fleet = simulate_engine_fleet(n_engines=25, seed=123)
    feat_dfs = [extract_engine_features(g) for _, g in raw_fleet.groupby("engine_id")]
    full_df = pd.concat(feat_dfs, ignore_index=True)

    train_df, cal_df, test_df = split_by_engine(full_df, 0.60, 0.20, 0.20, seed=123)

    predictor = RULPredictor(n_estimators=80, max_depth=3, random_state=42)
    predictor.fit(train_df, cal_df=cal_df, feature_cols=CLEAN_FEATURE_COLS)

    # Evaluate on test engines
    test_results = predictor.predict(test_df[CLEAN_FEATURE_COLS])
    assert len(test_results) == len(test_df)

    y_test = test_df["rul_hours"].values
    lowers = np.array([r.lower_bound for r in test_results])
    uppers = np.array([r.upper_bound for r in test_results])
    estimates = np.array([r.estimated_rul for r in test_results])

    # Monotonic interval order: lower <= estimate <= upper
    assert np.all(lowers <= estimates + 1e-4)
    assert np.all(estimates <= uppers + 1e-4)

    # Real conformal coverage should be close to 80% (allow tolerance for small test set)
    coverage = float(np.mean((y_test >= lowers) & (y_test <= uppers)))
    print(f"\n[Test 4] Conformal Coverage on Test Engines: {coverage:.1%}")
    assert 0.70 <= coverage <= 0.95, f"Coverage {coverage:.1%} outside expected 70%-95% range"

    # MAE should be realistic (not artificially 0)
    mae = float(mean_absolute_error(y_test, estimates))
    assert mae > 5.0, f"MAE {mae:.2f} is suspiciously small; indicates leak"
    assert mae < 45.0, f"MAE {mae:.2f} is too high; model failed to learn"


# ---------------------------------------------------------------------------
# Requirement 5: Split by Engine (Never by Row)
# ---------------------------------------------------------------------------

def test_5_split_strictly_by_engine():
    """Verifies train, cal, and test engines have zero overlap."""
    raw_fleet = simulate_engine_fleet(n_engines=20, seed=99)
    train_df, cal_df, test_df = split_by_engine(raw_fleet, 0.60, 0.20, 0.20, seed=99)

    train_ids = set(train_df["engine_id"].unique())
    cal_ids = set(cal_df["engine_id"].unique())
    test_ids = set(test_df["engine_id"].unique())

    # Ensure mutually disjoint sets
    assert train_ids.isdisjoint(cal_ids), "Train and Cal sets share engine IDs!"
    assert train_ids.isdisjoint(test_ids), "Train and Test sets share engine IDs!"
    assert cal_ids.isdisjoint(test_ids), "Cal and Test sets share engine IDs!"

    # Total engine count preserved
    assert len(train_ids) + len(cal_ids) + len(test_ids) == len(raw_fleet["engine_id"].unique())


# ---------------------------------------------------------------------------
# Requirement 6: Model Validity Check (VALID / DEGRADED / INVALID)
# ---------------------------------------------------------------------------

def test_6_model_validity_check():
    """Tests VALID, DEGRADED, and INVALID classifications."""
    predictor = RULPredictor()
    # Dummy fitted state for detector
    predictor.feature_mean = np.zeros(len(CLEAN_FEATURE_COLS))
    op_hr_idx = CLEAN_FEATURE_COLS.index("operating_hours")
    predictor.feature_mean[op_hr_idx] = 80.0
    predictor.feature_std = np.ones(len(CLEAN_FEATURE_COLS))
    predictor.feature_std[op_hr_idx] = 20.0
    predictor.feature_inv_corr = np.eye(len(CLEAN_FEATURE_COLS))
    predictor.d95_threshold = 4.5
    predictor.d99_threshold = 7.0

    nominal_features = {col: 0.0 for col in CLEAN_FEATURE_COLS}
    nominal_features["operating_hours"] = 80.0

    # 1. Nominal data -> VALID
    v1, _, _ = predictor.check_model_validity(nominal_features)
    assert v1 == "VALID"

    # 2. Early-life history (< 25h) -> DEGRADED
    early_features = dict(nominal_features)
    early_features["operating_hours"] = 14.0
    v2, r2, _ = predictor.check_model_validity(early_features)
    assert v2 == "DEGRADED"
    assert "limited operational history" in r2

    # 3. Extremely short history (< 5h) -> INVALID
    short_features = dict(nominal_features)
    short_features["operating_hours"] = 2.0
    v3, r3, _ = predictor.check_model_validity(short_features)
    assert v3 == "INVALID"
    assert "insufficient operational history" in r3

    # 4. Out-of-range sensor -> INVALID
    raw_faulty = {"cht_c": 550.0} # > 300C bound
    v4, r4, _ = predictor.check_model_validity(nominal_features, raw_sensors=raw_faulty)
    assert v4 == "INVALID"
    assert "physically out of range" in r4

    # 5. Out-of-distribution Mahalanobis -> INVALID
    extreme_ood = {col: 10.0 for col in CLEAN_FEATURE_COLS}
    extreme_ood["operating_hours"] = 100.0
    v5, r5, d5 = predictor.check_model_validity(extreme_ood)
    assert v5 == "INVALID"
    assert d5 > predictor.d99_threshold


# ---------------------------------------------------------------------------
# Requirement 7: Confidence Level Derivation
# ---------------------------------------------------------------------------

def test_7_confidence_levels():
    """Verifies Confidence level derived from interval width and validity."""
    predictor = RULPredictor()

    # VALID + narrow interval -> High
    assert predictor.compute_confidence(rel_width=0.25, validity="VALID") == "High"

    # VALID + moderate interval -> Medium
    assert predictor.compute_confidence(rel_width=0.50, validity="VALID") == "Medium"

    # VALID + wide interval -> Low
    assert predictor.compute_confidence(rel_width=0.85, validity="VALID") == "Low"

    # DEGRADED validity + narrow interval -> Medium
    assert predictor.compute_confidence(rel_width=0.30, validity="DEGRADED") == "Medium"

    # INVALID validity -> Low
    assert predictor.compute_confidence(rel_width=0.10, validity="INVALID") == "Low"


# ---------------------------------------------------------------------------
# Requirement 8: Main Evidence Directional Attribution
# ---------------------------------------------------------------------------

def test_8_main_evidence():
    """Verifies directional physical phrasing in evidence ranking."""
    predictor = RULPredictor()

    # Test combination: increasing vibration + declining oil pressure
    worn_dict = {
        "vibration_delta_vs_base": 0.45,
        "oil_press_delta_vs_base": -0.65,
        "temp_delta_vs_base": 2.0,
    }
    evidence = predictor.generate_main_evidence(worn_dict)
    assert "increasing vibration" in evidence
    assert "declining oil pressure" in evidence

    # Test nominal condition
    nominal_dict = {
        "vibration_delta_vs_base": 0.02,
        "oil_press_delta_vs_base": -0.01,
        "temp_delta_vs_base": 0.5,
    }
    ev_nominal = predictor.generate_main_evidence(nominal_dict)
    assert ev_nominal == "all monitored parameters near early-life baseline"


# ---------------------------------------------------------------------------
# Requirement 9: Structured Output Format
# ---------------------------------------------------------------------------

def test_9_output_format_specification():
    """Verifies prediction output matches the exact 5-line string requirement."""
    res = RULPredictionResult(
        estimated_rul=220.3,
        lower_bound=185.1,
        upper_bound=260.4,
        confidence="Medium",
        validity="VALID",
        validity_reason="nominal feature distribution",
        main_evidence="increasing vibration and declining oil pressure",
        mahalanobis_dist=2.1,
        operating_hours=150.0,
    )

    out_str = str(res)
    expected_lines = [
        "Estimated RUL: 220 hours",
        "Confidence interval: 185-260 hours",
        "Confidence: Medium",
        "Model validity: VALID",
        "Main evidence: increasing vibration and declining oil pressure",
    ]
    for line in expected_lines:
        assert line in out_str, f"Missing expected line: {line}\nGot:\n{out_str}"

    # Backwards compatibility checks
    assert float(res) == 220.3
    assert res[0] == 220.3
    assert isinstance(res.to_dict(), dict)
    assert res.to_dict()["estimated_rul"] == 220.3


# ---------------------------------------------------------------------------
# Requirement 10: Leaky vs. Clean Comparison Evaluation
# ---------------------------------------------------------------------------

def test_10_leaky_vs_clean_comparison():
    """Verifies comparison between leaky baseline and honest clean model."""
    raw_fleet = simulate_engine_fleet(n_engines=18, seed=42)
    feat_dfs = []
    for _, g in raw_fleet.groupby("engine_id"):
        f = extract_engine_features(g)
        f["degradation"] = g.sort_values("operating_hours")["degradation"].values
        feat_dfs.append(f)
    full_df = pd.concat(feat_dfs, ignore_index=True)

    tr, cal, te = split_by_engine(full_df, 0.60, 0.20, 0.20, seed=42)
    eval_res = evaluate_models_comparison(tr, cal, te)

    assert "clean_mae" in eval_res
    assert "leaky_mae" in eval_res
    assert "coverage" in eval_res
    assert eval_res["coverage"] >= 0.70
    assert eval_res["clean_mae"] > 0.0
