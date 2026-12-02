# AeroTwin — AI-Enabled Real-Time Digital Twin System

Real-time health monitoring, fault detection, and remaining-life estimation for **aero piston engines (Rotax-class, turbocharged 4-stroke)** used in MALE UAVs. The system is fully software-simulated and demonstrates the pipeline from sensor to cockpit decision.

> **Status:** v2.3 — calibrated, stateful digital twin (v2.1), leak-free conformal RUL pipeline (v2.2), and balanced mission-grouped classifier validation with low-severity retraining (v2.3). All models are trained on simulated data only; external comparison against a published real-engine dataset shows a directionally consistent vibration-vs-RPM trend (recording-level RMS, journal bearings, 1000–2000 RPM, zero RPM overlap with the simulator's 2200–5800 RPM); see [CHANGELOG.md](CHANGELOG.md), [External Data Validation](#external-data-validation), and [Known Limitations](#known-limitations).

---

## Quick Start

```bash
# 1. Install dependencies
pip3 install -r aerotwin_ml/requirements.txt
pip3 install fastapi 'uvicorn[standard]' aiosqlite

# 2. Generate training data, calibrate the twin, and train the ML models
cd aerotwin_ml
PYTHONPATH=. python3 data/generate_dataset.py
PYTHONPATH=. python3 models/anomaly_detector.py
PYTHONPATH=. python3 models/fault_classifier.py
PYTHONPATH=. python3 models/rul_predictor.py
cd ..

# 3. Run the test suite (26 tests: 13 twin + 10 RUL + 3 external loader)
PYTHONPATH=aerotwin_ml:. python3 -m pytest tests -q

# 4. Start the backend
PYTHONPATH=aerotwin_ml:. python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# 5. Open the dashboard
open frontend/index.html
# or: python3 -m http.server 8080 --directory frontend
```

Notes:
- `scipy`, `pytest` and `reportlab` are listed in `aerotwin_ml/requirements.txt`. `scipy` is needed by the twin calibration, `reportlab` by the PDF report.
- The dataset CSV, SQLite DB and compiled files are not stored in git. Step 2 regenerates the dataset.
- Twin calibration files (`twin_params.json`, `twin_thresholds.json`) are in `aerotwin_ml/models/artifacts/`. If missing, `calibrate_params()` and `calibrate_thresholds()` in `digital_twin.py` recreate them.

> **Demo flow:** start the backend, open the dashboard, click Start Mission, then inject a fault and watch the AI respond within about 10 s at high severity.

---

## System Architecture

```
+--------------------------------------------------------------------------+
|                         FRONTEND (Vanilla JS)                            |
|   Live Gauges . Trend Charts . Fault Buttons . Replay Mode               |
+----------------------------------+---------------------------------------+
                  WebSocket /ws/telemetry  +  REST /api/*
+----------------------------------v---------------------------------------+
|                        BACKEND (FastAPI / Python)                        |
|                                                                          |
| EngineSimulator --> _InputValidator --> DigitalTwin --> residuals        |
|   (1 Hz tick)        (range / rate /     (calibrated,      |             |
|   + fault inject      RPM-vs-model)       stateful)        v             |
|                                                    EngineStateEstimator  |
|                                                    (Kalman: bias, drift) |
|                                                             |            |
|                          Corroborator  <--------------------+            |
|                          (3 of last 5 ticks)                |            |
|                                                             v            |
|                     AI pipeline: AnomalyDetector, FaultClassifier,       |
|                     RULPredictor, SHAP FaultExplainer, HealthIndex       |
|                                                                          |
|                     SQLite  ->  /api/missions/{id}, report.pdf / .csv    |
+--------------------------------------------------------------------------+
                      Combined JSON -> WebSocket broadcast
```

### Component Map

| Component | File | Purpose |
|---|---|---|
| Engine Simulator | `aerotwin_ml/simulator/engine_simulator.py` | Physics-based synthetic telemetry and fault injection |
| Digital Twin | `aerotwin_ml/models/digital_twin.py` | Calibrated, stateful "healthy engine" reference model |
| Engine State Estimator | `aerotwin_ml/models/digital_twin.py` | Kalman filters on residuals; wear, cooling and lubrication indices |
| Input Validator | `aerotwin_ml/models/digital_twin.py` | Checks throttle/RPM inputs before the twin trusts them |
| Corroborator | `aerotwin_ml/models/digital_twin.py` | Persistence + multi-sensor cross-check |
| Anomaly Detector | `aerotwin_ml/models/anomaly_detector.py` | Isolation Forest on residuals (unsupervised) |
| Fault Classifier | `aerotwin_ml/models/fault_classifier.py` | Random Forest, 9 classes (healthy + 8 faults), trained on `severity >= 0.15` |
| Classifier Evaluation | `aerotwin_ml/models/evaluate_classifier.py` | Mission-grouped CV (`GroupKFold`) + low-severity/noise stress suite |
| RUL Predictor | `aerotwin_ml/models/rul_predictor.py` | Leak-free 10/50/90 quantile Gradient Boosting + CQR conformal intervals |
| SHAP Explainer | `aerotwin_ml/models/explainability.py` | Plain-English reason per prediction |
| Health Index | `aerotwin_ml/models/health_index.py` | Subsystem health scores |
| Mission Report | `aerotwin_ml/models/mission_report.py` | PDF / CSV debrief export |
| Telemetry Source | `aerotwin_ml/models/telemetry_source.py` | Abstraction for simulator / CAN / ECU input |
| Backend API | `backend/main.py` | FastAPI: sim loop, WebSocket, REST, SQLite |
| Dashboard | `frontend/index.html` | Single-file vanilla JS + Chart.js SPA |
| Tests | `tests/test_digital_twin.py`, `tests/test_rul_predictor.py`, `tests/test_vibration_loader.py` | 26 pytest acceptance & unit tests (13 twin + 10 RUL + 3 vibration loader) |

---

## Digital Twin Core (v2.1)

**Calibrated physics model.** `digital_twin.py` has no `simulator.*` imports at module level. Its parameters (`twin_params.json`) are fitted by `calibrate_params()` using `scipy.optimize.least_squares` on healthy simulator runs, including the time constants. CHT and oil temperature use a heat-balance ODE: `C·dT/dt = k_q·throttle·alt_factor − h·(T − T_amb)`.

**Stateful dynamics.** A `DigitalTwin` instance holds `cht_hat`, `oil_temp_hat` and `rpm_hat`, updated with exact first-order discretisation `α = 1 − exp(−dt/τ)`. One fresh instance is created per mission, and `reset()` clears state. The old stateless `compute_residuals()` remains as a deprecated wrapper.

**Engine state estimation.** `EngineStateEstimator` runs a 2-state Kalman filter (bias, drift) per residual channel and outputs `bias`, `drift` and `time_to_threshold_s`. Three health indices in [0, 1] are derived from the filtered states: `wear_index`, `cooling_efficiency` and `lube_health`. Filters are frozen while the input validator reports a fault.

**Input validation.** `_InputValidator` applies range and rate-of-change checks, and flags RPM when it disagrees with the twin's `rpm_hat` by more than 4σ for 3 or more consecutive ticks. On an RPM fault the twin substitutes its own estimate for the measured RPM.

**Calibrated thresholds.** `calibrate_thresholds(n_missions=30, k=4.0)` runs healthy missions, discards the first 60 s, and sets `threshold = max(k·σ, floor)` per channel (`twin_thresholds.json`). The `Corroborator` flags a channel only if it exceeds its threshold on at least 3 of the last 5 ticks.

---

## What Is Simulated vs. What Would Be Real

| Element | How it is faked | Real equivalent |
|---|---|---|
| Engine telemetry | Physics-informed ODE model with Rotax 914/915iS-like constants | CHT probes, oil transducers, EGT thermocouples, accelerometers |
| Mission flight phases | Hard-coded phase sequence | UAV autopilot / FADEC flight plan |
| Sensor noise | Gaussian noise | ADC quantization, EMI, vibration-induced drift |
| Fault injection | Mathematical perturbations of simulator state | Physical failures (oil leak, fouling, valve sticking) |
| Training data | Simulated missions, labeled automatically | Test-bench or fleet flight logs |
| Degradation / wear | Hidden slow-accumulating simulator variable | Borescope, oil analysis, overhaul records |

The ML models are genuinely trained (`.joblib` artifacts), SHAP runs a real `TreeExplainer`, and the corroboration logic is real multi-sensor cross-validation. **All data they learn from and are tested on comes from the simulator.**

---

## Results (validated in simulation)

| Check | Result |
|---|---|
| Test suite (`tests/`) | 26 / 26 pytest tests pass (13 digital twin + 10 RUL + 3 vibration loader) |
| Fault detection latency, severity 0.7, cruise, all 8 fault types | 5–10 s (<= 30 s asserted in `test_3_fault_detection`) |
| Healthy cruise, corroborator false flags after 60 s warm-up | 0 (< 1% asserted in `test_1_false_alarm_rate`) |
| Input fault (RPM +800) | detected within 3 ticks (`test_5_corrupt_rpm_input_fault`) |
| `wear_index` vs simulator degradation over 20,000 s cruise | correlation >= 0.9 (`0.992` in `test_4_slow_wear_wear_index`) |
| Fault Classifier `GroupKFold(5)` on `aerotwin_dataset.csv` (`severity >= 0.15`, 105 missions: 25 healthy + 10 per fault) | Macro F1 **0.942** across all 9 classes (per-class F1 **0.875–1.000**; vs **0.697** on earlier unbalanced 50-mission CSV) |
| Fault Classifier unseen-mission stress suite (sev 0.2–1.0, 3 seeds × 3 altitudes × 3 ambients) | Macro F1 **0.979** at 1.0× noise (**0.930** at 2.0× noise); sev 0.2 acc **90.1%**, sev 0.3 **98.3%**, sev 0.5 **99.6%**; full-mission healthy FPR **0.394%** |
| Leak-Free RUL (`v2.2`, 35 simulated engines, engine-level split 21/7/7) | MAE **22.20 h** on 7 unseen engines (1,106 samples); 80% conformal coverage **82.0%**; mean interval width **76.8 h** |

Details of the grouped-CV confusion matrix and per-class precision/recall are saved in `aerotwin_ml/data/processed/classifier_evaluation.md`. All 9 classes have at least 10 missions in `aerotwin_dataset.csv` across severities `0.2–1.0`, varied seeds, altitudes (`0–20k ft`), and ambient temperatures (`-5..40 °C`).

---

## API Reference

### WebSocket

`ws://localhost:8000/ws/telemetry` — one JSON message per second:

```json
{
  "mission_id": "mission_1790535226",
  "tick_number": 42,
  "telemetry": { "phase": "cruise", "rpm": 4210, "cht_c": 148.2 },
  "residuals": { "cht_c": 1.2, "oil_press_bar": 0.04 },
  "anomaly_score": 0.12,
  "is_anomaly": false,
  "fault": {
    "predicted_fault": "none",
    "confidence": 0.99,
    "explanation_text": "No fault detected — all parameters within expected range."
  },
  "rul_hours": 245.5,
  "corroboration": { "verdict": "nominal", "severity_level": "none" },
  "health_indices": {},
  "engine_state": {
    "wear_index": 0.03,
    "cooling_efficiency": 0.98,
    "lube_health": 0.99,
    "drift": {}
  },
  "input_fault": { "flag": false, "channel": null, "reason": null },
  "recommendation": "continue"
}
```

`engine_state`, `input_fault` (v2.1), and `rul_prediction` (v2.2, structured dict with `estimated_rul`, `lower_bound`, `upper_bound`, `confidence`, `validity`, `main_evidence`, and `mahalanobis_dist`) are additive; all earlier keys are unchanged. Values above are illustrative.

### REST Endpoints

| Method | Path | Description |
|---|---|---|
| POST | `/api/mission/start` | Start new simulated mission |
| POST | `/api/mission/stop` | Stop current mission |
| POST | `/api/fault/inject` | Body: `{"fault_type": "overheating_trend", "severity": 0.7}` |
| POST | `/api/fault/clear` | Remove injected fault |
| GET | `/api/missions` | List past missions |
| GET | `/api/missions/{id}` | Full telemetry history for replay |
| GET | `/api/missions/{id}/report.pdf` | One-page Mission Health Debrief PDF |
| GET | `/api/missions/{id}/report.csv` | Tick-by-tick CSV export |

**Fault types (8):** `sensor_drift`, `overheating_trend`, `oil_pressure_loss`, `misfire_condition`, `injector_abnormality`, `combustion_instability`, `cooling_degradation`, `lubrication_degradation`.

**Recommendations:** `abort` (severity critical or RUL < 1 h), `divert` (severity warning or RUL < 5 h), `monitor` (severity advisory), `continue` (all nominal). Recommendations are advisory only.

---

## ML Models

**Anomaly Detector (Isolation Forest)** — 7 residual features, trained unsupervised on healthy data only (contamination 2%). Outputs a score in [0, 1] and a binary flag.

**Fault Classifier (Random Forest, 300 trees)** — 9 features (7 residuals, throttle, RPM). Classes: `none` plus the 8 fault types above. Trained on `none` plus fault samples with `fault_severity >= 0.15` (excluding only the earliest ~3 s ramp-in ticks where perturbations remain within sensor noise), and evaluated via `GroupKFold(n_splits=5)` on `mission_id` plus an unseen-mission stress suite (`models/evaluate_classifier.py`).

**RUL Predictor (v2.2, Leak-Free Conformal Quantile Gradient Boosting)** — 13 observable rolling-window features over a 50-hour window (`temp_delta_vs_base`, `temp_slope`, `oil_press_delta_vs_base`, `oil_press_slope`, `vibration_delta_vs_base`, `vibration_slope`, `rpm_instability`, `fuel_flow_change_vs_base`, `health_index`, `health_index_slope`, `health_index_lag100h`, observable `wear_index`, `operating_hours`). Trains 10th/50th/90th percentile Gradient Boosting models with Conformalized Quantile Regression (CQR) calibration on an engine-level split (60% train / 20% calibration / 20% test). Enforces zero leakage via `assert_no_degradation_leak()`, runs automated `VALID` / `DEGRADED` / `INVALID` validity checks (history length, sensor bounds, Mahalanobis OOD distance), and ranks directional physical evidence.

**Corroboration (rule-based)** — a channel counts only if it exceeds its calibrated threshold on at least 3 of the last 5 ticks. Only CHT flagged while oil temperature and vibration are normal gives `likely_instrumentation_fault` (advisory). One sensor gives `single_sensor_anomaly` (advisory). Two to three sensors give `corroborated_anomaly` (warning). Four or more give `corroborated_anomaly` (critical).

---

## External Data Validation

Validated in simulation, with vibration behaviour compared against a published real-engine dataset (internal combustion engine, journal bearings, `1000–2000 RPM`, recording-level RMS) showing a **directionally consistent vibration-vs-RPM trend**.

- **Dataset:** *Vibration dataset of main journal bearings in internal combustion engines under diverse climatic and varying operating conditions* — 658 cc, 3-cylinder DOHC automotive IC engine (`512` unique deduplicated VibrationVIEW recordings from `547` `.rtf`/`.docx` reports; `0.5 g` (`0.5 G RMS`) MIL-STD-810G shaker setup, `1000–2000 RPM`, `-20..55 °C`, `0..100%` humidity).
- **Citation & License:** Riaz, M. N., Hamza, A., Jabbar, H., Abbas, M., & Tiwana, M. I. (2025), *Data in Brief*, 58, 111214 (`https://doi.org/10.1016/j.dib.2024.111214`; Mendeley Data `https://doi.org/10.17632/3fcrrdjjvk.5`), License: **CC BY 4.0**.
- **Summary of B4 trend comparison (`aerotwin_ml/data/processed/vibration_validation.md`, Verdict: `partial`):**
  - **Directionally consistent vibration-vs-RPM trend (zero RPM overlap):** Healthy vibration increases monotonically with RPM in the real data (`Ch3` bearing-housing median ratio `1.265×` at `2000 RPM` vs `1000 RPM`, or `1.229×` excluding `Ch3 > 3 g` outliers; `Ch1` `1.227×`; `Ch2` `1.232×`), aligning in direction and relative slope (`+22.7%` to `+26.5% / +1000 RPM`) with the simulator (`+28.7% / +1000 RPM` above its `2200 RPM` idle floor). There is **zero RPM overlap** between the real dataset (`1000–2000 RPM`) and the simulator (`2200–5800 RPM`).
  - **Healthy vs. faulty did not separate (`1.23 / 1.01 / 0.92`) & missing temperature effect:** Real `Faulty / Healthy` broadband `Ch3` median ratios did not separate consistently across speeds (`1.23 / 1.01 / 0.92` at `1000 / 1500 / 2000 RPM`, i.e., `1.233× / 1.010× / 0.916×`). Real healthy `Ch3` also exhibits a temperature effect (`rho = 0.252`) and humidity correlation (`rho = 0.136`) that **the simulator lacks** (`vibration_g` has zero ambient temperature or humidity sensitivity).
  - Simulator parameters are left **unchanged** (no B5 recalibration).
- **Strict scope:** The comparison covers vibration trends only. No other sensor channel and none of the 8 AeroTwin fault types has been validated against real data. **The models are trained on simulated data only.**

---

## Known Limitations

- **Models trained on simulated data only & narrow real-data check.** All ML models are trained on simulated data only. External comparison against a published real-engine dataset (658 cc automotive IC engine, journal bearings, `1000–2000 RPM`, `0.5 g` shaker setup) shows a directionally consistent vibration-vs-RPM trend, but with **zero RPM overlap** (`1000–2000 RPM` vs `2200–5800 RPM`), a real-data **temperature effect the simulator lacks**, and real-data **healthy vs. faulty did not separate (`1.23 / 1.01 / 0.92`)** across speeds. No other sensor channel and none of the 8 AeroTwin fault types has been validated against real data.
- **Low-severity and sensor-dropout limits.** Per-tick classification accuracy on the unseen-mission stress suite at severity 0.2 is 90.1% at 1.0× noise (75.9% at 2.0× noise), rising to 98.3% at 0.3 and 99.6% at 0.5 (1.0× noise). Sensor dropout / missing-channel resilience is not yet covered in automated tests (only RPM input corruption is tested).
- **Short-mission RUL validity.** The v2.2 RUL model is trained on multi-hundred-hour engine lifespans and requires ≥ 5 h (`DEGRADED`) / ≥ 25 h (`VALID`) of operating history; in short live 1 Hz demo runs it maps raw ticks to `rul_prediction` with `INVALID`/`DEGRADED` validity until sufficient history accumulates.
- **Demo-grade backend.** CORS is open (`allow_origins=["*"]`) and there is no authentication.

---

## Integration Readiness (`models/telemetry_source.py`)

`TelemetrySource` decouples the diagnostics from the data acquisition hardware:

- **Phase 1 (working):** `SimulatedTelemetrySource` wraps `EngineSimulator` and produces 1 Hz synthetic telemetry.
- **Phase 2 (HIL):** `CANBusTelemetrySource` for Linux SocketCAN, with a `CAN_FRAME_MAP` of offsets, scales and PGNs for the 7 primary sensors (Rotax 915iS / SAE J1939 style).
- **Phase 3 (edge ECU):** `EdgeECUTelemetrySource` for FADEC / mission-computer frames over serial or UDP.

The CAN and ECU sources are interfaces prepared for later hardware work and have not been tested against real hardware.

---

## Deployment Roadmap — Simulation to Real Hardware

1. **Edge hardware:** read CAN / FADEC data (RPM, MAP, CHT, EGT, oil pressure) through SocketCAN on an ARM64 edge computer such as a Jetson Orin NX, running the backend as a systemd service and serving the dashboard over onboard WiFi.
2. **Calibration on real data:** log 10–20 nominal flights, refit twin parameters and thresholds with `calibrate_params()` / `calibrate_thresholds()` on real healthy data, and retrain the classifier on any real labeled fault events. Use dual-redundant CHT probes with the corroboration check.
3. **Fleet prognostics:** replace Gradient Boosting with a sequence model (e.g. LSTM) for RUL, move from SQLite to TimescaleDB or InfluxDB for fleet dashboards, and support a ground data link for beyond-line-of-sight operations.
4. **Certification path:** DGCA / MIL-HDBK-516 compliance, DO-178C software assurance, test-cell ground-truth validation, and human-in-the-loop operation with the GCS operator holding final authority.

---

## Project Structure

```
aero_twinengine/
├── aerotwin_ml/
│   ├── simulator/engine_simulator.py
│   ├── models/
│   │   ├── digital_twin.py            # twin, estimator, validator, corroborator
│   │   ├── anomaly_detector.py
│   │   ├── fault_classifier.py
│   │   ├── evaluate_classifier.py     # GroupKFold CV + stress suite
│   │   ├── rul_predictor.py
│   │   ├── explainability.py
│   │   ├── health_index.py
│   │   ├── mission_report.py
│   │   ├── telemetry_source.py
│   │   └── artifacts/                 # .joblib models + twin_params/thresholds.json
│   ├── data/
│   │   ├── generate_dataset.py        # dataset CSV is generated, not stored in git
│   │   ├── external_loaders/          # vibration_loader.py (external reports -> CSV)
│   │   ├── dataset_metadata/          # provenance JSONs + data dictionary
│   │   └── processed/                 # evaluation & validation reports + plots
│   ├── validation/
│   │   └── compare_vibration.py       # B4 real vs simulator vibration trends
│   └── requirements.txt
├── backend/main.py                    # FastAPI application
├── frontend/index.html                # single-page dashboard
├── tests/
│   ├── test_digital_twin.py           # 13 pytest twin acceptance tests
│   ├── test_rul_predictor.py          # 10 pytest leak-free RUL tests
│   └── test_vibration_loader.py       # 3 pytest external loader unit tests
├── CHANGELOG.md
└── README.md
```

---

## Why These Design Choices

**Isolation Forest for anomaly detection** — labeled fault data is scarce in the field. Training on healthy behavior only can flag faults the classifier has never seen.

**Random Forest for fault classification** — fast inference, well-behaved probabilities on tabular data, and direct compatibility with SHAP `TreeExplainer`.

**A calibrated, stateful twin** — a twin that tracks its own thermal and RPM state avoids false alarms during transients, and calibrated thresholds replace hand-picked ones.

**Corroboration as a safety layer** — if CHT spikes but oil temperature and vibration stay normal, the physics does not support a real overheating event. This prevents a false ABORT from a loose thermocouple wire.

---

*AeroTwin*
