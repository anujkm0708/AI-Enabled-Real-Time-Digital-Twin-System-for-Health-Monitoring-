# Vibration Trend Validation Report (B4)

> **Data Separation Notice:** Category 1 (*real physical measurements*, 658 cc 3-cylinder DOHC automotive IC engine main journal bearings, recording-level `G RMS`, 1000–2000 RPM) is compared strictly on **trends and normalized ratios** against Category 3 (*AeroTwin simulator*, Rotax 914/915-class, 2200–5800 RPM). No sensor columns were fabricated and no models were trained on the external dataset.

## 1. Method

- **Primary real channel:** `Ch3` overall (`ch3_overall_g_rms`, tri-axial accelerometer on the main journal bearing housing); secondary channels `Ch1` (housing/control-side) and `Ch2` (applied force/drive) are also reported.
- **Robust statistics:** Medians, interquartile ranges (IQR), and 95% bootstrap confidence intervals (`n_boot = 3000`).
- **Outlier sensitivity:** Every metric is reported **with** all 512 unique recordings and **without** the 39 `Ch3 > 3.0 G RMS` outlier recordings (`n = 473`), as well as on the clean `main` factorial grid (`n = 400`, `n = 366` without outliers).
- **Normalization:** Because the real rig uses a different engine, different accelerometer mounting, and a continuous `0.5 G RMS` MIL-STD-810G shaker profile (`10–500 Hz`), absolute `G RMS` magnitudes are NOT compared directly. Instead, we compare dimensionless ratios relative to each source's minimum-RPM healthy baseline and faulty/healthy ratios.

## 2. Data Used

- **Category 1 (Real Physical Measurements):** `aerotwin_ml/data/processed/real_vibration_rms.csv` (`512` unique recordings after deduplicating 35 pairs from 547 `.rtf`/`.docx` VibrationVIEW reports; `233` healthy, `279` faulty; `1000`, `1500`, `2000` RPM; `-20..55 °C`; `0..100%` humidity; DOI `10.1016/j.dib.2024.111214`, `10.17632/3fcrrdjjvk.5`, License: CC BY 4.0).
- **Category 3 (AeroTwin Simulator):** `EngineSimulator` healthy sweeps across `throttle = [0.0, 0.15, 0.30, 0.55, 0.80, 0.95, 1.0]` (`2200` to `5800 RPM`), 20 seeds, 3 altitudes (`0`, `10k`, `20k` ft), 3 ambient temperatures (`-5`, `25`, `40` °C), plus steady-cruise (`4180 RPM`) fault runs.
- **RPM Overlap:** Simulator minimum RPM is **`2200 RPM`** (`throttle = 0.0`; `GROUND` phase idle is `2740 RPM`). Real dataset covers **`1000–2000 RPM`**. **Direct RPM overlap: 0 RPM** (nearest gap is `200 RPM` between `2000` and `2200 RPM`).

## 3. Results

### 3.1 Healthy Trend vs. RPM (Normalized to Lowest RPM Baseline)

| Source / Channel | 1000 RPM Median [95% CI] | 1500 RPM Ratio vs 1000 [95% CI] | 2000 RPM Ratio vs 1000 [95% CI] | Relative Change / +1000 RPM |
|---|---|---|---|---|
| Real ALL — Ch3 (with >3g) | 1.025 (IQR 0.073) [1.018, 1.035] | 1.205× [1.145, 1.276] | 1.265× [1.215, 1.335] | +26.5% |
| Real ALL — Ch3 (Ch3 <= 3g) | 1.025 (IQR 0.073) [1.018, 1.035] | 1.187× [0.991, 1.245] | 1.229× [1.200, 1.277] | +22.9% |
| Real MAIN — Ch3 (with >3g) | 1.029 (IQR 0.095) [1.018, 1.039] | 1.252× [1.181, 1.304] | 1.272× [1.216, 1.493] | +27.2% |
| Real MAIN — Ch3 (Ch3 <= 3g) | 1.029 (IQR 0.095) [1.018, 1.039] | 1.196× [1.149, 1.268] | 1.238× [1.203, 1.296] | +23.8% |
| Real ALL — Ch1 | 0.515 (IQR 0.016) [0.512, 0.518] | 1.062× [1.035, 1.104] | 1.227× [1.196, 1.245] | +22.7% |
| Real ALL — Ch2 | 0.545 (IQR 0.033) [0.534, 0.554] | 1.056× [1.031, 1.084] | 1.232× [1.196, 1.267] | +23.2% |

**AeroTwin Simulator Healthy Trend (`2200–5800 RPM`, normalized to `2200 RPM` idle):**

| Nominal RPM (Throttle) | Median `vibration_g` [95% CI] | Ratio vs 2200 RPM |
|---|---:|---:|
| 2200 RPM (`th=0.00`) | 0.851 (IQR 0.009) [0.849, 0.857] | 1.000× |
| 2740 RPM (`th=0.15`) | 0.983 (IQR 0.009) [0.981, 0.989] | 1.155× |
| 3280 RPM (`th=0.30`) | 1.115 (IQR 0.009) [1.113, 1.121] | 1.310× |
| 4180 RPM (`th=0.55`) | 1.335 (IQR 0.009) [1.333, 1.341] | 1.569× |
| 5080 RPM (`th=0.80`) | 1.555 (IQR 0.009) [1.553, 1.561] | 1.827× |
| 5620 RPM (`th=0.95`) | 1.687 (IQR 0.009) [1.685, 1.693] | 1.982× |
| 5800 RPM (`th=1.00`) | 1.731 (IQR 0.009) [1.729, 1.737] | 2.034× |

- Simulator relative change per +1000 RPM above `2200 RPM`: **`+28.7%`** (linear slope `+0.244 g / 1000 RPM`).

### 3.2 Temperature & Humidity Effects (Real Healthy Ch3 vs. Simulator)

- **Real ALL (with outliers):** Temperature Spearman `rho = 0.252` (`p = 0.000102`); Humidity Spearman `rho = 0.136` (`p = 0.0382`).
- **Real ALL (`Ch3 <= 3 g`):** Temperature Spearman `rho = 0.188` (`p = 0.00595`); Humidity Spearman `rho = 0.198` (`p = 0.00377`).
- **Simulator:** Ambient temperature (`-5..40 °C`) and altitude (`0..20k ft`) have **0 effect** on `vibration_g` (paired delta across identical seeds = `0.000000 g`), and humidity is not modelled.

### 3.3 Faulty / Healthy Ratio per RPM (Coarse Sanity Check Only)

| Subset / Channel | 1000 RPM Faulty/Healthy [95% CI] | 1500 RPM Faulty/Healthy [95% CI] | 2000 RPM Faulty/Healthy [95% CI] |
|---|---|---|---|
| Real ALL — Ch3 (with >3g) | 1.233× [1.201, 1.252] | 1.010× [0.951, 1.057] | 0.915× [0.879, 0.958] |
| Real ALL — Ch3 (Ch3 <= 3g) | 1.233× [1.199, 1.250] | 1.024× [0.977, 1.226] | 0.930× [0.888, 0.954] |
| Real MAIN — Ch3 (with >3g) | 1.228× [1.201, 1.252] | 0.970× [0.934, 1.030] | 0.910× [0.770, 0.968] |
| Real MAIN — Ch3 (Ch3 <= 3g) | 1.228× [1.201, 1.252] | 1.015× [0.957, 1.055] | 0.918× [0.864, 0.951] |
| Real ALL — Ch1 | 1.082× [1.073, 1.092] | 1.029× [0.976, 1.058] | 0.817× [0.805, 0.839] |
| Real ALL — Ch2 | 1.044× [1.024, 1.071] | 1.013× [0.986, 1.033] | 0.859× [0.824, 0.894] |

**Simulator Fault Ratios (`4180 RPM` Cruise, AeroTwin Faults — different fault physics):**

| Simulator Fault (Severity) | Healthy Median (g) | Faulty Median (g) | Faulty / Healthy Ratio [95% CI] |
|---|---:|---:|---:|
| `misfire_condition` (0.3) | 1.341 | 1.882 | 1.404× [1.398, 1.409] |
| `misfire_condition` (0.7) | 1.341 | 2.602 | 1.940× [1.934, 1.947] |
| `combustion_instability` (0.3) | 1.341 | 1.793 | 1.337× [1.324, 1.348] |
| `combustion_instability` (0.7) | 1.341 | 2.376 | 1.771× [1.749, 1.794] |
| `lubrication_degradation` (0.3) | 1.341 | 1.582 | 1.180× [1.175, 1.185] |
| `lubrication_degradation` (0.7) | 1.341 | 1.902 | 1.419× [1.413, 1.424] |
| `oil_pressure_loss` (0.3) | 1.341 | 1.492 | 1.113× [1.108, 1.117] |
| `oil_pressure_loss` (0.7) | 1.341 | 1.692 | 1.262× [1.257, 1.267] |

### Figures
- `aerotwin_ml/data/processed/vibration_rpm_trend.png`
- `aerotwin_ml/data/processed/vibration_distributions_and_faults.png`
- `aerotwin_ml/data/processed/vibration_env_effects.png`

## 4. Verdict: **PARTIAL**

- **RPM trend direction & relative slope match reasonably:** Healthy real vibration increases monotonically from `1000` to `2000 RPM` by **`+26.5%`** (`Ch3` with outliers) / **`+22.9%`** (`Ch3 <= 3 g`), and **`+22.7%` / `+23.2%`** on `Ch1` / `Ch2`. The AeroTwin simulator increases by **`+28.7%` per +1000 RPM** above its `2200 RPM` idle baseline (`2200 → 3200 RPM`).
- **Inconsistent faulty/healthy broadband RMS separation in real data:** Real `Ch3` faulty/healthy median ratio is `1.233×` at `1000 RPM`, `1.010×` at `1500 RPM`, and drops below 1 (`0.916×`, or `0.930×` without outliers) at `2000 RPM` because healthy `2000 RPM` runs exhibited strong structural resonances. Broadband recording-level `G RMS` alone does not cleanly separate faulty from healthy bearings across speeds in this dataset.
- **Unmodelled environmental drift:** Real healthy `Ch3` exhibits modest positive correlation with chamber temperature (`rho ≈ 0.19–0.25`) and humidity (`rho ≈ 0.14–0.20`), whereas simulator `vibration_g` has zero ambient temperature or humidity sensitivity.

## 5. Limitations

- **Different engine:** 658 cc 3-cylinder automotive DOHC engine vs. simulated Rotax 914/915-class turbocharged aero piston engine.
- **Non-overlapping RPM ranges:** Real data is `1000–2000 RPM` vs. simulator `2200–5800 RPM` (`GROUND` `2740 RPM`, `CRUISE` `4180 RPM`).
- **Different sensors & test rig:** Tri-axial accelerometer on bearing housing under a continuous `0.5 G RMS` MIL-STD-810G shaker profile (`10–500 Hz`), stored as recording-level `G RMS` summaries only (no raw time-series waveforms).
- **Different fault physics:** Bearing faults only (binary healthy/faulty); none of AeroTwin's 8 engine fault classes (`misfire_condition`, `overheating_trend`, etc.) are validated by this dataset.

## 6. Recommendation

**Leave the simulator parameters unchanged (do NOT run B5 recalibration).** The normalized vibration-vs-RPM slope in the simulator (`+28.7% / 1000 RPM`) already aligns closely in direction and magnitude with the real dataset (`+22.7%` to `+26.5% / 1000 RPM` across Ch1/Ch2/Ch3 in ALL). Refitting simulator `vibration_base`, `vibration_gain`, or noise to absolute `G RMS` from a `658 cc` car engine on a `0.5 G RMS` shaker at `1000–2000 RPM` would distort the Rotax-class simulator without physical justification.
