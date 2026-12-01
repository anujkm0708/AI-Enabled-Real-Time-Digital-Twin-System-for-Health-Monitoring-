# Fault Classifier Evaluation Report

## 1. Mission-Grouped Cross-Validation (`GroupKFold(n_splits=5)` on `mission_id`)

Note on `aerotwin_dataset.csv`: the dataset contains 50 missions (25 healthy, 25 faulty). Because faulty missions were sampled uniformly at random across 8 fault classes, `injector_abnormality` and `lubrication_degradation` appear in only 1 mission each in this CSV. Any strict mission-grouped split therefore has 0 training rows for a 1-mission class when that mission is held out.

### Before: Old Severity Filter (`fault_severity > 0.6`)
- Rows: `70646`, Missions: `50`
- **Macro F1 (all 9 classes):** `0.2821`
- **Macro F1 (7 multi-mission classes, >=2 missions):** `0.5078`
- **Accuracy:** `0.9267`

| Class | Missions | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|
| `combustion_instability` | 2 | 0.0000 | 0.0000 | 0.0000 | 1412 |
| `cooling_degradation` | 1 | 0.0000 | 0.0000 | 0.0000 | 761 |
| `injector_abnormality` | 1 | 0.0000 | 0.0000 | 0.0000 | 735 |
| `lubrication_degradation` | 1 | 0.0000 | 0.0000 | 0.0000 | 797 |
| `misfire_condition` | 2 | 0.5227 | 0.9910 | 0.6844 | 1219 |
| `none` | 50 | 0.9792 | 1.0000 | 0.9895 | 61441 |
| `oil_pressure_loss` | 2 | 0.0000 | 0.0000 | 0.0000 | 1049 |
| `overheating_trend` | 5 | 0.7840 | 0.9654 | 0.8653 | 2918 |
| `sensor_drift` | 1 | 0.0000 | 0.0000 | 0.0000 | 314 |

Confusion Matrix:

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 0 | 0 | 56 | 0 | 704 | 652 | 0 | 0 | 0 |
| cooling_degradation | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 761 | 0 |
| injector_abnormality | 0 | 0 | 0 | 0 | 399 | 336 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 0 | 0 | 0 | 782 | 15 | 0 |
| misfire_condition | 11 | 0 | 0 | 0 | 1208 | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 61441 | 0 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 1049 | 0 | 0 | 0 | 0 | 0 |
| overheating_trend | 0 | 101 | 0 | 0 | 0 | 0 | 0 | 2817 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 314 | 0 | 0 | 0 |

### After: Updated Severity Filter (`fault_severity >= 0.15`)
- Rows: `77376`, Missions: `50`
- **Macro F1 (all 9 classes):** `0.6967`
- **Macro F1 (7 multi-mission classes, >=2 missions):** `0.8957`
- **Accuracy:** `0.9685`

| Class | Missions | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|
| `combustion_instability` | 4 | 0.8096 | 0.9606 | 0.8786 | 2310 |
| `cooling_degradation` | 2 | 0.9969 | 0.5643 | 0.7206 | 1696 |
| `injector_abnormality` | 1 | 0.0000 | 0.0000 | 0.0000 | 748 |
| `lubrication_degradation` | 1 | 0.0000 | 0.0000 | 0.0000 | 808 |
| `misfire_condition` | 4 | 0.8840 | 0.9883 | 0.9332 | 2737 |
| `none` | 50 | 0.9998 | 0.9997 | 0.9997 | 61441 |
| `oil_pressure_loss` | 3 | 0.6746 | 0.9994 | 0.8055 | 1676 |
| `overheating_trend` | 8 | 0.8736 | 0.9996 | 0.9324 | 5104 |
| `sensor_drift` | 2 | 1.0000 | 1.0000 | 1.0000 | 856 |

Confusion Matrix:

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 2219 | 0 | 0 | 0 | 86 | 5 | 0 | 0 | 0 |
| cooling_degradation | 0 | 957 | 0 | 0 | 0 | 1 | 0 | 738 | 0 |
| injector_abnormality | 473 | 0 | 0 | 0 | 269 | 6 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 0 | 0 | 0 | 808 | 0 | 0 |
| misfire_condition | 31 | 0 | 0 | 0 | 2705 | 1 | 0 | 0 | 0 |
| none | 18 | 1 | 0 | 0 | 0 | 61422 | 0 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 0 | 0 | 1 | 1675 | 0 | 0 |
| overheating_trend | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 5102 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 856 |

## 2. Unseen-Mission Stress Evaluation (Severities 0.2–1.0, Multi-Seed, Multi-Altitude, Heavier Noise)

Evaluated on fresh simulated missions (3 seeds x 3 altitudes [0, 10k, 20k ft] x 3 ambient temps [-5, 25, 40 C] x 8 fault types x 5 severities [0.2, 0.3, 0.5, 0.7, 1.0]).

| Model | Noise | Macro F1 | Healthy Spec. | Sev 0.2 Acc | Sev 0.3 Acc | Sev 0.5 Acc | Sev 0.7 Acc | Sev 1.0 Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Before (`> 0.6`) | 1.0x | 0.6501 | 1.0000 | 0.020 | 0.123 | 0.752 | 0.989 | 0.875 |
| Before (`> 0.6`) | 2.0x | 0.6727 | 1.0000 | 0.057 | 0.203 | 0.791 | 0.987 | 0.877 |
| After (`>= 0.15`) | 1.0x | 0.8883 | 1.0000 | 0.581 | 0.835 | 0.958 | 0.963 | 0.999 |
| After (`>= 0.15`) | 2.0x | 0.8790 | 1.0000 | 0.597 | 0.797 | 0.941 | 0.971 | 0.983 |

- **Full-mission healthy false-positive rate** (5 seeds x 3 altitudes, post-60s warm-up, all flight phases): Before = `0.0000%`, After = `0.0492%`

### Per-Class Unseen-Mission Breakdown (After, 1.0x Noise, All 5 Severities)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `combustion_instability` | 0.7965 | 0.9600 | 0.8706 | 1125 |
| `cooling_degradation` | 0.9697 | 0.8542 | 0.9083 | 1125 |
| `injector_abnormality` | 0.9989 | 0.8222 | 0.9020 | 1125 |
| `lubrication_degradation` | 1.0000 | 0.5796 | 0.7338 | 1125 |
| `misfire_condition` | 0.9965 | 0.7582 | 0.8612 | 1125 |
| `none` | 0.8611 | 1.0000 | 0.9254 | 2400 |
| `oil_pressure_loss` | 0.7196 | 0.9991 | 0.8366 | 1125 |
| `overheating_trend` | 0.9485 | 0.9653 | 0.9568 | 1125 |
| `sensor_drift` | 1.0000 | 1.0000 | 1.0000 | 1125 |

Confusion Matrix (After, 1.0x Noise):

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 1080 | 0 | 1 | 0 | 3 | 41 | 0 | 0 | 0 |
| cooling_degradation | 0 | 961 | 0 | 0 | 0 | 105 | 0 | 59 | 0 |
| injector_abnormality | 4 | 0 | 925 | 0 | 0 | 196 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 652 | 0 | 35 | 438 | 0 | 0 |
| misfire_condition | 272 | 0 | 0 | 0 | 853 | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 2400 | 0 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 0 | 0 | 1 | 1124 | 0 | 0 |
| overheating_trend | 0 | 30 | 0 | 0 | 0 | 9 | 0 | 1086 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1125 |
