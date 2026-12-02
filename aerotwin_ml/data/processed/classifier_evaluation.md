# Fault Classifier Evaluation Report

## 1. Mission-Grouped Cross-Validation (`GroupKFold(n_splits=5)` on `mission_id`)

Evaluated on `aerotwin_dataset.csv` (105 missions total).

### Before: Old Severity Filter (`fault_severity > 0.6`)
- Rows: `136790`, Missions: `105`
- **Macro F1 (all 9 classes):** `0.9833`
- **Macro F1 (9 multi-mission classes, >=2 missions):** `0.9833`
- **Accuracy:** `0.9964`

| Class | Missions | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|
| `combustion_instability` | 5 | 0.9993 | 1.0000 | 0.9997 | 2904 |
| `cooling_degradation` | 5 | 1.0000 | 1.0000 | 1.0000 | 3363 |
| `injector_abnormality` | 5 | 1.0000 | 1.0000 | 1.0000 | 2832 |
| `lubrication_degradation` | 5 | 0.8569 | 1.0000 | 0.9230 | 2905 |
| `misfire_condition` | 5 | 1.0000 | 0.9993 | 0.9997 | 3062 |
| `none` | 105 | 1.0000 | 1.0000 | 1.0000 | 111805 |
| `oil_pressure_loss` | 5 | 1.0000 | 0.8649 | 0.9276 | 3590 |
| `overheating_trend` | 5 | 1.0000 | 1.0000 | 1.0000 | 2786 |
| `sensor_drift` | 5 | 1.0000 | 1.0000 | 1.0000 | 3543 |

Confusion Matrix:

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 2904 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cooling_degradation | 0 | 3363 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| injector_abnormality | 0 | 0 | 2832 | 0 | 0 | 0 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 2905 | 0 | 0 | 0 | 0 | 0 |
| misfire_condition | 2 | 0 | 0 | 0 | 3060 | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 111805 | 0 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 485 | 0 | 0 | 3105 | 0 | 0 |
| overheating_trend | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2786 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3543 |

### After: Updated Severity Filter (`fault_severity >= 0.15`)
- Rows: `162206`, Missions: `105`
- **Macro F1 (all 9 classes):** `0.9419`
- **Macro F1 (9 multi-mission classes, >=2 missions):** `0.9419`
- **Accuracy:** `0.9766`

| Class | Missions | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|
| `combustion_instability` | 10 | 0.8602 | 0.9575 | 0.9063 | 6523 |
| `cooling_degradation` | 10 | 0.9424 | 0.9572 | 0.9497 | 6978 |
| `injector_abnormality` | 10 | 0.9962 | 0.9569 | 0.9762 | 6075 |
| `lubrication_degradation` | 10 | 0.8666 | 0.9180 | 0.8916 | 6490 |
| `misfire_condition` | 10 | 0.9773 | 0.8841 | 0.9284 | 6185 |
| `none` | 105 | 0.9939 | 0.9974 | 0.9956 | 111805 |
| `oil_pressure_loss` | 10 | 0.9107 | 0.8410 | 0.8745 | 6354 |
| `overheating_trend` | 10 | 0.9827 | 0.9288 | 0.9550 | 5688 |
| `sensor_drift` | 10 | 1.0000 | 1.0000 | 1.0000 | 6108 |

Confusion Matrix:

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 6246 | 0 | 2 | 0 | 127 | 148 | 0 | 0 | 0 |
| cooling_degradation | 0 | 6679 | 0 | 0 | 0 | 206 | 0 | 93 | 0 |
| injector_abnormality | 35 | 0 | 5813 | 0 | 0 | 227 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 5958 | 0 | 15 | 517 | 0 | 0 |
| misfire_condition | 717 | 0 | 0 | 0 | 5468 | 0 | 0 | 0 | 0 |
| none | 263 | 8 | 20 | 0 | 0 | 111512 | 2 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 917 | 0 | 93 | 5344 | 0 | 0 |
| overheating_trend | 0 | 400 | 0 | 0 | 0 | 0 | 5 | 5283 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6108 |

## 2. Unseen-Mission Stress Evaluation (Severities 0.2–1.0, Multi-Seed, Multi-Altitude, Heavier Noise)

Evaluated on fresh simulated missions (3 seeds x 3 altitudes [0, 10k, 20k ft] x 3 ambient temps [-5, 25, 40 C] x 8 fault types x 5 severities [0.2, 0.3, 0.5, 0.7, 1.0]).

| Model | Noise | Macro F1 | Healthy Spec. | Sev 0.2 Acc | Sev 0.3 Acc | Sev 0.5 Acc | Sev 0.7 Acc | Sev 1.0 Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Before (`> 0.6`) | 1.0x | 0.7003 | 1.0000 | 0.023 | 0.176 | 0.836 | 1.000 | 1.000 |
| Before (`> 0.6`) | 2.0x | 0.7256 | 1.0000 | 0.059 | 0.292 | 0.861 | 0.998 | 0.997 |
| After (`>= 0.15`) | 1.0x | 0.9788 | 1.0000 | 0.901 | 0.983 | 0.996 | 0.999 | 0.999 |
| After (`>= 0.15`) | 2.0x | 0.9299 | 0.9500 | 0.759 | 0.907 | 0.975 | 0.989 | 0.988 |

- **Full-mission healthy false-positive rate** (5 seeds x 3 altitudes, post-60s warm-up, all flight phases): Before = `0.0000%`, After = `0.3937%`

### Per-Class Unseen-Mission Breakdown (After, 1.0x Noise, All 5 Severities)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `combustion_instability` | 0.9264 | 0.9840 | 0.9543 | 1125 |
| `cooling_degradation` | 0.9559 | 0.9831 | 0.9693 | 1125 |
| `injector_abnormality` | 1.0000 | 0.9929 | 0.9964 | 1125 |
| `lubrication_degradation` | 0.9954 | 0.9707 | 0.9829 | 1125 |
| `misfire_condition` | 0.9876 | 0.9236 | 0.9545 | 1125 |
| `none` | 0.9881 | 1.0000 | 0.9940 | 2400 |
| `oil_pressure_loss` | 0.9765 | 0.9956 | 0.9859 | 1125 |
| `overheating_trend` | 0.9972 | 0.9529 | 0.9745 | 1125 |
| `sensor_drift` | 0.9947 | 1.0000 | 0.9973 | 1125 |

Confusion Matrix (After, 1.0x Noise):

| true \\ pred | combustion_i | cooling_degr | injector_abn | lubrication_ | misfire_cond | none | oil_pressure | overheating_ | sensor_drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| combustion_instability | 1107 | 0 | 0 | 0 | 13 | 5 | 0 | 0 | 0 |
| cooling_degradation | 0 | 1106 | 0 | 0 | 0 | 10 | 0 | 3 | 6 |
| injector_abnormality | 2 | 0 | 1117 | 0 | 0 | 6 | 0 | 0 | 0 |
| lubrication_degradation | 0 | 0 | 0 | 1092 | 0 | 6 | 27 | 0 | 0 |
| misfire_condition | 86 | 0 | 0 | 0 | 1039 | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 2400 | 0 | 0 | 0 |
| oil_pressure_loss | 0 | 0 | 0 | 5 | 0 | 0 | 1120 | 0 | 0 |
| overheating_trend | 0 | 51 | 0 | 0 | 0 | 2 | 0 | 1072 | 0 |
| sensor_drift | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1125 |
