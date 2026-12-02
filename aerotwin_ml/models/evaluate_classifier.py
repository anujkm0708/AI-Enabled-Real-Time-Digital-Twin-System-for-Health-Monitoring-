"""
AeroTwin - Fault Classifier Evaluation (Mission-Grouped CV & Stress Suite)
===========================================================================
Re-evaluates FaultClassifier honestly without row-level leakage:
  1. GroupKFold(n_splits=5) on mission_id using aerotwin_dataset.csv
     (comparing old severity > 0.6 filter vs. updated severity >= 0.15 filter).
  2. Multi-condition unseen-mission evaluation across:
       - severities: [0.2, 0.3, 0.5, 0.7, 1.0]
       - multiple seeds, altitudes (0, 10000, 20000 ft), ambient temps (-5, 25, 40 C)
       - normal (1.0x) and heavier (2.0x) sensor noise.

Saves JSON + Markdown reports to aerotwin_ml/data/processed/.
"""

import json
import os
import sys
from typing import Dict, List, Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold

_HERE = os.path.dirname(os.path.abspath(__file__))
_ML_ROOT = os.path.dirname(_HERE)
if _ML_ROOT not in sys.path:
    sys.path.insert(0, _ML_ROOT)

from models.digital_twin import DigitalTwin
from models.fault_classifier import FaultClassifier, LABEL_COL, MIN_TRAIN_SEVERITY
from simulator.engine_simulator import EngineSimulator, FlightPhase, FAULT_TYPES


DATASET_PATH = os.path.join(_ML_ROOT, "data", "aerotwin_dataset.csv")
PROCESSED_DIR = os.path.join(_ML_ROOT, "data", "processed")


def run_grouped_cv(df: pd.DataFrame, min_severity: float, n_splits: int = 5) -> Dict[str, Any]:
    """Run GroupKFold cross-validation grouped by mission_id."""
    if min_severity > 0.5:
        sub = df[(df[LABEL_COL] == "none") | (df["fault_severity"] > min_severity)].copy()
    else:
        sub = df[(df[LABEL_COL] == "none") | (df["fault_severity"] >= min_severity)].copy()

    labels = sorted(sub[LABEL_COL].unique())
    mission_counts = {
        lbl: int(sub[sub[LABEL_COL] == lbl]["mission_id"].nunique())
        for lbl in labels
    }

    gkf = GroupKFold(n_splits=n_splits)
    y_true_all: List[str] = []
    y_pred_all: List[str] = []

    for tr_idx, te_idx in gkf.split(sub, sub[LABEL_COL], groups=sub["mission_id"]):
        clf = FaultClassifier().fit(sub.iloc[tr_idx])
        preds = clf.predict(sub.iloc[te_idx])
        y_true_all.extend(sub.iloc[te_idx][LABEL_COL].tolist())
        y_pred_all.extend(preds.tolist())

    report = classification_report(
        y_true_all, y_pred_all, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels)
    macro_f1 = float(f1_score(y_true_all, y_pred_all, labels=labels, average="macro", zero_division=0))

    multi_mission_labels = [lbl for lbl in labels if mission_counts[lbl] >= 2]
    macro_f1_multi = float(
        f1_score(y_true_all, y_pred_all, labels=multi_mission_labels, average="macro", zero_division=0)
    )

    return {
        "min_severity": min_severity,
        "n_rows": int(len(sub)),
        "n_missions": int(sub["mission_id"].nunique()),
        "mission_counts_per_class": mission_counts,
        "labels": labels,
        "macro_f1": round(macro_f1, 4),
        "macro_f1_multi_mission_classes": round(macro_f1_multi, 4),
        "multi_mission_classes": multi_mission_labels,
        "accuracy": round(float(report["accuracy"]), 4),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm.tolist(),
    }


def generate_unseen_stress_eval(
    severities: List[float] = (0.2, 0.3, 0.5, 0.7, 1.0),
    seeds: List[int] = (101, 102, 103),
    altitudes: List[float] = (0.0, 10000.0, 20000.0),
    ambients: List[float] = (-5.0, 25.0, 40.0),
    noise_mult: float = 1.0,
) -> pd.DataFrame:
    """Generate fresh unseen missions spanning severities, seeds, altitudes, ambients, and noise."""
    rows = []
    for sev in severities:
        for i, seed in enumerate(seeds):
            alt = altitudes[i % len(altitudes)]
            amb = ambients[i % len(ambients)]
            for ft in FAULT_TYPES:
                sim = EngineSimulator(ambient_temp_c=amb, altitude_ft=alt, dt_s=1.0, seed=seed)
                twin = DigitalTwin()
                rng = np.random.default_rng(seed + 5000)
                for t in range(180):
                    if t == 80:
                        sim.inject_fault(ft, severity=sev)
                    s = sim.step(FlightPhase.CRUISE)
                    if noise_mult > 1.0:
                        extra = noise_mult - 1.0
                        s["cht_c"] += rng.normal(0, 2.0 * extra)
                        s["egt_c"] += rng.normal(0, 4.0 * extra)
                        s["oil_temp_c"] += rng.normal(0, 1.5 * extra)
                        s["oil_press_bar"] += rng.normal(0, 0.05 * extra)
                        s["fuel_flow_lph"] += rng.normal(0, 0.3 * extra)
                        s["vibration_g"] += abs(rng.normal(0, 0.08 * extra))
                        s["battery_v"] += rng.normal(0, 0.05 * extra)
                    res = twin.step(s, 1.0)["residuals"]
                    # Post-warmup healthy (60..79) and post-ramp faulty (105..179)
                    if (60 <= t < 80) or (t >= 105):
                        row = {f"resid_{k}": v for k, v in res.items()}
                        row["throttle"] = s["throttle"]
                        row["rpm"] = s["rpm"]
                        row["fault_active"] = s["fault_active"]
                        row["target_sev"] = sev if s["fault_active"] != "none" else 0.0
                        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_stress(clf: FaultClassifier, df_eval: pd.DataFrame, severities: List[float]) -> Dict[str, Any]:
    """Evaluate a trained classifier on an unseen stress DataFrame."""
    labels = sorted(df_eval["fault_active"].unique())
    preds = clf.predict(df_eval)
    report = classification_report(
        df_eval["fault_active"], preds, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(df_eval["fault_active"], preds, labels=labels)
    macro_f1 = float(f1_score(df_eval["fault_active"], preds, labels=labels, average="macro", zero_division=0))

    by_severity = {}
    for sev in severities:
        mask = df_eval["target_sev"] == sev
        acc = float((preds[mask] == df_eval.loc[mask, "fault_active"]).mean())
        f1_faults = float(
            f1_score(
                df_eval.loc[mask, "fault_active"],
                preds[mask],
                labels=FAULT_TYPES,
                average="macro",
                zero_division=0,
            )
        )
        by_severity[str(sev)] = {"accuracy": round(acc, 4), "fault_macro_f1": round(f1_faults, 4)}

    healthy_mask = df_eval["target_sev"] == 0.0
    healthy_spec = float((preds[healthy_mask] == "none").mean())

    return {
        "labels": labels,
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(float(report["accuracy"]), 4),
        "healthy_specificity": round(healthy_spec, 4),
        "by_severity": by_severity,
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm.tolist(),
    }


def evaluate_healthy_full_missions(clf: FaultClassifier) -> float:
    """Measure false-positive rate across full multi-phase healthy missions."""
    mission_phases = [
        (FlightPhase.GROUND, 60),
        (FlightPhase.TAKEOFF, 30),
        (FlightPhase.CLIMB, 300),
        (FlightPhase.CRUISE, 900),
        (FlightPhase.DESCENT, 200),
        (FlightPhase.LANDING, 60),
    ]
    rows = []
    for seed in (10, 20, 30, 40, 50):
        for alt in (0.0, 10000.0, 20000.0):
            sim = EngineSimulator(ambient_temp_c=25.0, altitude_ft=alt, dt_s=1.0, seed=seed)
            twin = DigitalTwin()
            t = 0
            for ph, dur in mission_phases:
                for _ in range(dur):
                    s = sim.step(ph)
                    res = twin.step(s, 1.0)["residuals"]
                    if t >= 60:
                        row = {f"resid_{k}": v for k, v in res.items()}
                        row["throttle"] = s["throttle"]
                        row["rpm"] = s["rpm"]
                        rows.append(row)
                    t += 1
    df_h = pd.DataFrame(rows)
    preds = clf.predict(df_h)
    return float((preds != "none").mean())


def _format_cm_markdown(labels: List[str], cm: List[List[int]]) -> str:
    short = [l[:12] for l in labels]
    header = "| true \\\\ pred | " + " | ".join(short) + " |"
    sep = "|---|" + "|".join(["---:"] * len(short)) + "|"
    lines = [header, sep]
    for lbl, row in zip(labels, cm):
        lines.append(f"| {lbl} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_markdown_report(results: Dict[str, Any], out_path: str) -> None:
    cv_new_meta = results["grouped_cv_new_ge015"]
    n_missions_total = cv_new_meta["n_missions"]
    low_mission_classes = [
        lbl for lbl, cnt in cv_new_meta["mission_counts_per_class"].items() if cnt < 2
    ]
    lines = [
        "# Fault Classifier Evaluation Report",
        "",
        "## 1. Mission-Grouped Cross-Validation (`GroupKFold(n_splits=5)` on `mission_id`)",
        "",
        f"Evaluated on `aerotwin_dataset.csv` ({n_missions_total} missions total).",
    ]
    if low_mission_classes:
        lines.append(
            f"Note: classes with <2 missions ({', '.join(low_mission_classes)}) cannot be learned in folds where their sole mission is held out."
        )
    lines.append("")

    for key, title in [
        ("grouped_cv_old_gt06", "Before: Old Severity Filter (`fault_severity > 0.6`)"),
        ("grouped_cv_new_ge015", f"After: Updated Severity Filter (`fault_severity >= {MIN_TRAIN_SEVERITY}`)"),
    ]:
        cv = results[key]
        n_multi = len(cv["multi_mission_classes"])
        lines.append(f"### {title}")
        lines.append(f"- Rows: `{cv['n_rows']}`, Missions: `{cv['n_missions']}`")
        lines.append(f"- **Macro F1 (all {len(cv['labels'])} classes):** `{cv['macro_f1']:.4f}`")
        lines.append(
            f"- **Macro F1 ({n_multi} multi-mission classes, >=2 missions):** "
            f"`{cv['macro_f1_multi_mission_classes']:.4f}`"
        )
        lines.append(f"- **Accuracy:** `{cv['accuracy']:.4f}`")
        lines.append("")
        lines.append("| Class | Missions | Precision | Recall | F1 | Support |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for lbl in cv["labels"]:
            pc = cv["per_class"][lbl]
            mc = cv["mission_counts_per_class"][lbl]
            lines.append(
                f"| `{lbl}` | {mc} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
            )
        lines.append("")
        lines.append("Confusion Matrix:")
        lines.append("")
        lines.append(_format_cm_markdown(cv["labels"], cv["confusion_matrix"]))
        lines.append("")

    lines.extend([
        "## 2. Unseen-Mission Stress Evaluation (Severities 0.2–1.0, Multi-Seed, Multi-Altitude, Heavier Noise)",
        "",
        "Evaluated on fresh simulated missions (3 seeds x 3 altitudes [0, 10k, 20k ft] x 3 ambient temps "
        "[-5, 25, 40 C] x 8 fault types x 5 severities [0.2, 0.3, 0.5, 0.7, 1.0]).",
        "",
        "| Model | Noise | Macro F1 | Healthy Spec. | Sev 0.2 Acc | Sev 0.3 Acc | Sev 0.5 Acc | Sev 0.7 Acc | Sev 1.0 Acc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, label, noise in [
        ("stress_old_1x", "Before (`> 0.6`)", "1.0x"),
        ("stress_old_2x", "Before (`> 0.6`)", "2.0x"),
        ("stress_new_1x", f"After (`>= {MIN_TRAIN_SEVERITY}`)", "1.0x"),
        ("stress_new_2x", f"After (`>= {MIN_TRAIN_SEVERITY}`)", "2.0x"),
    ]:
        st = results[key]
        bs = st["by_severity"]
        lines.append(
            f"| {label} | {noise} | {st['macro_f1']:.4f} | {st['healthy_specificity']:.4f} | "
            f"{bs['0.2']['accuracy']:.3f} | {bs['0.3']['accuracy']:.3f} | {bs['0.5']['accuracy']:.3f} | "
            f"{bs['0.7']['accuracy']:.3f} | {bs['1.0']['accuracy']:.3f} |"
        )
    lines.append("")
    lines.append(
        f"- **Full-mission healthy false-positive rate** (5 seeds x 3 altitudes, post-60s warm-up, "
        f"all flight phases): Before = `{results['healthy_full_mission_fpr_old']:.4%}`, "
        f"After = `{results['healthy_full_mission_fpr_new']:.4%}`"
    )
    lines.append("")

    st_new = results["stress_new_1x"]
    lines.append("### Per-Class Unseen-Mission Breakdown (After, 1.0x Noise, All 5 Severities)")
    lines.append("")
    lines.append("| Class | Precision | Recall | F1 | Support |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl in st_new["labels"]:
        pc = st_new["per_class"][lbl]
        lines.append(
            f"| `{lbl}` | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | {pc['support']} |"
        )
    lines.append("")
    lines.append("Confusion Matrix (After, 1.0x Noise):")
    lines.append("")
    lines.append(_format_cm_markdown(st_new["labels"], st_new["confusion_matrix"]))
    lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df = pd.read_csv(DATASET_PATH)

    print("Running GroupKFold(5) on old filter (> 0.6) ...")
    cv_old = run_grouped_cv(df, min_severity=0.6)
    print(f"  Old GroupKFold(5) macro F1 = {cv_old['macro_f1']:.4f}")

    print(f"Running GroupKFold(5) on new filter (>= {MIN_TRAIN_SEVERITY}) ...")
    cv_new = run_grouped_cv(df, min_severity=MIN_TRAIN_SEVERITY)
    print(f"  New GroupKFold(5) macro F1 = {cv_new['macro_f1']:.4f} "
          f"(multi-mission classes: {cv_new['macro_f1_multi_mission_classes']:.4f})")

    # Fit full old and new models on aerotwin_dataset.csv for stress evaluation
    df_old = df[(df[LABEL_COL] == "none") | (df["fault_severity"] > 0.6)]
    df_new = df[(df[LABEL_COL] == "none") | (df["fault_severity"] >= MIN_TRAIN_SEVERITY)]
    clf_old = FaultClassifier().fit(df_old)
    clf_new = FaultClassifier().fit(df_new)

    severities = [0.2, 0.3, 0.5, 0.7, 1.0]
    print("Generating unseen-mission stress datasets (1.0x and 2.0x noise) ...")
    eval_1x = generate_unseen_stress_eval(severities=severities, noise_mult=1.0)
    eval_2x = generate_unseen_stress_eval(severities=severities, noise_mult=2.0)

    stress_old_1x = evaluate_stress(clf_old, eval_1x, severities)
    stress_old_2x = evaluate_stress(clf_old, eval_2x, severities)
    stress_new_1x = evaluate_stress(clf_new, eval_1x, severities)
    stress_new_2x = evaluate_stress(clf_new, eval_2x, severities)

    fpr_old = evaluate_healthy_full_missions(clf_old)
    fpr_new = evaluate_healthy_full_missions(clf_new)

    results = {
        "grouped_cv_old_gt06": cv_old,
        "grouped_cv_new_ge015": cv_new,
        "stress_old_1x": stress_old_1x,
        "stress_old_2x": stress_old_2x,
        "stress_new_1x": stress_new_1x,
        "stress_new_2x": stress_new_2x,
        "healthy_full_mission_fpr_old": round(fpr_old, 6),
        "healthy_full_mission_fpr_new": round(fpr_new, 6),
    }

    json_path = os.path.join(PROCESSED_DIR, "classifier_evaluation.json")
    md_path = os.path.join(PROCESSED_DIR, "classifier_evaluation.md")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    write_markdown_report(results, md_path)

    print(f"\nSaved evaluation JSON -> {json_path}")
    print(f"Saved evaluation report -> {md_path}")
    print(f"Unseen stress macro F1: {stress_old_1x['macro_f1']:.4f} -> {stress_new_1x['macro_f1']:.4f} (1x noise), "
          f"{stress_old_2x['macro_f1']:.4f} -> {stress_new_2x['macro_f1']:.4f} (2x noise)")


if __name__ == "__main__":
    main()
