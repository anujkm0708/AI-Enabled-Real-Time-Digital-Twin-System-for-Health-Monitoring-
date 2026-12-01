"""
AeroTwin - Fault Classification Model
========================================
Answers: "Given an anomaly, WHAT specifically is wrong?"

Random Forest classifier trained on labeled fault-injection runs from the
simulator. Distinguishes: sensor_drift, overheating_trend, oil_pressure_loss,
misfire_condition, or none (healthy).
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

FEATURE_COLS = ["resid_cht_c", "resid_egt_c", "resid_oil_temp_c", "resid_oil_press_bar",
                "resid_fuel_flow_lph", "resid_vibration_g", "resid_battery_v",
                "throttle", "rpm"]
LABEL_COL = "fault_active"


class FaultClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
        self.classes_ = None

    def fit(self, df: pd.DataFrame):
        X = df[FEATURE_COLS]
        y = df[LABEL_COL]
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self

    def predict(self, df: pd.DataFrame):
        return self.model.predict(df[FEATURE_COLS])

    def predict_proba(self, df: pd.DataFrame):
        return self.model.predict_proba(df[FEATURE_COLS])

    def feature_importances(self):
        return dict(zip(FEATURE_COLS, self.model.feature_importances_))

    def save(self, path="models/artifacts/fault_classifier.joblib"):
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path="models/artifacts/fault_classifier.joblib"):
        obj = cls()
        obj.model = joblib.load(path)
        obj.classes_ = obj.model.classes_
        return obj


MIN_TRAIN_SEVERITY = 0.15


if __name__ == "__main__":
    import os
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import f1_score

    os.makedirs("models/artifacts", exist_ok=True)
    df = pd.read_csv("data/aerotwin_dataset.csv")

    # Include low-severity fault samples (>= 0.15) so early/weak faults are learned;
    # exclude only the earliest ramp-in ticks (< 0.15, first ~3 s of the 20 s ramp)
    # where perturbations are still within normal ~1-2 sigma sensor noise.
    df_clean = df[(df["fault_active"] == "none") | (df.get("fault_severity", 0) >= MIN_TRAIN_SEVERITY)]

    # Mission-grouped 5-fold CV (never random row splits)
    gkf = GroupKFold(n_splits=5)
    cv_true, cv_pred = [], []
    for tr_idx, te_idx in gkf.split(df_clean, df_clean[LABEL_COL], groups=df_clean["mission_id"]):
        fold_clf = FaultClassifier().fit(df_clean.iloc[tr_idx])
        cv_true.extend(df_clean.iloc[te_idx][LABEL_COL])
        cv_pred.extend(fold_clf.predict(df_clean.iloc[te_idx]))

    labels = sorted(df_clean[LABEL_COL].unique())
    macro_f1 = f1_score(cv_true, cv_pred, labels=labels, average="macro", zero_division=0)
    print(f"GroupKFold(5) Macro F1 (min_sev={MIN_TRAIN_SEVERITY}): {macro_f1:.4f}")
    print(classification_report(cv_true, cv_pred, labels=labels, zero_division=0))

    # Fit final production artifact on all filtered missions so every class is represented
    clf = FaultClassifier().fit(df_clean)
    clf.save()
    print("\nFeature importances:")
    for feat, imp in sorted(clf.feature_importances().items(), key=lambda x: -x[1]):
        print(f"  {feat:25s} {imp:.3f}")
