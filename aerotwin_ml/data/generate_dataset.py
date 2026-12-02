"""
AeroTwin - Dataset Generator (v2)
==================================
Runs many simulated missions (healthy + fault-injected) through the
simulator + digital twin, computes residuals, and saves a labeled
dataset for training the anomaly detector, fault classifier, and RUL model.

v2 changes
----------
- Instantiates a fresh DigitalTwin per mission and calls twin.step(sample, 1.0)
  instead of the deprecated compute_residuals() wrapper.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from simulator.engine_simulator import EngineSimulator, FlightPhase, FAULT_TYPES
from models.digital_twin import DigitalTwin, RESIDUAL_FIELDS

MISSION_PHASE_SEQUENCE = [
    (FlightPhase.GROUND, 60), (FlightPhase.TAKEOFF, 30), (FlightPhase.CLIMB, 300),
    (FlightPhase.CRUISE, 900), (FlightPhase.DESCENT, 200), (FlightPhase.LANDING, 60),
]


def run_mission(
    mission_id: int,
    inject_fault: bool,
    rng: np.random.Generator,
    fault_type: str = None,
    severity: float = None,
) -> pd.DataFrame:
    ambient = float(rng.uniform(-5, 40))
    altitude = float(rng.uniform(0, 20000))
    sim = EngineSimulator(ambient_temp_c=ambient, altitude_ft=altitude, dt_s=1.0,
                           seed=int(rng.integers(0, 1_000_000)))

    # Fresh DigitalTwin per mission (Problem 2)
    twin = DigitalTwin()

    fault_start_frac = float(rng.uniform(0.4, 0.8))
    if inject_fault:
        if fault_type is None:
            fault_type = str(rng.choice(FAULT_TYPES))
        if severity is None:
            severity = float(rng.uniform(0.2, 1.0))

    total_duration = sum(d for _, d in MISSION_PHASE_SEQUENCE)
    fault_start_t = fault_start_frac * total_duration

    rows = []
    for phase, duration in MISSION_PHASE_SEQUENCE:
        for _ in range(duration):
            if inject_fault and sim.fault.fault_type is None and sim.state.elapsed_s >= fault_start_t:
                sim.inject_fault(fault_type, severity=float(severity))
            sample = sim.step(phase, throttle_override=phase and PHASE_JITTER(phase, rng))
            # Use DigitalTwin.step (dt=1.0) — fresh twin per mission (Problem 2)
            twin_result = twin.step(sample, 1.0)
            residuals = twin_result["residuals"]
            row = {**sample, **{f"resid_{k}": v for k, v in residuals.items()}}
            row["mission_id"] = mission_id
            rows.append(row)
    return pd.DataFrame(rows)


def PHASE_JITTER(phase, rng):
    from simulator.engine_simulator import PHASE_PROFILE
    base = PHASE_PROFILE[phase]["throttle"]
    return float(np.clip(base + rng.normal(0, 0.04), 0.05, 1.0))


def generate(n_healthy=25, n_per_fault=10, seed=7, out_path="data/aerotwin_dataset.csv"):
    rng = np.random.default_rng(seed)
    dfs = []
    mid = 0
    for _ in range(n_healthy):
        dfs.append(run_mission(mid, inject_fault=False, rng=rng)); mid += 1
    for ft in FAULT_TYPES:
        severities = rng.permutation(np.linspace(0.2, 1.0, n_per_fault))
        for sev in severities:
            dfs.append(
                run_mission(mid, inject_fault=True, rng=rng, fault_type=ft, severity=float(sev))
            )
            mid += 1
    full = pd.concat(dfs, ignore_index=True)
    full.to_csv(out_path, index=False)
    print(f"Generated {len(full)} rows across {mid} missions → {out_path}")
    print(full["fault_active"].value_counts())
    return full


if __name__ == "__main__":
    generate()
