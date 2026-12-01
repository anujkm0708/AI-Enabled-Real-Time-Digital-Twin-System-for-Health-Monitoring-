# AeroTwin Dataset Metadata & Provenance

All datasets used in AeroTwin are strictly separated into three categories and never merged into a single fabricated training table:

1. **Real physical measurements** (`real_measurement`, Category 1)
   - `vibration_dataset.json` — *Vibration Dataset of Main Journal Bearings in Internal Combustion Engines* (`aerotwin_ml/data/external/vibration_dataset/`). Status: awaiting user dataset files for B2 inspection.
2. **Published research / real-conditions synthetic datasets** (`real_conditions_but_synthetic`, Category 2)
   - Reserved for later separate research branches (after B1–B6): EngineFaultDB and NASA N-CMAPSS.
3. **AeroTwin simulator data** (`simulated`, Category 3)
   - `aerotwin_simulator.json` — `aerotwin_ml/data/aerotwin_dataset.csv` (kept at its original path; 77,500 rows across 50 simulated missions at 1 Hz).
