# reports/  [Pipeline outputs, generated]

- **`metrics.json`:** validation and test metrics (ROC AUC, shortlist hit rate, lift, flagged share), the cutoff
  and the gate result. `dvc metrics show` prints it; CI keeps it as evidence
- **`predictions.csv`:** ID, `prediction` (1 = on the shortlist) and `probability` for every new campaign
- **Written by:** `src/main.py` (predictions come from `src/infer.py`)
- **Rule:** keep the ID column so every prediction can be joined back to its source record
