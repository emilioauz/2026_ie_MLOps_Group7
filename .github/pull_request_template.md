## What changed
<!-- Files and functions added or changed, in a few bullets -->

## Why
<!-- Which module, decision or feedback point this serves (see TEAM_BRIEF.md) -->

## How it was tested
<!-- Paste the summary lines of:
     pytest --cov=src --cov-branch --cov-report=term-missing
     flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests scripts
     and, if the pipeline changed, the "Quality gate" line of dvc repro -->

## Checklist
- [ ] Branch is `feature/<topic>`, PR targets `dev` (or `dev` -> `main` for a release)
- [ ] CI checks `lint` and `test-and-build` are green; one teammate approved before merging
- [ ] Function names and inputs match the contract in TEAM_BRIEF.md
- [ ] No hard-coded paths, columns or thresholds (values come from config.yaml)
- [ ] Every `raise` has a test; branch coverage stays at or above 90 %
- [ ] No data, model, log, `.env` or `.dvc/config.local` file in *Files changed*
- [ ] Model change: new `mlflow.run_name`, compared in MLflow on validation, changelog updated
