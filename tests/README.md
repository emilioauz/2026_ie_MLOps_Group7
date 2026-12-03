# tests/  [Automated tests, from stage 2]

- **Purpose:** prove each module does its one job, every time code changes
- **Convention:** one test file per module: `src/clean_data.py` -> `tests/test_clean_data.py`
- **Run:** `pytest` from the repo root. CI (`.github/workflows/ci.yml`) runs it on every Pull Request
- **Offline:** `conftest.py` switches MLflow off (and offers an in-memory fake MLflow server) and builds synthetic campaigns; tests never read the real CSV
