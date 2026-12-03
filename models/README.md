# models/  [Trained model, generated]

- **Purpose:** holds the saved model, `model.joblib`: preprocessing + random forest + its shortlist cutoff
- **Written by:** `src/main.py`, only after the model passes the quality gate (through `utils.py`)
- **Read by:** the batch step of `src/main.py` and the API (`src/api.py`); the release image bakes one in
- **Key idea:** ONE file with preprocessing, model and cutoff together, so training and serving cannot drift apart
- **Git:** ignored. Versions live in the MLflow model registry on DagsHub (`kickstarter_success_model` version N, alias `prod` = next release)
