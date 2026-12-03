# data/inference/  [New data to score, generated]

- **Purpose:** new, unlabelled campaigns the trained model has never seen
- **Built by:** the DVC stage `prepare_inference` (`scripts/prepare_inference.py`) from the raw CSV: campaigns
  still `live` in the data, goal of at least 10,000 USD, without the columns only known after a campaign ends
- **Read by:** `src/main.py` (batch scoring), with the same cleaning and validation as the API
- **Git:** ignored. Rebuilt by `dvc repro`, so it always matches the raw data version in Git
