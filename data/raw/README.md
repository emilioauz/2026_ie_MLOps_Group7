# data/raw/  [Original data, read only]

- **Purpose:** the dataset exactly as received (`ks-projects-201801.csv` from Kaggle)
- **Versioned with:** DVC. Git keeps only the pointer `ks-projects-201801.csv.dvc`; the CSV lives on DagsHub
  (`dvc pull` downloads the version the pointer names)
- **Read by:** `src/load_data.py` and `scripts/prepare_inference.py` (path set in `config.yaml`)
- **Rule:** never edit or re-save these files (that changes the md5). Every run starts from them
- **Git:** the CSV is ignored. Never commit personal or confidential data
