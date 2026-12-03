[![CI](https://github.com/emilioauz/2026_ie_MLOps_Group7/actions/workflows/ci.yml/badge.svg)](https://github.com/emilioauz/2026_ie_MLOps_Group7/actions/workflows/ci.yml)
[![CD](https://github.com/emilioauz/2026_ie_MLOps_Group7/actions/workflows/deploy.yml/badge.svg)](https://github.com/emilioauz/2026_ie_MLOps_Group7/actions/workflows/deploy.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Docker](https://img.shields.io/badge/Docker-enabled-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Kickstarter Launch-Day Success Predictor (Group 7)

> **Business video (10 min):** [Google Drive folder](https://drive.google.com/drive/folders/1et2iqm8PXPyCWOkO3T4PhNUjGQeDiNf_?usp=sharing)
>
> **Live API:** https://group7-kickstarter-api.onrender.com (try it at [`/docs`](https://group7-kickstarter-api.onrender.com/docs))

**Course:** MLOps Engineering, Master in Business Analytics and Data Science (IE University), fall 2026

**Team:** Emilio, Cedric, Diajeng, Arthur, Minghao (section 13)

## 1. Business case

> Every estimate below is labelled **(estimate)** with its assumption. All other figures come from the frozen notebook
> (`notebooks/Kickstarter_success_Group7.ipynb`) on the Kaggle data, and the live numbers from each run are in
> `reports/metrics.json` and in MLflow on DagsHub.

### 1.1 Stakeholder and pain

**Client.** A small early-stage investor (an angel syndicate or seed fund, with two analysts) that offers creators of
promising Kickstarter campaigns follow-on funding and mentoring. To get the deal, the investor has to contact a creator
**while the campaign is still running**, before other investors notice it. *The client is a realistic scenario we
defined for this course, not a real company.*

**Pain today.** About **270 new campaigns a week** fall inside the investor's scope (122,881 finished campaigns with a
goal of at least 10,000 USD over about 450 weeks, 2009 to early 2018). Reading one campaign page properly takes about
10 minutes **(estimate)**, so screening all of them would cost about **45 analyst hours a week, roughly 1,800 EUR at
40 EUR an hour (estimate)**. Nobody can do that, so today the analysts skim and pick by gut feeling or by a simple rule:

| How the weekly call list is chosen today | Share of called campaigns that succeed |
|---|---|
| Unranked (any campaign in scope) | **28.4 %** |
| Rule of thumb "small goals first" | **37.2 %** |

So **six or seven calls out of ten go to campaigns that fail**, and good campaigns are found too late or not at all.

**How ready the client is.** No data team and no servers; the analysts use spreadsheets and a browser. So we deliver
what they can use without new skills: a ranked weekly CSV and a web page (`/docs`) that scores a campaign in a second.
Group 7 runs the pipeline, the model registry and the releases.

### 1.2 Decision, data and model

- **Decision.** Every week: which new campaigns do the analysts contact first?
- **Data.** Kaggle *Kickstarter Projects* (kemical), `ks-projects-201801.csv`, 378,661 campaigns, versioned with DVC
  on DagsHub. **Scope:** finished campaigns (`successful` or `failed`) launched from 2009, goal at least 10,000 USD:
  122,881 campaigns, 28.4 % successful.
- **Target.** `success` = 1 if the campaign reached its goal, 0 if it failed.
- **Inputs.** Only what is visible on launch day: goal in USD, campaign length, launch month and year, words in the
  title, category, main category and country. Pledged amounts and backers are only known at the end and would leak the
  outcome: they are dropped, the validation step stops the run if one is present, and the API rejects them.
- **Model.** Random forest, chosen in the notebook by a rule fixed before seeing results (best validation ROC AUC:
  random forest 0.737, logistic regression 0.717, decision tree 0.711).

### 1.3 Metric, quality gate and business KPI

| Item | Value (identical in `config.yaml`, this README and our video) |
|---|---|
| Metric | **ROC AUC** (`roc_auc`), validation split; the model is tuned on the same metric |
| Direction | **Higher is better** (`higher_is_better`) |
| Quality gate | **At least 0.70**. Below it the run stops: no model is saved, registered or released |
| Notebook result | Validation 0.737 (gate met), test 0.743 (checked once, never used to choose) |
| **Business KPI** | **Shortlist hit rate**: share of the weekly top 10 % that reach their goal. **Target: at least 50 %**, against 28.4 % unranked and 37.2 % for the rule of thumb. Notebook: **58.6 %** |

**Why ROC AUC drives the business KPI.** The analysts work down a ranked list, and ROC AUC measures exactly how well
the model ranks successful campaigns above failed ones. A better ranking puts more successful campaigns in the top
10 %, which is the hit rate the investor pays for. Every run reports both, plus the lift over the unranked list
(`lift_top_share`) and the share flagged (`flagged_share`).

**Why the gate is 0.70.** It was fixed before any model was trained. 0.50 is a random ranking, which gives the
investor nothing over today's unranked list; 0.70 is the usual lower bound of "acceptable" discrimination, so a model
below it is not worth replacing the analysts' rule of thumb. The notebook's model reaches 0.737 and already doubles
the unranked hit rate. We will only change the threshold with a business reason
written here and in the changelog, and never by editing test data.

### 1.4 How the output is used: batch first, API on demand, and a fallback

- **The 0/1 decision is the shortlist, set by capacity, not by F1.** The analysts can call about **27 campaigns a week
  (10 % of 270)**. The cutoff is the probability of the last campaign that fits in the top 10 % of the validation
  split, so about 10 % are flagged. The cutoff is saved **inside the model file**, so the batch list, the API and any
  rollback use the cutoff that belongs to that model.
- **Batch, weekly (main use).** Campaigns run for about a month and the investor decides weekly, so real time is not
  needed. `dvc repro` scores the new campaigns and writes `reports/predictions.csv` (ID, probability, shortlisted).
- **API, on demand.** When an analyst spots a campaign mid-week, `POST /predict` scores it with exactly the same
  cleaning, checks and model as the batch. A person always makes the final call.
- **Fallback.**
  - A new model that misses the gate is never released, and the current one keeps serving.
  - A bad release is rolled back to the previous image (model and cutoff included) in minutes.
  - If no model is available, `/health` returns 503 and the analysts go back to the "small goals first" rule (37.2 %),
    so the business never stops because of the model.

### 1.5 Before and after

| | Before (manual hand-off) | After (our release path) |
|---|---|---|
| Choosing the list | About 45 hours a week to read everything, or a quick pick at 28-37 % hit rate | Ranked list in seconds, 58.6 % hit rate in the notebook |
| Changing the model | A notebook is re-run and a file is e-mailed; nobody knows which version is used | Pull request → CI (tests, pipeline, gate, Docker build) → a person publishes a release → automatic deploy and smoke test |
| "Which model gave this score?" | Unknown | `/health` names the model version and commit; MLflow on DagsHub links that version to its run, Git commit and data md5 |
| Something breaks | Found by the analysts, fixed by hand | Gate and tests stop it before release; rollback by tag in minutes |

### 1.6 Value against cost, and when MLOps is not worth it

**Value.** With the same 27 calls a week, about **16 go to campaigns that succeed instead of 8 (unranked) or 10 (rule
of thumb)**: six to eight more good conversations every week (notebook rates). The analysts also save most of the
45 hours a full screening would take: they read the 27 shortlisted pages, about **4.5 hours a week (estimate)**.

**Cost** (labelled, nothing hidden):

| Item | Pilot | Production |
|---|---|---|
| Hosting (Render) | Free instance: 0 EUR, but it sleeps after 15 minutes idle (first call takes about a minute) | Always-on Starter instance, about 7 USD a month (Render price list, December 2026) |
| CI, container registry, data and MLflow (GitHub, DagsHub) | Free tiers, public repositories | Free while public; paid private plans if the client needs private data |
| People | About 1 hour a week to check the batch and the monitoring (estimate) | Same, plus a retraining when the monitoring or the monthly KPI review asks for one, about one day each time (estimate) |

**When it is not worth it.** If the investor looked at only a handful of campaigns a month, or decided once a quarter,
reading them all by hand would be cheaper than running and maintaining a pipeline. MLOps pays off here because the
volume is high (about 270 a week), the decision repeats every week and the data keeps changing, so the model must be
retrained and redeployed safely.

**Go / no-go.** Go for a three-month pilot if the monthly hit rate stays at or above 50 %. Retrain, or stop, if it
falls below 40 % for two months in a row.

### 1.7 Data ownership and privacy

- **Owner and licence.** The data comes from public Kickstarter pages, compiled on Kaggle by kemical; copies of this
  dataset are listed under **CC BY-NC-SA 4.0** (non-commercial; check the Kaggle page). Fine for this course, but a
  paying investor would need a licensed source before going live. Group 7 owns the pipeline and the DagsHub
  repository (data and MLflow runs); everyone uses personal tokens, never shared and never in Git.
- **Personal data.** No backer data is used. A campaign title can contain a creator's name, so the model only uses its
  word count, and the API drops the title from its prediction logs (`api.monitoring_exclude`).
- **Security.** Secrets live in `.env` (laptop), GitHub Secrets (CI/CD) and Render settings, never in Git or in the
  image. `detect-secrets` runs in CI, and CI fails if a data, model or `.env` file is tracked.

### 1.8 Risks and how we handle them

| Risk | Why it matters | How we handle it |
|---|---|---|
| **Drift**: the data ends in early 2018 and success rates moved between 23 % and 35 % by year | Scores for new campaigns can be off | Each batch of live predictions is logged with its flagged share; a share far from 10 % triggers a review. Retraining goes through the same gate, review and release |
| **Feedback loop**: calling a creator can change the outcome | The measured hit rate may look better than it is | Each month, also follow a small random sample of campaigns we did not call |
| **Licence** (non-commercial) | The public file cannot back a paid product | Licensed data before any paid use (1.7) |
| **Skewed ranking** by country or category | Some creators may be ranked lower for reasons unrelated to quality | Monthly review of the hit rate by country and main category; a person makes the final call |
| **A bad model or a broken release** | Wrong lists or a down API | Quality gate, CI on every pull request, release only from `main`, smoke tests before and after deploying, rollback by tag |
| **Leakage** | A model that "sees the future" looks great and fails live | Leakage columns are dropped, validation forbids them, the API contract rejects them |
| **Over-reliance** | A probability is a ranking aid, not a promise | The output is a shortlist for people to review, never an automatic investment |
| **Proxy target** | Reaching the funding goal is a sign of demand, not of investment returns | The analysts still judge team and product; we review the KPI against actual deals each quarter |

---

## 2. Live links

| What | Link |
|---|---|
| Live API (Render) | https://group7-kickstarter-api.onrender.com (interactive page at [`/docs`](https://group7-kickstarter-api.onrender.com/docs), model in production at [`/health`](https://group7-kickstarter-api.onrender.com/health)) |
| Experiment tracking and model registry (MLflow on DagsHub) | https://dagshub.com/emilioauz/2026_ie_MLOps_Group7.mlflow |
| Data versions (DagsHub) | https://dagshub.com/emilioauz/2026_ie_MLOps_Group7 |
| Container image (GitHub Container Registry) | https://github.com/emilioauz/2026_ie_MLOps_Group7/pkgs/container/2026_ie_mlops_group7 |
| Releases | https://github.com/emilioauz/2026_ie_MLOps_Group7/releases |
| Business video (10 min) | https://drive.google.com/drive/folders/1et2iqm8PXPyCWOkO3T4PhNUjGQeDiNf_?usp=sharing (Google Drive folder) |

The GitHub repository, the DagsHub repository (data and MLflow runs) and the container image are all public, so
anyone can rerun the pipeline and inspect every model version without an account.

The free Render plan puts the service to sleep when nobody uses it: the first request after a pause can take
about a minute.

---

## 3. Quick start

Requirements: [Miniconda](https://docs.anaconda.com/miniconda/) and Git. Everything else comes from the lock file.

```bash
# 1. Get the code and the exact environment used by CI and Docker
git clone https://github.com/emilioauz/2026_ie_MLOps_Group7.git
cd 2026_ie_MLOps_Group7
conda install -n base -c conda-forge conda-lock          # once
conda-lock install --name group7-mlops conda-lock.yml    # or: conda env create -f environment.yml
conda activate group7-mlops

# 2. Download the data version recorded in this commit (public on DagsHub: no login needed to read)
dvc pull

# 3. Optional: log runs to MLflow (leave it out to run fully offline)
cp .env.example .env                                     # then fill in your DagsHub username and token

# 4. Check the code
flake8 --isolated --max-line-length=120 --extend-ignore=E203 src tests scripts
pytest --cov=src --cov-branch

# 5. Run the whole pipeline (prepare inference data, train, quality gate, test audit, save, register, score)
dvc repro                                                # or: python -m src.main

# 6. Serve the model locally and send it a request
uvicorn src.api:app --reload
python scripts/smoke_test.py --url http://127.0.0.1:8000
```

What step 5 writes (none of it is committed to Git):

| File | Content |
|---|---|
| `data/inference/new_campaigns.csv` | Live campaigns from the raw file, the batch to score |
| `data/processed/clean.csv` | Cleaned training data |
| `models/model.joblib` | Preprocessing, random forest and the shortlist cutoff in one file |
| `reports/metrics.json` | Validation and test metrics, the cutoff and the gate result |
| `reports/predictions.csv` | Probability and 0/1 shortlist flag for every new campaign, keyed by `ID` |
| `logs/pipeline.log` | Log of every run |

**If the quality gate fails, the run stops with exit code 1 and no model is saved or registered.** That is on
purpose: a weak model can never reach a release.

---

## 4. How the pipeline works

```text
config.yaml + .env
      |
      v
load -> clean -> validate -> split (60/20/20) -> features -> train -> shortlist cutoff -> evaluate (validation)
                                                                                              |
            score new campaigns <- register in MLflow <- save <- test audit <- QUALITY GATE <-+
```

| Module | Its one job |
|---|---|
| `src/config.py` | Read and check `config.yaml` once; build the cleaning and validation rules shared by the pipeline and the API |
| `src/logger.py` | One log format for the whole process (terminal and `logs/pipeline.log`) |
| `src/load_data.py` | Read the raw CSV unchanged; stop if it is missing or empty |
| `src/clean_data.py` | Scope (finished campaigns, goal of at least 10,000 USD, from 2009), `success` target, drop leakage columns |
| `src/validate.py` | Data quality checks: required columns, positive goal, duration and year ranges. Checks, never fixes |
| `src/features.py` | Unfitted preprocessing recipe: log of the goal, scaling, rare categories grouped, one-hot encoding |
| `src/train.py` | The only place that fits, on the training split only |
| `src/evaluate.py` | Metrics, the top-10% shortlist cutoff and the quality gate |
| `src/infer.py` | Predictions with fixed output columns; the cutoff travels inside the model file |
| `src/tracking.py` | Writes to MLflow: settings, lineage, metrics, plots and the gated model. Does nothing when tracking is off |
| `src/registry.py` | Reads the MLflow registry: alias `prod` -> concrete version -> model file |
| `src/api.py` | FastAPI service. Reuses `clean_data`, `validate` and `infer`; no training code |
| `src/main.py` | Orchestrator: `python -m src.main` |
| `scripts/prepare_inference.py` | First DVC stage: builds the batch of live campaigns to score from the raw file |
| `scripts/fetch_prod_model.py` | Downloads the version that carries `prod`, for a release |

Rules the code enforces:

- **Only launch-day information.** Pledged amounts and backer counts are dropped in cleaning: they are only known
  once a campaign ends and would leak the answer
- **Split before fit.** Everything that learns from data (scaler, encoder, model) is fitted on the training split
  only and saved with the model, so serving replays it and never refits
- **Validation decides, test reports.** The cutoff and the gate use validation; the test split is scored once,
  after the gate, as an audit
- **The cutoff is a capacity decision.** The investor can contact 10% of new campaigns, so the 0/1 cutoff is the
  probability that flags exactly the top 10% on validation. It is stored inside `models/model.joblib`, so a
  rollback brings back the old model with its own cutoff
- **Settings in config, secrets in the environment.** No dataset name, column or number is written in `src/`

---

## 5. Configuration and secrets

`config.yaml` holds every setting that is not a secret: paths, cleaning rules, features, split, model
hyperparameters, the quality gate (`evaluation`), MLflow names (`mlflow`) and API logging (`api`). To try another
setting, change it there and run `dvc repro`: DVC reruns only what the change affects.

Secrets never go in Git. Locally they go in `.env` (ignored by Git), copied from `.env.example`:

```env
MLFLOW_TRACKING_URI=https://dagshub.com/emilioauz/2026_ie_MLOps_Group7.mlflow
MLFLOW_TRACKING_USERNAME=      # your DagsHub username
MLFLOW_TRACKING_PASSWORD=      # a DagsHub token (User settings > Tokens), never your password
```

With `MLFLOW_TRACKING_URI` empty the pipeline runs exactly the same, without tracking. That is how the tests and
CI run. In the cloud the same names come from GitHub Secrets (CI and releases) and Render environment variables.

| File | Read by | Purpose |
|---|---|---|
| `environment.yml` | People | Short list of top-level packages, Python 3.12 |
| `conda-lock.yml` | CI and Docker | Exact Linux versions with checksums, so every machine runs the same libraries |

After any change to `environment.yml`, regenerate the lock and commit both files together:
`conda-lock -p linux-64 -f environment.yml`.

---

## 6. Experiment tracking and model registry (MLflow on DagsHub)

**Why MLflow and not W&B.** The course reference uses Weights & Biases, but W&B no longer lets new accounts be
created, so most of the team could not get access. With the professor's approval we use **MLflow hosted by our
DagsHub repository** instead. It needs no extra account (DagsHub already stores our data, and you sign in with
GitHub), it offers the same three things we need (runs, a model registry and aliases), and it keeps data,
experiments and models in one public place. Following the course design, only `src/tracking.py` and
`src/registry.py` talk to the tracker, with the same function names as the W&B version, so `main.py` and `api.py`
did not have to change.

**What every run records** (experiment `kickstarter-launch-success`):

- every setting of `config.yaml` as parameters
- lineage tags: `git_commit` (the code) and `raw_data_md5` (the data version, read from the `.dvc` pointer), so
  each model can be traced back to the exact code and data it came from
- validation and test metrics, the shortlist cutoff, ROC and precision-recall curves, a sample of predictions
- the model, **only if it passed the quality gate**. It is registered as `kickstarter_success_model`, so every
  registered version is a gated model

**Promote with a label, ship with a release.** A model version is a fact; which version is in production is a
person's decision:

1. Open the MLflow page on DagsHub > Models > `kickstarter_success_model`
2. Compare the versions (metrics and lineage tags) and give the alias **`prod`** to the one to ship
3. Publish a GitHub Release from `main` (section 9). The release workflow resolves `prod` to a concrete version,
   for example `kickstarter_success_model:v2`, builds it into the image and deploys it

Moving the alias alone changes nothing in production: only a release deploys. To check which version a release
serves, open `/health` on the live API.

`python scripts/fetch_prod_model.py` does the same download by hand (read-only) and prints `MODEL_VERSION=...`.
For local development the API can follow the alias instead of a file: set `MODEL_SOURCE=mlflow` in `.env` and it
downloads the version carrying `prod` at startup (or the alias in `MLFLOW_MODEL_ALIAS`). The release image always
uses `MODEL_SOURCE=local` with the model built into it.

---

## 7. Serving with FastAPI

```bash
uvicorn src.api:app --reload        # then open http://127.0.0.1:8000/docs
```

| Endpoint | What it does |
|---|---|
| `GET /health` | 200 only when the model is loaded. Also reports `model_version` (the MLflow version in the image) and `git_commit` |
| `POST /predict` | Checks the JSON body, then runs the same cleaning, validation and inference code as the pipeline |
| `GET /docs` | Interactive page to try requests |

The request body is checked by Pydantic and **extra fields are refused**. Expect `422` for a bad body (missing
field, unknown field such as `backers`, wrong type, empty body, a goal of 0, more than 1,000 campaigns) or a value
that breaks a business rule (a deadline more than 92 days after the launch or before it, the same ID twice),
and `503` if the model is not loaded. The API never trains: it only loads `models/model.joblib`.

The body is a list of campaigns (up to 1,000) in the raw Kaggle layout, launch-day fields only:

```json
{"records": [{"ID": 1000001, "name": "Pocket-size modular board game for travellers",
              "category": "Tabletop Games", "main_category": "Games", "country": "US",
              "usd_goal_real": 25000.0, "launched": "2018-01-02T10:00:00", "deadline": "2018-02-01"}]}
```

Each campaign comes back with its `ID`, its `probability` of success and `shortlisted` (true when it makes the
top-10% shortlist), plus the `model_version` and `shortlist_cutoff` that produced the answer. Full example:
[`scripts/sample_request.json`](scripts/sample_request.json). `python scripts/smoke_test.py --url
http://127.0.0.1:8000` checks a running API (`/health`, then the sample request: one answer per campaign, every
probability between 0 and 1); the release workflow runs the same script against Render with `--expect-commit` and
`--expect-model-version`.

Live predictions are sent to MLflow in batches of `api.log_batch_size` (20) for monitoring. The campaign name is
free text and is never sent (`api.monitoring_exclude`).

---

## 8. Docker

```bash
python scripts/fetch_prod_model.py                 # prints MODEL_VERSION=kickstarter_success_model:vN
docker build --build-arg MODEL_VERSION=kickstarter_success_model:vN \
             --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t group7-api:local .
docker run -p 8000:8000 group7-api:local           # then open http://127.0.0.1:8000/docs
```

The image only contains what serving needs. The `Dockerfile` has two stages: the first installs `conda-lock.yml`
exactly, then removes every package the API does not import; the second, a slim Debian base, receives that
environment, `config.yaml`, the serving modules of `src/` and the model. `.dockerignore` is an allow-list, so
training code, tests, notebooks, data, logs and `.env` never reach the image. The model is built into the image,
and `MODEL_VERSION` and `GIT_COMMIT` are set at build time and shown by `/health`. Code and model therefore always
ship, and roll back, together.

---

## 9. CI/CD

```text
feature/* --PR--> dev --PR--> main --(move prod in MLflow, publish a GitHub Release)--> deploy.yml
             CI          CI          guard -> CI on the tag -> image (code + prod model) -> ghcr.io -> Render
```

### Data versioning: DagsHub, `.dvc` pointers, `dvc.yaml` and `dvc.lock`

The raw Kaggle file lives on DagsHub (`https://dagshub.com/emilioauz/2026_ie_MLOps_Group7.dvc`). Git only keeps
its pointer, `data/raw/ks-projects-201801.csv.dvc`, which records the file's md5. Every other data file is
rebuilt from it. `dvc.yaml` declares two stages:

| Stage | Command | Inputs | Outputs |
|---|---|---|---|
| `prepare_inference` | `python scripts/prepare_inference.py` | raw CSV, the settings it uses | `data/inference/new_campaigns.csv` |
| `pipeline` | `python -m src.main` | `src/`, `config.yaml`, raw CSV, new campaigns | clean data, model, predictions, `reports/metrics.json` |

`dvc.lock` records the md5 of every input and output, so each commit says exactly which data its model came from.
Commit `dvc.lock` with every change to data, code or settings: a stale `dvc.lock` means the commit no longer
matches its outputs.

```bash
dvc pull      # download the data version recorded in this commit
dvc repro     # rerun the stages whose inputs changed, then update dvc.lock
dvc status    # what changed since dvc.lock was written
dvc dag       # draw the stages
```

To push a new data version you need write access on DagsHub. Put your token in `.dvc/config.local` (ignored by
Git) with `dvc remote modify dagshub --local auth basic`, `--local user <user>` and `--local password <token>`.
Never open and re-save the CSV (Excel, a text editor, line-ending changes): the md5 changes and DVC sees a new
version. `dvc checkout` restores the original.

### Continuous integration: `.github/workflows/ci.yml`

Runs on every pull request to `dev` or `main` and on every push to `main`. Two jobs, both required by branch
protection:

1. **`lint`**: flake8 prints nothing, detect-secrets finds nothing (lock-file and `.dvc` checksums excluded), and no data, model, log or `.env` file is
   tracked by Git
2. **`test-and-build`**:
   - rebuild the environment from `conda-lock.yml`
   - `dvc pull` with the DagsHub secrets, then `dvc repro`: the whole pipeline runs and the **quality gate** must
     pass. Tracking is off in CI, and the model CI trains is never shipped
   - `pytest` with at least 90% branch coverage
   - pylint scores at least 9.5 and the average complexity (radon) is A
   - keep the log, predictions, coverage report and `dvc.lock` as a downloadable artifact
   - the Docker image must build (it is never pushed from CI)

### Continuous deployment: `.github/workflows/deploy.yml`

A person decides **what** ships (the `prod` alias) and **when** (publishing a GitHub Release from `main`). When a
release is published:

1. **guard** (`release-guard.yml`): stops unless the tagged commit is on `main`
2. **ci**: reruns the whole of `ci.yml` on the tag
3. **publish-image**: resolves `prod` to a concrete MLflow version, builds the image with it, smoke-tests it
   (`/health` must show the tag's commit and that model version), then pushes it to
   `ghcr.io/emilioauz/2026_ie_mlops_group7` as `X.Y.Z` and `latest`
4. **deploy**: calls the Render deploy hook with the image `X.Y.Z` and checks the live `/health`

### Setup (done once by the repository admin)

| Where | Setting |
|---|---|
| GitHub > Settings > Secrets and variables > Actions | Secret `DAGSHUB_TOKEN`, variable `DAGSHUB_USER` (DVC and MLflow); secret `RENDER_DEPLOY_HOOK_URL`, variable `RENDER_SERVICE_URL` |
| GitHub > Settings > Branches (after the first CI run) | `dev` and `main`: pull request required with 1 approval, status checks `lint` and `test-and-build` must pass |
| Render > New Web Service > Existing image | `ghcr.io/emilioauz/2026_ie_mlops_group7:<first release>`, Auto-Deploy off, health check `/health`, the three `MLFLOW_*` variables |
| GitHub Packages | the container image set to public |

### How to release

1. Merge `dev` into `main` with a pull request (CI green, 1 approval). Nobody commits directly on `main`
2. In MLflow, give `prod` to the gated version to ship
3. Add the release to the changelog (section 12)
4. GitHub > Releases > Draft a new release > new tag on `main` (for example `v1.0.0`) > Publish
5. Watch Actions > "CD - Deploy to Render". When it is green, the live `/health` shows the new commit and model
   version

### Our release sequence

| Step | What | Who |
|---|---|---|
| 1 | Train the baseline (random forest from the notebook), give it `prod`, publish **v1.0.0**, set up Render | Arthur, Emilio |
| 2 | Train a candidate; move `prod` only if it beats the baseline on validation, then publish **v1.0.1** | Arthur, Emilio |
| 3 | Roll back to v1.0.0, then roll forward to v1.0.1 (rollback rehearsal, logged in section 12) | Emilio |
| 4 | Publish the final release from `main` | Emilio |

### How to roll back

Actions > "CD - Deploy to Render" > **Run workflow** > the tag to go back to (for example `v1.0.0`). The workflow
redeploys that release's image as it is: same code, same model, same cutoff, nothing rebuilt. Then move `prod`
back in MLflow to the version that release serves (shown by its `/health`), so the next release does not ship the
rolled-back model again. Record every rollback in section 12.

---

## 10. Repository structure

```text
.
├── .github/
│   ├── pull_request_template.md
│   └── workflows/
│       ├── ci.yml                   # checks on every pull request (reused by deploy.yml)
│       ├── deploy.yml               # release: build, test and push one image, deploy it to Render; rollback
│       └── release-guard.yml        # a release tag must be on main
├── config.yaml                      # every non-secret setting
├── .env.example                     # names of the secrets, no values
├── environment.yml / conda-lock.yml # readable dependencies / exact versions for CI and Docker
├── Dockerfile / .dockerignore       # small serving image (allow-list)
├── dvc.yaml / dvc.lock              # the pipeline as DVC stages, with the md5 of every input and output
├── .dvc/config                      # DagsHub remote (credentials only in .dvc/config.local)
├── data/
│   ├── raw/ks-projects-201801.csv.dvc   # pointer in Git; the CSV comes from DagsHub (dvc pull)
│   ├── processed/  inference/           # rebuilt by dvc repro, not in Git
├── notebooks/                       # frozen analysis the pipeline reproduces
├── scripts/
│   ├── prepare_inference.py         # DVC stage 1: live campaigns to score
│   ├── fetch_prod_model.py          # alias prod -> concrete version -> models/model.joblib
│   ├── smoke_test.py                # checks a running API (laptop, Docker, Render)
│   └── sample_request.json          # example body for POST /predict
├── src/                             # production code (section 4)
├── tests/                           # test_<module>.py for every module, offline, synthetic data
├── TEAM_BRIEF.md / AGENTS.md        # technical decisions and team rules
└── models/  reports/  logs/         # written by the pipeline, not in Git
```

---

## 11. Model card

| Item | Value |
|---|---|
| Model | Random forest classifier (200 trees, depth 30, at least 10 rows per leaf) with its preprocessing, in one scikit-learn pipeline. Version 2, the candidate that replaced the baseline (150 trees, depth 20, 20 rows per leaf) |
| Target | `success`: 1 if the campaign reached its goal (`successful`), 0 if it `failed` |
| Inputs | Known at launch only: goal in USD (log), duration, launch month and year, words in the name, category, main category, country |
| Output | `probability` of success and `prediction` (1 = on the shortlist) |
| Decision rule | Cutoff set on validation so that the top 10% of campaigns are flagged (`shortlist_share: 0.10`); stored in the model file |
| Intended use | Rank new campaigns on launch day so an investor contacts the most promising creators first. A person makes every investment decision |
| Training data | Kaggle *Kickstarter Projects* (`ks-projects-201801.csv`, version in `data/raw/ks-projects-201801.csv.dvc`). Finished campaigns from 2009, goal of at least 10,000 USD. 60% train, 20% validation, 20% test, stratified, seed 42 |
| Quality gate | Validation ROC AUC >= 0.70 (baseline v1: 0.737, served v2: 0.743) |
| Validation metrics | ROC AUC **0.743**; precision in the top 10% **60.2%** (the shortlist hit rate, target at least 50%); lift **2.12x** over an unranked list |
| Test audit | ROC AUC **0.749**; precision in the top 10% **60.7%**; lift **2.14x**. Scored once, after the gate, never used to choose |
| Version served | The MLflow version that carried `prod` when the release was built; `/health` shows it. Currently: **`kickstarter_success_model:v2`** (release v1.0.1) |
| Limitations | Data collected in 2018: tastes and platform rules have changed since, and there is no drift monitoring yet. Only campaigns with a goal of at least 10,000 USD. Text is reduced to a word count. No fairness check by country or category |
| Not for | Predicting how much a campaign will raise, judging creators, or replacing due diligence |

---

## 12. Changelog, releases and rollbacks

Only releases published from `main` deploy. Newest first.

| Release | Date | Model (MLflow) | What changed |
|---|---|---|---|
| v1.0.2 | 3 Dec 2026 | `kickstarter_success_model:v2` (unchanged) | Docs only: README with the live API link, the release-run metrics in the model card, this changelog, the rollback log and the video link |
| v1.0.1 | 3 Dec 2026, 16:56 | `kickstarter_success_model:v2` | Candidate random forest (200 trees, depth 30, 10 rows per leaf). It beat v1 on validation ROC AUC (0.743 against 0.737), so `prod` moved to v2. Deployed automatically (CD run green) |
| v1.0.0 | 3 Dec 2026 | `kickstarter_success_model:v1` | Baseline random forest from the notebook (150 trees, depth 20, 20 rows per leaf; validation ROC AUC 0.737). First stage-3 release: MLflow tracking and registry, DVC data on DagsHub, FastAPI service, Docker image on GHCR, CI on every pull request, CD to Render |

Rollback log (rehearsals and real rollbacks, newest first):

| Date | From | Back to | Why |
|---|---|---|---|
| 3 Dec 2026, 17:10 | v1.0.0 | v1.0.1 | Roll forward after the rehearsal: `/health` back to model v2 at commit `8815e45`; `prod` stayed on v2 in MLflow throughout |
| 3 Dec 2026, 17:07 | v1.0.1 | v1.0.0 | Rollback rehearsal (Actions > "CD - Deploy to Render" > Run workflow > `v1.0.0`): `/health` showed model v1 at commit `8f33083`; `prod` was not moved (the image carries its own model, so the alias only matters for the next release) |

---

## 13. Owners

| Owner | GitHub | Stage 2 (modules) | Stage 3 (CI/CD) |
|---|---|---|---|
| Emilio (admin) | [emilioauz](https://github.com/emilioauz) | Team setup, `main.py` | Pipeline wiring (`main.py`, `config.yaml`), DagsHub, deploy and release workflows, branch protection, Render, releases and rollback |
| Cedric | [Ced9999](https://github.com/Ced9999) | `utils.py`, `load_data.py`, README sections 2-5 | `config.py`, `logger.py`, README sections 2-13 and model card |
| Diajeng | [diajengputri2602](https://github.com/diajengputri2602) | `clean_data.py`, `validate.py` | DVC pipeline and data on DagsHub |
| Arthur (team lead) | [CaillouMalade](https://github.com/CaillouMalade) | Notebook, `features.py`, `train.py` | MLflow tracking and registry, Docker, CI, training the baseline and candidate, slides and video script |
| Minghao | [20011011liu-create](https://github.com/20011011liu-create) | `evaluate.py`, `infer.py`, business case | Shortlist cutoff and quality gate, FastAPI service and smoke test, business case (section 1) |

Each owner also owns the matching tests. All work goes through `feature/*` branches and reviewed pull requests into
`dev`; `dev` merges into `main` for releases.

## License

MIT, see [LICENSE](LICENSE).
