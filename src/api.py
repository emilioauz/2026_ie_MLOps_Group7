"""
api.py  [Serving: the saved pipeline as a web API]
====================================================
Purpose   Score new Kickstarter campaigns on launch day over HTTP
Input     JSON with one or more campaigns, in the raw Kaggle layout (only what is known at launch)
Output    For each campaign: success probability and whether it makes the investor's shortlist,
          plus the exact model version that answered
Run it    uvicorn src.api:app --reload   then open http://127.0.0.1:8000/docs

Endpoints
    GET  /health    200 when the model is loaded (Docker, Render and the release smoke test use it)
    POST /predict   score a batch of campaigns (at most 1,000 per request)

Why it matters
- NO NEW ML LOGIC HERE: requests go through the SAME clean -> validate -> infer path as the batch
  pipeline, with the rules built by config.py, so a live score equals a batch score
- Pydantic enforces the contract before any ML code runs: a missing field, a wrong type or an
  unknown field (a leakage column such as "backers") is rejected with HTTP 422
- The 0/1 shortlist decision uses the cutoff stored inside the model, so a rollback also rolls
  back the cutoff
- Monitoring, layer 1: one log line per request with a correlation ID, status and latency.
  Layer 2: predictions are buffered and sent in batches to the tracking server, MLflow on DagsHub
  (tracking.log_prediction_batch),
  without the fields listed in api.monitoring_exclude (the campaign name can name a person)
- The only place where column names appear in code: this schema IS the public contract

Tests     tests/test_api.py
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from threading import Lock
from typing import Any, AsyncIterator, Awaitable, Callable

import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from src import clean_data, config, infer, logger as log_setup, registry, tracking, utils, validate

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
MAX_RECORDS = 1000
REGISTRY_SOURCE = "mlflow"  # MODEL_SOURCE value that loads the prod model from the registry

# Secrets and switches come from the environment: .env on a laptop, Render settings in the cloud
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


# ---------------------------------------------------------------------------------------------
# 1) The contract (Pydantic): what a client may send and what it gets back
# ---------------------------------------------------------------------------------------------
class Campaign(BaseModel):
    """One campaign as it looks on launch day: the raw Kaggle columns known before any pledge."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "ID": 1000001, "name": "Pocket-size modular board game for travellers",
                "category": "Tabletop Games", "main_category": "Games", "country": "US",
                "usd_goal_real": 25000.0, "launched": "2018-01-02T10:00:00",
                "deadline": "2018-02-01",
            }
        },
    )

    ID: int = Field(ge=0, description="Campaign identifier, unique within a request")
    name: str = Field(max_length=200, description="Campaign title (only its word count is used)")
    category: str = Field(min_length=1, max_length=60)
    main_category: str = Field(min_length=1, max_length=60)
    country: str = Field(min_length=1, max_length=10, description="Two-letter country code")
    usd_goal_real: float = Field(gt=0, description="Funding goal in USD")
    launched: datetime = Field(description="Launch date and time")
    deadline: date = Field(description="Last day of the campaign")


class PredictRequest(BaseModel):
    """A batch of campaigns; one prediction comes back per campaign, in the same order."""

    model_config = ConfigDict(extra="forbid")
    records: list[Campaign] = Field(min_length=1, max_length=MAX_RECORDS)


class Prediction(BaseModel):
    """One scored campaign."""

    ID: int
    probability: float = Field(description="Estimated chance of reaching the funding goal")
    shortlisted: bool = Field(description="True when the probability reaches the shortlist cutoff")


class PredictResponse(BaseModel):
    """Predictions plus the model version and cutoff that produced them (for audit and rollback)."""

    model_version: str
    shortlist_cutoff: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """What /health reports: is a model loaded, which version, built from which commit."""

    status: str
    model_loaded: bool
    model_version: str
    git_commit: str


# ---------------------------------------------------------------------------------------------
# 2) Loading the model once at startup
# ---------------------------------------------------------------------------------------------
def load_model(cfg: dict) -> tuple[Any, str]:
    """Load the model the service will use.

    Args:
        cfg: Configuration from config.load_config.

    Returns:
        ``(model, model_version)``. MODEL_SOURCE=local (default, the release image) reads
        paths.model and the version baked in as MODEL_VERSION; MODEL_SOURCE=mlflow downloads the
        registered version that carries the alias prod (registry.py), for local development.

    Raises:
        FileNotFoundError: The local model file is missing (run: python -m src.main).
    """
    if os.getenv("MODEL_SOURCE", "local").strip().lower() == REGISTRY_SOURCE:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            version = registry.download_by_alias(cfg, None, path)
            return utils.load_model(path), version
    return utils.load_model(config.resolve_path(cfg, "model", PROJECT_ROOT)), os.getenv(
        "MODEL_VERSION", "local")


def git_commit() -> str:
    """Return the commit the running code was built from (baked into the image as GIT_COMMIT).

    Returns:
        GIT_COMMIT, else RENDER_GIT_COMMIT, else "local".

    Why: the release smoke test waits until /health reports the released commit.
    """
    return os.getenv("GIT_COMMIT") or os.getenv("RENDER_GIT_COMMIT") or "local"


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load config and model once at startup; send the last buffered predictions at shutdown.

    Args:
        application: The FastAPI app; the config, model and version are stored on its state.

    Why: a failed load does not crash the server, so /health can report it (503).
    """
    application.state.cfg, application.state.model = {}, None
    application.state.model_version = "unloaded"
    try:
        application.state.cfg = config.load_config(CONFIG_PATH)
        log_setup.configure_logging(application.state.cfg["logging"]["level"])  # console only
        application.state.model, application.state.model_version = load_model(application.state.cfg)
        logger.info("Startup complete | model_version=%s | cutoff=%.4f",
                    application.state.model_version, infer.model_threshold(application.state.model))
    except Exception:  # pylint: disable=broad-exception-caught  # reported by /health instead
        logger.exception("Startup failed, the model is not loaded")
        application.state.model_version = "startup_error"
    yield
    flush_buffer(application.state.cfg, force=True)
    logger.info("API shut down")


app = FastAPI(title="Kickstarter Launch-Day Success API", version="3.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------------------------
# 3) Monitoring
# ---------------------------------------------------------------------------------------------
LOG_BUFFER: list[dict[str, Any]] = []
BUFFER_LOCK = Lock()  # requests can arrive at the same time


@app.middleware("http")
async def log_requests(request: Request,
                       call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Layer 1: give every request a correlation ID and log path, status and latency.

    Args:
        request: Incoming request.
        call_next: The endpoint that handles it.

    Returns:
        The endpoint's response, with an ``X-Correlation-ID`` header (search it in the Render logs
        and in the MLflow prediction logs).
    """
    start = time.perf_counter()
    request.state.correlation_id = str(uuid.uuid4())
    response = await call_next(request)
    logger.info("correlation_id=%s path=%s method=%s status=%s latency_s=%.4f model_version=%s",
                request.state.correlation_id, request.url.path, request.method,
                response.status_code, time.perf_counter() - start,
                getattr(app.state, "model_version", "unloaded"))
    response.headers["X-Correlation-ID"] = request.state.correlation_id
    return response


def flush_buffer(cfg: dict, force: bool = False,
                 background_tasks: BackgroundTasks | None = None) -> None:
    """Layer 2: send the buffered predictions to MLflow once api.log_batch_size rows are waiting.

    Args:
        cfg: Configuration (api.log_batch_size and the tracking section).
        force: Send whatever is buffered, even a partial batch (used at shutdown).
        background_tasks: When given, the upload runs after the response is sent.
    """
    batch_size = int((cfg.get("api") or {}).get("log_batch_size", 20))
    with BUFFER_LOCK:
        if not LOG_BUFFER or (len(LOG_BUFFER) < batch_size and not force):
            return
        batch = LOG_BUFFER.copy()
        LOG_BUFFER.clear()
    if background_tasks is None:
        tracking.log_prediction_batch(cfg, batch)
    else:
        background_tasks.add_task(tracking.log_prediction_batch, cfg, batch)


# ---------------------------------------------------------------------------------------------
# 4) Endpoints
# ---------------------------------------------------------------------------------------------
@app.get("/")
def root() -> dict[str, str]:
    """Point visitors to the interactive documentation.

    Returns:
        A short message naming /docs and /health.
    """
    return {"message": "Open /docs to try the API; /health reports the model version and commit"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Readiness check: 200 with the model version and commit when the model is loaded, else 503.

    Returns:
        HealthResponse.

    Raises:
        HTTPException: 503 when no model is loaded (the body says why).
    """
    loaded = getattr(app.state, "model", None) is not None
    body = HealthResponse(status="ok" if loaded else "model_not_loaded", model_loaded=loaded,
                          model_version=getattr(app.state, "model_version", "unloaded"),
                          git_commit=git_commit())
    if not loaded:
        raise HTTPException(status_code=503, detail=body.model_dump())
    return body


def score_campaigns(model: Any, cfg: dict, records: list[dict[str, Any]]) -> pd.DataFrame:
    """Clean, validate and score raw campaigns exactly like the batch pipeline does.

    Args:
        model: Loaded pipeline (carries its shortlist cutoff).
        cfg: Configuration from config.load_config.
        records: Campaigns as dictionaries with the raw column names.

    Returns:
        One row per campaign: the ID column, ``prediction`` (0/1) and ``probability``.

    Raises:
        ValueError: A business rule fails (e.g. a deadline before the launch, a duplicate ID).
    """
    clean = clean_data.clean_dataframe(pd.DataFrame(records), None,
                                       **config.cleaning_rules(cfg, False))  # serving: no target
    required, rules = config.validation_rules(cfg)
    validate.validate_dataframe(clean, required, None, **rules)
    scores = infer.run_inference(model, clean[config.feature_columns(cfg)], include_proba=True,
                                 threshold=infer.model_threshold(model))
    return pd.concat([clean[[cfg["data"]["id_column"]]], scores], axis=1)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request,
            background_tasks: BackgroundTasks) -> PredictResponse:
    """Score a batch of campaigns.

    Args:
        req: Campaigns, already checked against the contract (else 422 before this runs).
        request: Carries the correlation ID.
        background_tasks: Sends a full monitoring batch to MLflow after the response.

    Returns:
        One prediction per campaign, the model version and the cutoff used.

    Raises:
        HTTPException: 422 for a broken business rule, 500 for an unexpected error,
            503 when no model is loaded.
    """
    model, cfg = getattr(app.state, "model", None), getattr(app.state, "cfg", {})
    if model is None:
        raise HTTPException(status_code=503,
                            detail="Model is not loaded: check /health and the logs")
    records = [record.model_dump(mode="json") for record in req.records]
    try:
        scored = score_campaigns(model, cfg, records)
    except ValueError as error:
        logger.warning("Rejected request: %s", error)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal Server Error") from error

    id_column, version = cfg["data"]["id_column"], app.state.model_version
    predictions = [Prediction(ID=int(row[id_column]), probability=float(row["probability"]),
                              shortlisted=bool(row["prediction"])) for _, row in scored.iterrows()]
    hidden = set((cfg.get("api") or {}).get("monitoring_exclude") or [])  # privacy: e.g. the name
    with BUFFER_LOCK:
        LOG_BUFFER.extend({**{k: v for k, v in record.items() if k not in hidden},
                           "correlation_id": request.state.correlation_id,
                           "model_version": version, "probability": item.probability,
                           "prediction": int(item.shortlisted), "timestamp": time.time()}
                          for record, item in zip(records, predictions))
    flush_buffer(cfg, background_tasks=background_tasks)
    return PredictResponse(model_version=version, shortlist_cutoff=infer.model_threshold(model),
                           predictions=predictions)
