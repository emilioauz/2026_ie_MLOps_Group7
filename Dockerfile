# Dockerfile  [Serving image: the API + ONE promoted model, nothing else]
# ---------------------------------------------------------------------------------------------
# Release image = code + the registered MLflow model version a person gave the alias "prod"
# ("promote with a label, ship with a release"). deploy.yml runs scripts/fetch_prod_model.py, then builds with:
#   docker build --build-arg MODEL_VERSION=kickstarter_success_model:v3 \
#                --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t group7-api:local .
# Rollback = redeploy the previous release image: code, model and its cutoff roll back together.
#
# Two stages keep the image small:
#   1. builder  conda-lock installs the EXACT environment of conda-lock.yml, then removes every
#               package the API does not import (notebook, tests, DVC, linters)
#   2. runtime  a slim Debian base receives only that environment, config.yaml, the serving modules
#               of src/ and the model. No conda, no compilers, no training code, no data, no .env
# MLflow: on conda-forge "mlflow" is a meta-package (server, UI, extras); the Python package itself is
# "mlflow-skinny", which is all the API needs (tracking.py, registry.py), so only that one is kept
# ---------------------------------------------------------------------------------------------

# ===== Stage 1: builder =====
# Exact base image tags: "latest" can change under us and break a build that worked yesterday
FROM condaforge/miniforge3:25.9.1-0 AS builder

# The lockfile alone first, so this slow layer is reused until conda-lock.yml changes
COPY conda-lock.yml /tmp/conda-lock.yml
RUN conda install -n base -c conda-forge conda-lock -y && \
    conda-lock install -p /opt/conda/envs/mlops /tmp/conda-lock.yml

# Keep only what the API imports, plus everything those packages depend on (read from conda-meta,
# so every version stays exactly as locked)
ARG RUNTIME_ROOTS="python pandas numpy scikit-learn joblib pyyaml python-dotenv mlflow-skinny fastapi uvicorn pydantic"
RUN /opt/conda/envs/mlops/bin/python - <<'EOF' > /tmp/unneeded.txt
import glob, json, os
meta = {}
for path in glob.glob("/opt/conda/envs/mlops/conda-meta/*.json"):
    record = json.load(open(path))
    meta[record["name"]] = [dep.split()[0] for dep in record.get("depends", [])]
keep, todo = set(), os.environ["RUNTIME_ROOTS"].split()
while todo:
    name = todo.pop()
    if name in meta and name not in keep:
        keep.add(name)
        todo.extend(meta[name])
print("\n".join(sorted(set(meta) - keep)))
EOF
RUN conda remove -p /opt/conda/envs/mlops --force -y $(cat /tmp/unneeded.txt) && \
    conda clean -afy && \
    cd /opt/conda/envs/mlops && \
    find . -name "__pycache__" -type d -prune -exec rm -rf {} + && \
    find . -name "*.a" -type f -delete && \
    find lib/python3.12/site-packages -type d \( -name tests -o -name test \) -prune -exec rm -rf {} + && \
    rm -rf include share/doc share/man share/jupyter

# ===== Stage 2: runtime =====
FROM debian:12.12-slim

WORKDIR /app

# PYTHONUNBUFFERED: logs reach Render at once; PYTHONPATH: "import src.api" works from /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PATH=/opt/conda/envs/mlops/bin:$PATH

COPY --from=builder /opt/conda/envs/mlops /opt/conda/envs/mlops

# Explicit runtime files only (.dockerignore also narrows src/ to the serving modules)
COPY config.yaml ./
COPY src/ ./src/
COPY models/model.joblib ./models/

# Traceability baked in at build time; /health reports both values
ARG MODEL_VERSION=unknown
ARG GIT_COMMIT=local
ENV MODEL_VERSION=${MODEL_VERSION} \
    GIT_COMMIT=${GIT_COMMIT} \
    MODEL_SOURCE=local
LABEL org.opencontainers.image.revision=${GIT_COMMIT} \
      org.opencontainers.image.title="group7-kickstarter-api" \
      io.github.group7.model-version=${MODEL_VERSION}

# Fail the BUILD (not the deploy) if the trimmed environment misses anything the API or the model needs
RUN python -c "import src.api" && \
    python -c "import joblib; joblib.load('models/model.joblib')"

# Never run the API as root
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000

# Ready only when /health is 200, i.e. the model is loaded (Python, so the slim base needs no curl)
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '8000') + '/health', timeout=5)" || exit 1

# 'sh -c' expands Render's dynamic $PORT
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
