# Project 13: immutable Python base from the verified Linux preflight.
FROM python@sha256:73aa5faee130c60da030e105ec971ccf57473fbd22ce73bd6fc9ba99a40b838d
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1=12.2.0-14+deb12u1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

COPY requirements-api.txt ./
RUN python -m pip install --only-binary=:all: --no-cache-dir -r requirements-api.txt \
    && python -m pip check \
    && python -c "import platform; from importlib.metadata import version; from pathlib import Path; pins = [s.split('==') for s in Path('requirements-api.txt').read_text().splitlines() if s.strip() and not s.lstrip().startswith('#')]; assert platform.python_version() == '3.13.16'; assert len(pins) == 25; assert all(version(n) == v for n, v in pins); print('Linux runtime pin verification: 25/25 PASS')"

# Copy inference-only files. No dataset, held-out predictions or MLflow database.
COPY api/__init__.py api/main.py api/schemas.py api/inference.py ./api/
COPY python/preprocessing.py ./python/
COPY models/selected_pipeline.joblib models/model_metadata.json models/feature_schema.json models/threshold_config.json models/inference_reference.json ./models/
RUN python -c "import hashlib; from pathlib import Path; assert hashlib.sha256(Path('models/selected_pipeline.joblib').read_bytes()).hexdigest() == '956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30'; print('Frozen model checksum: PASS')" \
    && groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); assert json.load(r)=={'status':'healthy','model_loaded':True,'model_version':'1.0.0'}"]
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
