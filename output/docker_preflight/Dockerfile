ARG PYTHON_BASE
FROM ${PYTHON_BASE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt constraints-windows.txt ./

RUN python --version \
    && python -m pip install \
       --dry-run \
       --ignore-installed \
       --only-binary=:all: \
       --no-input \
       --report /app/linux_resolution.json \
       -r requirements-api.txt \
       -c constraints-windows.txt

RUN python -c "import json; from pathlib import Path; r=json.loads(Path('linux_resolution.json').read_text()); Path('requirements-linux-lock.txt').write_text('\n'.join(sorted(p['metadata']['name']+'=='+p['metadata']['version'] for p in r['install']))+'\n')"

RUN python -m pip install \
    --no-cache-dir \
    --only-binary=:all: \
    --no-deps \
    -r requirements-linux-lock.txt \
    && python -m pip check

COPY smoke.py models.joblib request.json expected.json ./

USER 10001:10001

EXPOSE 8000

CMD ["python", "smoke.py", "serve"]
