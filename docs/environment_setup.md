# Project 13 - Environment Setup

## Verified Windows development environment

- Windows 11 Home Single Language, AMD64
- Python 3.13.16
- 15 direct development dependencies; 172 resolved project dependencies
- Functional environment QA: 12/12 PASS

## Reproduce the Windows environment

Run from the project root using Python 3.13.16 on a fresh environment.
Do not recreate an existing working virtual environment.

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --only-binary=:all: -r requirements-lock.txt
python -m pip check
python -m ipykernel install --user --name financial-risk-detection-ml-deployment --display-name "Python (financial-risk-detection-ml-deployment)"
```

Use requirements-lock.txt for the verified Windows installation.
requirements.txt documents the direct development dependencies only.
The pip bootstrap version is recorded separately in the manifest.

## SQLAlchemy compatibility recovery

Windows Application Control blocked a compiled SQLAlchemy 2.1.10
extension. The official pure-Python wheel of the same version resolved
this issue. No package version or Windows security setting was changed.

- Wheel: sqlalchemy-2.1.10-py3-none-any.whl
- SHA-256: 36e0fa81c6913ea27d3d7785a9ee93e3d136563cb70b24b87286de3cd37cf12c
- The Windows lock references the exact wheel URL with its checksum.

## Verified Linux inference environment

- Ubuntu 24.04.5 LTS on WSL 2
- Docker Engine 29.10.1, Linux AMD64
- Python 3.13.16
- 25 pinned inference dependencies
- XGBoost CPU-only distribution
- Base image: python@sha256:73aa5faee130c60da030e105ec971ccf57473fbd22ce73bd6fc9ba99a40b838d
- Preflight image ID: sha256:f8700c1838e74b2ae080726bfee2b298b82c0764eb09f646ecb1854b5e088250

Use requirements-api.txt inside Linux, not the Windows lock.
The final Dockerfile will reuse the pinned base image, libgomp1,
verified inference dependencies and non-root application execution.

## Functional preflight evidence

- Windows functional QA: 12/12 PASS
- Docker functional preflight: 10/10 PASS (reported execution log)
- Cross-platform model verification: 3/3 PASS
- Cross-platform numerical scores: 12/12 PASS
- Maximum observed absolute prediction difference: 0.0
- Invalid API request rejected with HTTP 422
- Swagger and OpenAPI endpoints verified

## Resource snapshot

The temporary container used 126.6 MiB RAM and 0.36 percent CPU.
Image disk usage was 709 MB; image content size was 164 MB.
These observations are not production load-test measurements.

## Reproducibility boundaries

Package versions and the base image digest are pinned. The exact
SQLAlchemy wheel is pinned by URL and hash. Other package wheels and
operating-system repository contents are not fully hash-locked.
Future OS updates and package availability may affect reproducibility.
Only load model artifacts from trusted sources.

The preflight uses miniature synthetic test models, not the final
financial risk model. Phase 4 will repeat deployment and prediction
parity checks with the final trained model.

The original environment_qa.py uses output/dependency_candidate_lock.txt
for its version checks. Preserve that candidate version list separately
from the portable Windows lock, which includes a direct wheel URL.
The dependency freeze script is intended for the original preflight
workspace with its local QA evidence and wheel already present.
