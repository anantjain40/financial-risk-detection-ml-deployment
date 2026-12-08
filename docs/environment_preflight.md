# Phase 1 environment gate
1. Inspect available Python versions, OS build, CPU, memory, disk, virtualization, WSL and Docker.
2. Review official wheel metadata and resolve dependencies with pip `--dry-run --only-binary=:all: --report`. Select supported Python and versions before installation. No changes to old environments.
3. Install in project `.venv`; run real native-library tests, MLflow logging, serialization, HTTP request validation, pytest, Uvicorn and Jupyter kernel check. Run `python -m pip check`.
4. Verify Docker runtime and minimal end-to-end model service on Linux, or document blocker. Check inference dependency compatibility independently.
5. Freeze verified versions and manifests. Never disable Windows security protections. No development until applicable essential checks pass.

Starter requirement lists are provisional, not certified installation instructions. `environment_qa.py` is a placeholder until the host and versions are known.
