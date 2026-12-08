"""Project 13: finalize verified dependency locks and preflight evidence.
Run using the existing Windows project virtual environment.
"""

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlparse

from packaging.utils import canonicalize_name
from packaging.version import Version


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
DOCKER = OUTPUT / "docker_preflight"


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def get_packages(report):
    return {
        canonicalize_name(item["metadata"]["name"]):
        item["metadata"]["version"]
        for item in report["install"]
    }


print("\n===== 1. VERIFY EXISTING QA EVIDENCE =====")

windows_qa = read_json(
    OUTPUT / "environment_qa_report.json"
)

parity = read_json(
    DOCKER / "parity_report.json"
)

assert windows_qa["overall_status"] == "PASS"
assert windows_qa["passed"] == 12
assert windows_qa["failed"] == 0

assert parity["overall_status"] == "PASS"
assert parity["models_verified"] == 3
assert parity["predictions_verified"] == 12
assert set(parity["results"]) == {"logistic_regression", "xgboost", "isolation_forest"}
assert all(item["observations"] == 4 and item["maximum_absolute_difference"] == 0.0 for item in parity["results"].values())

assert platform.python_version() == "3.13.16"
assert sys.prefix != sys.base_prefix
assert Path(sys.executable).resolve() == (ROOT / ".venv" / "Scripts" / "python.exe").resolve()

assert all(
    item["status"] == "PASS"
    for item in parity["results"].values()
)

print("Windows functional QA: 12/12 PASS")
print("Docker model parity: 3/3 PASS")
print("Docker numerical parity: 12/12 PASS")


print("\n===== 2. VERIFY WINDOWS DEPENDENCIES =====")

windows_report = read_json(
    OUTPUT / "dependency_resolution.json"
)

windows_packages = get_packages(windows_report)

assert len(windows_packages) == 172

for name, version in windows_packages.items():

    installed = metadata.version(name)

    assert Version(installed) == Version(version), (
        name, version, installed
    )

direct_packages = {
    canonicalize_name(item["metadata"]["name"]):
    item["metadata"]["version"]
    for item in windows_report["install"]
    if item.get("requested")
}

assert len(direct_packages) == 15

subprocess.run(
    [sys.executable, "-m", "pip", "check"],
    check=True
)

print("Direct Windows dependencies:", len(direct_packages))
print("Total Windows dependencies:", len(windows_packages))
print("Windows package version reconciliation: PASS")


print("\n===== 3. VERIFY SQLALCHEMY RECOVERY =====")

recovery = read_json(
    OUTPUT / "sqlalchemy_recovery_report.json"
)

wheel_name = "sqlalchemy-2.1.10-py3-none-any.whl"

wheel = (
    OUTPUT /
    "preflight_wheels" /
    wheel_name
)

expected_hash = (
    "36e0fa81c6913ea27d3d7785a9ee93e3d"
    "136563cb70b24b87286de3cd37cf12c"
)

assert recovery["recovery_status"] == "PASS"
assert recovery["sha256"] == expected_hash
assert wheel.exists()
assert sha256(wheel) == expected_hash

assert metadata.version("SQLAlchemy") == "2.1.10"

native_files = [
    str(file)
    for file in metadata.files("SQLAlchemy") or []
    if str(file).lower().endswith(
        (".pyd", ".dll", ".so")
    )
]

assert not native_files

print("SQLAlchemy version: 2.1.10")
print("SQLAlchemy wheel integrity: PASS")
print("Native binary files:", len(native_files))


print("\n===== 4. VERIFY PORTABLE SQLALCHEMY DOWNLOAD URL =====")

with urlopen(
    "https://pypi.org/pypi/SQLAlchemy/2.1.10/json",
    timeout=60
) as response:

    pypi = json.load(response)

matches = [
    item
    for item in pypi["urls"]
    if item["filename"] == wheel_name
    and item["digests"]["sha256"] == expected_hash
]

assert len(matches) == 1

wheel_url = matches[0]["url"]

parsed = urlparse(wheel_url)

assert parsed.scheme == "https"
assert parsed.hostname == "files.pythonhosted.org"

sqlalchemy_requirement = (
    "SQLAlchemy @ "
    + wheel_url
    + "#sha256="
    + expected_hash
)

print("Official PyPI wheel URL: PASS")
print("Published checksum reconciliation: PASS")


print("\n===== 5. VERIFY LINUX DEPENDENCIES =====")

linux_report = read_json(
    DOCKER / "linux_resolution.json"
)

linux_packages = get_packages(linux_report)

assert len(linux_packages) == 25

linux_lock = {}

for line in (
    DOCKER / "requirements-linux-lock.txt"
).read_text(encoding="utf-8-sig").splitlines():

    line = line.strip()

    if not line or line.startswith("#"):
        continue

    name, version = line.split("==", 1)

    linux_lock[canonicalize_name(name)] = version

assert linux_packages == linux_lock

assert linux_packages["xgboost-cpu"] == "3.4.1"
assert "xgboost" not in linux_packages

shared_packages = set(windows_packages) & set(
    linux_packages
)

for name in shared_packages:

    assert Version(windows_packages[name]) == Version(
        linux_packages[name]
    ), name

print("Linux dependencies:", len(linux_packages))
print("Shared Windows/Linux dependencies:", len(shared_packages))
print("Linux dependency reconciliation: PASS")
print("Shared package version parity: PASS")


print("\n===== 6. VERIFY DOCKER BASE IMAGE =====")

base_image = (
    DOCKER / "base_image_digest.txt"
).read_text(encoding="utf-8-sig").strip()

expected_base_image = (
    "python@sha256:"
    "73aa5faee130c60da030e105ec971ccf5"
    "7473fbd22ce73bd6fc9ba99a40b838d"
)

assert base_image == expected_base_image

image_id = (
    DOCKER / "image_id.txt"
).read_text(encoding="utf-8-sig").strip()

assert image_id.startswith("sha256:") and len(image_id) == 71

health = read_json(
    DOCKER / "health_response.json"
)

assert health["status"] == "healthy"
assert health["models_loaded"] == 3

print("Python base image digest: PASS")
print("Container health evidence: PASS")


print("\n===== 7. GENERATE FINAL DEPENDENCY FILES =====")

direct_lines = [
    "# Project 13 - direct development dependencies",
    "# Windows reproducible installation:",
    "# python -m pip install --only-binary=:all: -r requirements-lock.txt",
    ""
]

direct_lines += [
    f"{name}=={version}"
    for name, version in sorted(direct_packages.items())
]

(ROOT / "requirements.txt").write_text(
    "\n".join(direct_lines) + "\n",
    encoding="utf-8"
)

windows_lines = [
    "# Project 13 - verified Windows dependency lock",
    "# Python 3.13.16 / Windows AMD64",
    "# SQLAlchemy uses the verified pure-Python wheel.",
    ""
]

for name, version in sorted(windows_packages.items()):

    if name == "sqlalchemy":
        windows_lines.append(sqlalchemy_requirement)
    else:
        windows_lines.append(f"{name}=={version}")

(ROOT / "requirements-lock.txt").write_text(
    "\n".join(windows_lines) + "\n",
    encoding="utf-8"
)

linux_lines = [
    "# Project 13 - verified Linux inference dependencies",
    "# Python 3.13.16 / Linux AMD64",
    ""
]

linux_lines += [
    f"{name}=={version}"
    for name, version in sorted(linux_packages.items())
]

(ROOT / "requirements-api.txt").write_text(
    "\n".join(linux_lines) + "\n",
    encoding="utf-8"
)

print("requirements.txt: CREATED")
print("requirements-lock.txt: CREATED")
print("requirements-api.txt: CREATED")


print("\n===== 8. GENERATE DEPENDENCY MANIFEST =====")

manifest = {
    "project": "Project 13",
    "generated_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "development_environment": {
        "os": "Windows 11 Home Single Language",
        "architecture": "AMD64",
        "python": platform.python_version(),
        "pip": metadata.version("pip"),
        "direct_dependency_count": 15,
        "total_dependency_count": 172,
        "functional_qa_passed": 12,
        "functional_qa_failed": 0,
        "packages": dict(
            sorted(windows_packages.items())
        )
    },

    "sqlalchemy_recovery": {
        "version": "2.1.10",
        "wheel": wheel_name,
        "url": wheel_url,
        "sha256": expected_hash,
        "native_binary_count": 0,
        "security_settings_modified": False,
        "status": "PASS"
    },

    "deployment_environment": {
        "host": "Ubuntu 24.04.5 LTS on WSL 2",
        "docker_engine": "29.10.1",
        "architecture": "linux/amd64",
        "python": "3.13.16",
        "python_base_image": base_image,
        "preflight_image_id": image_id,
        "dependency_count": 25,
        "packages": dict(
            sorted(linux_packages.items())
        )
    },

    "cross_platform_verification": {
        "models_verified": 3,
        "predictions_verified": 12,
        "relative_tolerance": parity["relative_tolerance"],
        "absolute_tolerance": parity["absolute_tolerance"],
        "results": parity["results"],
        "status": "PASS"
    },

    "preflight_resource_snapshot": {
        "container_memory_mib": 126.6,
        "container_memory_limit_mib": 1024,
        "container_cpu_percent": 0.36,
        "image_disk_usage_mb": 709,
        "image_content_size_mb": 164,
        "measurement_type": "Single preflight snapshot"
    },

    "dependency_file_hashes": {
        name: sha256(ROOT / name)
        for name in [
            "requirements.txt",
            "requirements-lock.txt",
            "requirements-api.txt"
        ]
    },

    "verification_scope": "Installed Windows versions and saved Docker preflight evidence; no live Docker rebuild",
    "overall_status": "PASS"
}

manifest_path = OUTPUT / "dependency_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("Dependency manifest: CREATED")


print("\n===== 9. GENERATE ENVIRONMENT DOCUMENTATION =====")

documentation = f"""# Project 13 - Environment Setup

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
.\\.venv\\Scripts\\Activate.ps1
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

- Wheel: {wheel_name}
- SHA-256: {expected_hash}
- The Windows lock references the exact wheel URL with its checksum.

## Verified Linux inference environment

- Ubuntu 24.04.5 LTS on WSL 2
- Docker Engine 29.10.1, Linux AMD64
- Python 3.13.16
- 25 pinned inference dependencies
- XGBoost CPU-only distribution
- Base image: {base_image}
- Preflight image ID: {image_id}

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
"""

docs = ROOT / "docs"
docs.mkdir(exist_ok=True)
(docs / "environment_setup.md").write_text(documentation, encoding="utf-8")
print("Environment setup documentation: CREATED")

print("\n===== 10. FINAL FREEZE QA =====")

for filename, expected_count in (
    ("requirements.txt", 15),
    ("requirements-lock.txt", 172),
    ("requirements-api.txt", 25),
):
    path = ROOT / filename
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    assert len(lines) == expected_count, (filename, len(lines))
    assert sha256(path) == manifest["dependency_file_hashes"][filename]

assert sqlalchemy_requirement in (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
assert read_json(manifest_path) == manifest

for path in (ROOT / "requirements.txt", ROOT / "requirements-lock.txt",
             ROOT / "requirements-api.txt", manifest_path,
             docs / "environment_setup.md"):
    assert path.is_file() and path.stat().st_size > 0
    print(path.relative_to(ROOT), "|", path.stat().st_size, "bytes")

print("\n===== FINAL DEPENDENCY FREEZE SUMMARY =====")
print("Windows direct dependencies: 15")
print("Windows locked dependencies: 172")
print("Linux locked dependencies: 25")
print("SQLAlchemy wheel verification: PASS")
print("Docker base image verification: PASS")
print("Windows package reconciliation: PASS")
print("Linux package reconciliation: PASS")
print("Cross-platform version parity: PASS")
print("Cross-platform prediction parity: PASS")
print("Dependency files and manifest: PASS")
print("Packages modified: 0")
print("FINAL DEPENDENCY FREEZE: PASS")
print("===== DEPENDENCY FREEZE COMPLETE =====")
