"""
Project 13 - Consolidated Functional Environment QA

Purpose:
    Verify actual runtime compatibility before development.

All smoke-test data and artifacts are temporary.
No project dependencies are installed or modified.
"""

import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time

from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"

LOCK_FILE = OUTPUT / "dependency_candidate_lock.txt"
REPORT_FILE = OUTPUT / "environment_qa_report.json"

KERNEL_NAME = "financial-risk-detection-ml-deployment"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SHARED TEMPORARY TEST DATA
# ============================================================

def get_test_data():
    from sklearn.datasets import make_classification

    return make_classification(
        n_samples=120,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=42
    )


# ============================================================
# 3. FUNCTIONAL QA TESTS
# ============================================================

def qa_environment(work):
    from packaging.version import Version

    assert sys.prefix != sys.base_prefix, (
        "Python is not running inside a virtual environment."
    )

    expected_python = (
        ROOT / ".venv" / "Scripts" / "python.exe"
    ).resolve()

    assert Path(sys.executable).resolve() == expected_python
    assert platform.python_version() == "3.13.16"
    assert platform.architecture()[0] == "64bit"

    requirements = [
        line.strip()
        for line in LOCK_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip() and not line.startswith("#")
    ]

    assert len(requirements) == 172

    for requirement in requirements:
        package, expected = requirement.split("==", 1)
        installed = metadata.version(package)

        assert Version(installed) == Version(expected), (
            f"{package}: expected {expected}, "
            f"installed {installed}"
        )

    subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=True
    )

    print("Python:", platform.python_version())
    print("Executable:", sys.executable)
    print("Pinned package versions verified: 172/172")


def qa_numpy_scipy(work):
    import numpy as np
    from scipy import linalg, stats

    matrix = np.array([
        [4.0, 1.0],
        [2.0, 3.0]
    ])

    result = np.linalg.det(matrix)

    assert np.isclose(result, 10.0)

    inverse = linalg.inv(matrix)

    np.testing.assert_allclose(
        matrix @ inverse,
        np.eye(2),
        atol=1e-10
    )

    probability = stats.norm.cdf(0)

    assert np.isclose(probability, 0.5)

    print("NumPy:", metadata.version("numpy"))
    print("SciPy:", metadata.version("scipy"))
    print("Matrix determinant:", result)
    print("Scientific calculations verified")


def qa_pandas_pyarrow(work):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    df = pd.DataFrame({
        "transaction_id": ["T001", "T002", "T003"],
        "amount": [100.0, 250.0, 650.0],
        "is_fraud": [0, 1, 0]
    })

    assert df.shape == (3, 3)
    assert df["amount"].sum() == 1000.0

    csv_path = work / "sample.csv"

    df.to_csv(csv_path, index=False)
    csv_df = pd.read_csv(csv_path)

    pd.testing.assert_frame_equal(df, csv_df)

    parquet_path = work / "sample.parquet"

    table = pa.Table.from_pandas(
        df,
        preserve_index=False
    )

    pq.write_table(table, parquet_path)

    restored = pq.read_table(parquet_path).to_pandas()

    pd.testing.assert_frame_equal(df, restored)

    print("Pandas:", metadata.version("pandas"))
    print("PyArrow:", metadata.version("pyarrow"))
    print("CSV and Parquet round-trip: PASS")


def qa_sklearn(work):
    import numpy as np
    import pandas as pd

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import (
        StandardScaler,
        OneHotEncoder
    )

    X = pd.DataFrame({
        "amount": [100, 250, 500, 900, 1200, 1800],
        "channel": [
            "mobile", "web", "mobile",
            "web", "pos", "pos"
        ]
    })

    y = np.array([0, 0, 0, 1, 1, 1])

    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numerical, ["amount"]),
        ("category", categorical, ["channel"])
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        (
            "classifier",
            LogisticRegression(
                max_iter=500,
                random_state=42
            )
        )
    ])

    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (6, 2)
    assert np.isfinite(probabilities).all()

    unseen = pd.DataFrame({
        "amount": [750],
        "channel": ["unknown_channel"]
    })

    assert model.predict_proba(unseen).shape == (1, 2)

    print("scikit-learn:", metadata.version("scikit-learn"))
    print("ColumnTransformer: PASS")
    print("StandardScaler: PASS")
    print("OneHotEncoder: PASS")
    print("Logistic Regression: PASS")


def qa_xgboost(work):
    import numpy as np
    import joblib

    from xgboost import XGBClassifier

    X, y = get_test_data()

    model = XGBClassifier(
        n_estimators=10,
        max_depth=3,
        learning_rate=0.1,
        tree_method="hist",
        device="cpu",
        n_jobs=1,
        random_state=42,
        eval_metric="logloss"
    )

    model.fit(X, y)

    before = model.predict_proba(X)[:, 1]

    assert len(before) == len(X)
    assert np.isfinite(before).all()
    assert ((before >= 0) & (before <= 1)).all()

    model_path = work / "xgboost_smoke.joblib"

    joblib.dump(model, model_path)

    restored = joblib.load(model_path)

    after = restored.predict_proba(X)[:, 1]

    np.testing.assert_allclose(
        before,
        after,
        atol=1e-8
    )

    print("XGBoost:", metadata.version("xgboost"))
    print("CPU model training: PASS")
    print("Native runtime execution: PASS")
    print("Serialization parity: PASS")


def qa_isolation_forest(work):
    import numpy as np

    from sklearn.ensemble import IsolationForest

    rng = np.random.default_rng(42)

    normal = rng.normal(
        loc=0,
        scale=1,
        size=(100, 2)
    )

    unusual = np.array([[15.0, 15.0]])

    model = IsolationForest(
        n_estimators=30,
        contamination=0.05,
        random_state=42,
        n_jobs=1
    )

    model.fit(normal)

    normal_scores = model.score_samples(normal)
    unusual_score = model.score_samples(unusual)[0]

    assert np.isfinite(normal_scores).all()

    assert unusual_score < np.median(normal_scores)

    print("Isolation Forest training: PASS")
    print("Normal median score:", np.median(normal_scores))
    print("Unusual observation score:", unusual_score)
    print("Anomaly score verification: PASS")


def qa_joblib(work):
    import joblib
    import numpy as np

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    X, y = get_test_data()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=500,
                random_state=42
            )
        )
    ])

    pipeline.fit(X, y)

    before = pipeline.predict_proba(X)

    model_path = work / "pipeline.joblib"

    joblib.dump(pipeline, model_path)

    restored = joblib.load(model_path)

    after = restored.predict_proba(X)

    np.testing.assert_allclose(
        before,
        after,
        atol=1e-10
    )

    print("Joblib:", metadata.version("joblib"))
    print("Pipeline serialization: PASS")
    print("Pipeline deserialization: PASS")
    print("Prediction parity: PASS")
    print("Maximum difference:", np.max(abs(before - after)))


def qa_mlflow(work):
    import joblib
    import mlflow
    import numpy as np

    from mlflow.tracking import MlflowClient
    from sklearn.linear_model import LogisticRegression

    database = work / "tracking.db"

    tracking_uri = (
        "sqlite:///" + database.as_posix()
    )

    artifacts = work / "artifacts"
    artifacts.mkdir()

    mlflow.set_tracking_uri(tracking_uri)

    experiment_id = mlflow.create_experiment(
        "project_13_smoke_test",
        artifact_location=artifacts.as_uri()
    )

    X, y = get_test_data()

    model = LogisticRegression(
        max_iter=500,
        random_state=42
    )

    model.fit(X, y)

    model_path = work / "test_model.joblib"
    joblib.dump(model, model_path)

    metric = float(model.score(X, y))

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="environment_smoke_test"
    ) as run:

        run_id = run.info.run_id

        mlflow.log_param("random_state", 42)
        mlflow.log_param("model_type", "LogisticRegression")

        mlflow.log_metric("smoke_accuracy", metric)

        mlflow.log_artifact(str(model_path))

        mlflow.set_tag("purpose", "environment_qa")

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    retrieved = client.get_run(run_id)

    assert retrieved.info.status == "FINISHED"
    assert retrieved.data.params["random_state"] == "42"
    assert retrieved.data.tags["purpose"] == "environment_qa"

    assert np.isclose(
        retrieved.data.metrics["smoke_accuracy"],
        metric
    )

    downloaded = client.download_artifacts(
        run_id,
        "test_model.joblib"
    )

    restored = joblib.load(downloaded)

    np.testing.assert_allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
        atol=1e-10
    )

    assert database.exists()

    print("MLflow:", metadata.version("mlflow"))
    print("SQLite backend: PASS")
    print("Experiment creation: PASS")
    print("Parameter logging: PASS")
    print("Metric logging: PASS")
    print("Artifact logging and retrieval: PASS")
    print("Retrieved model prediction parity: PASS")


def qa_matplotlib(work):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(
        figsize=(4, 3)
    )

    axis.bar(
        ["Legitimate", "Fraud"],
        [95, 5]
    )

    axis.set_title("Temporary QA Chart")
    axis.set_ylabel("Transactions")

    chart_path = work / "smoke_chart.png"

    figure.savefig(chart_path, dpi=100)

    plt.close(figure)

    assert chart_path.exists()
    assert chart_path.stat().st_size > 0

    print("Matplotlib:", metadata.version("matplotlib"))
    print("PNG generation: PASS")


def qa_api(work):
    import socket
    import threading
    import time

    import httpx
    import joblib
    import numpy as np
    import uvicorn

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel, Field

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = get_test_data()

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=500,
                random_state=42
            )
        )
    ])

    pipeline.fit(X, y)

    model_path = work / "api_model.joblib"
    joblib.dump(pipeline, model_path)

    loaded_model = joblib.load(model_path)

    class PredictionRequest(BaseModel):
        features: list[float] = Field(
            min_length=5,
            max_length=5
        )

    app = FastAPI(
        title="Project 13 Temporary Smoke Test"
    )

    @app.get("/health")
    def health():
        return {"status": "healthy"}

    @app.post("/predict")
    def predict(request: PredictionRequest):

        features = np.array(
            request.features
        ).reshape(1, -1)

        probability = loaded_model.predict_proba(
            features
        )[0, 1]

        return {
            "risk_score": float(probability)
        }

    payload = {
        "features": X[0].tolist()
    }

    expected = float(
        pipeline.predict_proba(X[:1])[0, 1]
    )

    # In-process API testing

    with TestClient(app) as client:

        assert client.get("/health").status_code == 200

        response = client.post(
            "/predict",
            json=payload
        )

        assert response.status_code == 200

        assert np.isclose(
            response.json()["risk_score"],
            expected
        )

        invalid = client.post(
            "/predict",
            json={"features": [1, 2]}
        )

        assert invalid.status_code == 422

        schema = client.get("/openapi.json")

        assert schema.status_code == 200

        assert "/predict" in schema.json()["paths"]

        assert client.get("/docs").status_code == 200

    # Actual Uvicorn HTTP server test

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM
    )

    sock.bind(("127.0.0.1", 0))

    port = sock.getsockname()[1]

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning"
    )

    server = uvicorn.Server(config)

    thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [sock]},
        daemon=True
    )

    thread.start()

    try:
        deadline = time.monotonic() + 20

        while not server.started:
            if not thread.is_alive():
                raise RuntimeError(
                    "Uvicorn stopped during startup."
                )

            if time.monotonic() > deadline:
                raise TimeoutError(
                    "Uvicorn startup timed out."
                )

            time.sleep(0.1)

        base_url = f"http://127.0.0.1:{port}"

        with httpx.Client(
            timeout=10,
            trust_env=False
        ) as client:

            health_response = client.get(
                base_url + "/health"
            )

            assert health_response.status_code == 200

            result = client.post(
                base_url + "/predict",
                json=payload
            )

            assert result.status_code == 200

            assert np.isclose(
                result.json()["risk_score"],
                expected
            )

    finally:
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()

    assert not thread.is_alive()

    print("FastAPI:", metadata.version("fastapi"))
    print("Pydantic:", metadata.version("pydantic"))
    print("HTTPX:", metadata.version("httpx"))
    print("Uvicorn:", metadata.version("uvicorn"))
    print("Valid API request: PASS")
    print("Invalid request rejection: PASS")
    print("OpenAPI schema: PASS")
    print("Swagger documentation route: PASS")
    print("Live HTTP server: PASS")
    print("API prediction parity: PASS")


def qa_pytest(work):
    test_file = work / "test_environment_smoke.py"

    test_file.write_text(
        """
def test_arithmetic():
    assert 2 + 3 == 5


def test_probability():
    assert 0 <= 0.75 <= 1
""".strip(),
        encoding="utf-8"
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(test_file),
            "-q"
        ],
        check=True,
        cwd=work,
        timeout=60
    )

    print("pytest:", metadata.version("pytest"))
    print("Automated test execution: PASS")


def qa_jupyter(work):
    import nbformat

    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager

    manager = KernelSpecManager()

    specification = manager.get_kernel_spec(
        KERNEL_NAME
    )

    kernel_python = Path(
        specification.argv[0]
    ).resolve()

    assert kernel_python == Path(
        sys.executable
    ).resolve()

    notebook_code = f"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert Path(sys.executable).resolve() == Path(
    {str(Path(sys.executable).resolve())!r}
).resolve()

assert np.sum([1, 2, 3]) == 6

df = pd.DataFrame({{"amount": [100, 200]}})

assert df["amount"].sum() == 300

print("KERNEL_RUNTIME_PASS")
"""

    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell(
                notebook_code
            )
        ]
    )

    client = NotebookClient(
        notebook,
        timeout=60,
        kernel_name=KERNEL_NAME,
        resources={
            "metadata": {
                "path": str(work)
            }
        }
    )

    executed = client.execute()

    outputs = executed.cells[0].outputs

    output_text = "".join(
        item.get("text", "")
        for item in outputs
        if item.get("output_type") == "stream"
    )

    assert "KERNEL_RUNTIME_PASS" in output_text

    print("Jupyter:", metadata.version("jupyter"))
    print("ipykernel:", metadata.version("ipykernel"))
    print("Registered kernel:", KERNEL_NAME)
    print("Kernel executable:", kernel_python)
    print("Actual notebook execution: PASS")


# ============================================================
# 4. INDEPENDENT TEST REGISTRY
# ============================================================

CHECKS = {
    "QA-01": (
        "Python and pinned dependencies",
        qa_environment
    ),
    "QA-02": (
        "NumPy and SciPy",
        qa_numpy_scipy
    ),
    "QA-03": (
        "Pandas and PyArrow",
        qa_pandas_pyarrow
    ),
    "QA-04": (
        "scikit-learn preprocessing and training",
        qa_sklearn
    ),
    "QA-05": (
        "XGBoost native runtime",
        qa_xgboost
    ),
    "QA-06": (
        "Isolation Forest",
        qa_isolation_forest
    ),
    "QA-07": (
        "Joblib serialization",
        qa_joblib
    ),
    "QA-08": (
        "MLflow tracking and artifacts",
        qa_mlflow
    ),
    "QA-09": (
        "Matplotlib",
        qa_matplotlib
    ),
    "QA-10": (
        "FastAPI, Pydantic, HTTPX and Uvicorn",
        qa_api
    ),
    "QA-11": (
        "pytest execution",
        qa_pytest
    ),
    "QA-12": (
        "Jupyter kernel execution",
        qa_jupyter
    )
}


# ============================================================
# 5. ISOLATED TEST EXECUTION
# ============================================================

def run_all_checks():

    print("=" * 72)
    print("PROJECT 13 - FUNCTIONAL ENVIRONMENT QA")
    print("=" * 72)

    results = []

    environment = os.environ.copy()

    environment.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONIOENCODING": "utf-8",
        "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING": "false"
    })

    for check_id, (description, _) in CHECKS.items():

        print(
            f"\n[{check_id}] {description}",
            flush=True
        )

        start = time.perf_counter()

        try:

            with tempfile.TemporaryDirectory(
                prefix="project13_qa_"
            ) as temporary:

                process = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--check",
                        check_id,
                        temporary
                    ],
                    cwd=temporary,
                    env=environment,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=240
                )

                status = (
                    "PASS"
                    if process.returncode == 0
                    else "FAIL"
                )

                stdout = process.stdout
                stderr = process.stderr
                return_code = process.returncode

        except Exception as error:

            status = "FAIL"
            stdout = ""
            stderr = repr(error)
            return_code = None

        elapsed = round(
            time.perf_counter() - start,
            2
        )

        if stdout.strip():
            print(stdout.strip())

        if stderr.strip() and status == "FAIL":
            print("\nERROR DETAILS:")
            print(stderr.strip())

        print(
            f"RESULT: {status} | "
            f"Duration: {elapsed} seconds"
        )

        results.append({
            "check_id": check_id,
            "description": description,
            "status": status,
            "duration_seconds": elapsed,
            "return_code": return_code,
            "stdout": stdout,
            "stderr": stderr
        })

    return results


# ============================================================
# 6. REPORT GENERATION
# ============================================================

def main():

    results = run_all_checks()

    total = len(results)

    passed = sum(
        item["status"] == "PASS"
        for item in results
    )

    failed = total - passed

    overall = (
        "PASS" if failed == 0 else "FAIL"
    )

    report = {
        "project": "Project 13",
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "total_test_groups": total,
        "passed": passed,
        "failed": failed,
        "overall_status": overall,
        "docker_status": "PENDING_SEPARATE_PREFLIGHT",
        "results": results
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("FINAL ENVIRONMENT QA SUMMARY")
    print("=" * 72)

    for item in results:

        print(
            f"{item['check_id']} | "
            f"{item['description']:<43} | "
            f"{item['status']}"
        )

    print("-" * 72)

    print("Total test groups:", total)
    print("Passed:", passed)
    print("Failed:", failed)
    print("PYTHON ENVIRONMENT QA:", overall)
    print("DOCKER QA: PENDING")
    print("Report:", REPORT_FILE)

    print("=" * 72)

    sys.exit(0 if overall == "PASS" else 1)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) == 4 and sys.argv[1] == "--check":

        check_id = sys.argv[2]
        work_directory = Path(sys.argv[3])

        CHECKS[check_id][1](work_directory)

    else:
        main()