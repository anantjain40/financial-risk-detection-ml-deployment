import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent


def preprocessing():
    return ColumnTransformer([
        ("numeric", StandardScaler(), ["amount"]),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            ["channel"]
        )
    ])


def calculate_scores(models, rows):
    X = pd.DataFrame(rows)

    return {
        "logistic_regression":
            models["logistic"].predict_proba(X)[:, 1].tolist(),

        "xgboost":
            models["xgboost"].predict_proba(X)[:, 1].tolist(),

        "isolation_forest":
            models["isolation"].score_samples(X).tolist()
    }


def prepare():
    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "amount": rng.integers(50, 2000, size=120),
        "channel": rng.choice(
            ["mobile", "web", "pos"],
            size=120
        )
    })

    y = (
        (X["amount"] > 1400) |
        (
            (X["amount"] > 1000) &
            (X["channel"] == "web")
        )
    ).astype(int)

    models = {
        "logistic": Pipeline([
            ("preprocessing", preprocessing()),
            ("model", LogisticRegression(
                max_iter=500,
                random_state=42
            ))
        ]),

        "xgboost": Pipeline([
            ("preprocessing", preprocessing()),
            ("model", XGBClassifier(
                n_estimators=10,
                max_depth=3,
                tree_method="hist",
                device="cpu",
                n_jobs=1,
                random_state=42,
                eval_metric="logloss"
            ))
        ]),

        "isolation": Pipeline([
            ("preprocessing", preprocessing()),
            ("model", IsolationForest(
                n_estimators=30,
                contamination=0.05,
                random_state=42,
                n_jobs=1
            ))
        ])
    }

    models["logistic"].fit(X, y)
    models["xgboost"].fit(X, y)
    models["isolation"].fit(X)

    rows = [
        {"amount": 200.0, "channel": "mobile"},
        {"amount": 1100.0, "channel": "web"},
        {"amount": 1900.0, "channel": "pos"},
        {"amount": 5000.0, "channel": "unseen"}
    ]

    expected = calculate_scores(models, rows)

    joblib.dump(models, ROOT / "models.joblib")

    restored = joblib.load(ROOT / "models.joblib")
    restored_scores = calculate_scores(restored, rows)

    for name in expected:
        np.testing.assert_allclose(
            expected[name],
            restored_scores[name],
            rtol=1e-10,
            atol=1e-10
        )

    (ROOT / "request.json").write_text(
        json.dumps({"rows": rows}, indent=2),
        encoding="utf-8"
    )

    (ROOT / "expected.json").write_text(
        json.dumps(expected, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print("Windows reference models: 3/3 PASS")
    print("Windows prediction parity: PASS")
    print("Reference observations:", len(rows))
    print("Reference numerical scores: 12")
    print("XGBoost version:", xgboost.__version__)


def serve():
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel, Field

    models = joblib.load(ROOT / "models.joblib")

    class Transaction(BaseModel):
        amount: float = Field(ge=0)
        channel: str = Field(min_length=1)

    class PredictionRequest(BaseModel):
        rows: list[Transaction] = Field(
            min_length=1,
            max_length=100
        )

    app = FastAPI(title="Project 13 Container Smoke Test")

    @app.get("/health")
    def health():
        return {
            "status": "healthy",
            "models_loaded": len(models)
        }

    @app.post("/predict")
    def predict(request: PredictionRequest):
        rows = [
            row.model_dump()
            for row in request.rows
        ]

        return calculate_scores(models, rows)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="warning"
    )


def compare():
    expected = json.loads(
        (ROOT / "expected.json").read_text(encoding="utf-8")
    )

    actual = json.load(sys.stdin)

    assert set(expected) == set(actual)

    results = {}

    for name in expected:
        windows = np.asarray(expected[name], dtype=float)
        linux = np.asarray(actual[name], dtype=float)

        assert windows.shape == linux.shape
        assert np.isfinite(linux).all()

        np.testing.assert_allclose(
            windows,
            linux,
            rtol=1e-6,
            atol=1e-7
        )

        results[name] = {
            "observations": len(windows),
            "maximum_absolute_difference":
                float(np.max(np.abs(windows - linux))),
            "status": "PASS"
        }

    print(json.dumps({
        "models_verified": len(results),
        "predictions_verified": sum(
            item["observations"]
            for item in results.values()
        ),
        "relative_tolerance": 1e-6,
        "absolute_tolerance": 1e-7,
        "results": results,
        "overall_status": "PASS"
    }, indent=2))


if __name__ == "__main__":
    assert sys.version_info[:3] == (3, 13, 16)

    actions = {
        "prepare": prepare,
        "serve": serve,
        "compare": compare
    }

    actions[sys.argv[1]]()
