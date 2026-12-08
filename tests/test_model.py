"""Regression tests for the frozen model. No fitting or test-partition scoring."""
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from api.inference import MODEL_SHA256, THRESHOLD, InferenceService
from api.schemas import TransactionInput
from python.preprocessing import RAW_COLUMNS, MODEL_FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'


@pytest.fixture(scope='module')
def reference():
    ref = json.loads((MODELS / 'inference_reference.json').read_bytes())
    assert ref['source_partition'] == 'validation'
    assert ref['threshold'] == THRESHOLD and ref['model_sha256'] == MODEL_SHA256
    assert len(ref['cases']) == 12
    return ref['cases']


@pytest.fixture(scope='module')
def pipeline():
    data = (MODELS / 'selected_pipeline.joblib').read_bytes()
    assert hashlib.sha256(data).hexdigest() == MODEL_SHA256
    return joblib.load(io.BytesIO(data))


@pytest.fixture(scope='module')
def frame(reference):
    return pd.DataFrame([c['input'] for c in reference], columns=RAW_COLUMNS)


def test_model_artifact_loads(pipeline):
    assert list(pipeline.named_steps) == ['features', 'encode', 'model']
    assert list(pipeline.classes_) == [0, 1]


def test_feature_schema(pipeline):
    schema = json.loads((MODELS / 'feature_schema.json').read_bytes())
    assert schema['raw_input_columns'] == RAW_COLUMNS == list(TransactionInput.model_fields)
    assert schema['model_features'] == MODEL_FEATURES
    assert len(RAW_COLUMNS) == 12 and len(MODEL_FEATURES) == 14
    assert len(pipeline.named_steps['encode'].get_feature_names_out()) == 46


def test_valid_transaction_prediction(pipeline, frame):
    assert pipeline.predict_proba(frame.iloc[[0]]).shape == (1, 2)
    assert np.isclose(pipeline.predict_proba(frame.iloc[[0]]).sum(), 1)


def test_scores_finite_and_bounded(pipeline, frame):
    scores = pipeline.predict_proba(frame)[:, 1]
    assert scores.shape == (12,)
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()


def test_threshold_decisions(pipeline, frame, reference):
    scores = pipeline.predict_proba(frame)[:, 1]
    flags = (scores >= THRESHOLD).astype(int)
    np.testing.assert_array_equal(flags, [c['expected_flag'] for c in reference])
    assert set(flags) == {0, 1}


def test_reloaded_model_reference_parity(pipeline, frame, reference):
    expected = [c['expected_score'] for c in reference]
    batch = pipeline.predict_proba(frame)[:, 1]
    single = [pipeline.predict_proba(frame.iloc[[i]])[0, 1] for i in range(len(frame))]
    np.testing.assert_allclose(batch, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(single, expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(np.asarray(single) >= THRESHOLD, np.asarray(batch) >= THRESHOLD)


def test_feature_transformation(pipeline, frame):
    original = frame.copy(deep=True)
    direct = build_features(frame)
    pd.testing.assert_frame_equal(direct, pipeline.named_steps['features'].transform(frame))
    np.testing.assert_allclose(direct['amount_ratio'], frame['transaction_amount'] / frame['avg_transaction_amount_30d'])
    assert direct.shape == (12, 14)
    assert pipeline.named_steps['encode'].transform(direct).shape == (12, 46)
    pd.testing.assert_frame_equal(frame, original)


def test_service_matches_reference(reference):
    service = InferenceService()
    responses = service.predict_batch([TransactionInput.model_validate(c['input']) for c in reference])
    assert len(responses) == 12
    for response, case in zip(responses, reference):
        assert response.risk_score == pytest.approx(case['expected_score'], rel=1e-6, abs=1e-7)
        assert response.review_required is bool(case['expected_flag'])
        assert response.threshold == THRESHOLD
