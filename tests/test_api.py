"""In-process API regression tests with FastAPI TestClient."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from api.main import app, create_app
from api.inference import MODEL_SHA256, THRESHOLD
from api.schemas import PredictionResponse, BatchPredictionResponse

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def cases():
    ref = json.loads((ROOT / 'models/inference_reference.json').read_bytes())
    assert ref['source_partition'] == 'validation' and len(ref['cases']) == 12
    assert ref['model_sha256'] == MODEL_SHA256 and ref['threshold'] == THRESHOLD
    return ref['cases']


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_root(client):
    r = client.get('/')
    assert r.status_code == 200 and r.json()['model_version'] == '1.0.0'


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200 and r.json() == {'status':'healthy','model_loaded':True,'model_version':'1.0.0'}


def test_model_info(client):
    r = client.get('/model-info')
    assert r.status_code == 200
    info = r.json()
    assert info['model_sha256'] == MODEL_SHA256 and info['threshold'] == THRESHOLD
    assert info['encoded_feature_count'] == 46 and len(info['raw_input_columns']) == 12


def test_openapi_and_swagger(client):
    r = client.get('/openapi.json')
    assert r.status_code == 200
    assert set(r.json()['paths']) == {'/','/health','/model-info','/predict','/predict-batch'}
    assert client.get('/docs').status_code == 200


def verify_prediction(payload, case):
    response = PredictionResponse.model_validate(payload)
    assert response.risk_score == pytest.approx(case['expected_score'], rel=1e-6, abs=1e-7)
    assert response.review_required is bool(case['expected_flag'])
    assert response.threshold == THRESHOLD and response.model_version == '1.0.0'


def test_all_single_predictions(client, cases):
    for case in cases:
        r = client.post('/predict', json=case['input'])
        assert r.status_code == 200
        verify_prediction(r.json(), case)


def test_batch_predictions(client, cases):
    r = client.post('/predict-batch', json={'transactions':[c['input'] for c in cases]})
    assert r.status_code == 200
    batch = BatchPredictionResponse.model_validate(r.json())
    assert batch.count == len(cases) == 12
    for response, case in zip(batch.predictions, cases):
        verify_prediction(response.model_dump(), case)


@pytest.mark.parametrize('field,value', [
    ('transaction_amount', -1), ('payment_channel','unsupported'),
    ('new_device_flag',7), ('is_fraud',1), ('transaction_amount','1000'),
    ('avg_transaction_amount_30d',0), ('transaction_timestamp','2026-02-30T00:00:00'),
])
def test_invalid_fields(client, cases, field, value):
    r = client.post('/predict', json={**cases[0]['input'], field:value})
    assert r.status_code == 422
    assert r.json()['detail'] and all('input' not in e for e in r.json()['detail'])


def test_missing_required_field(client, cases):
    raw = dict(cases[0]['input']); raw.pop('transaction_amount')
    assert client.post('/predict', json=raw).status_code == 422


def test_malformed_json(client):
    assert client.post('/predict', content='{broken', headers={'Content-Type':'application/json'}).status_code == 422


def test_batch_limits(client, cases):
    raw = cases[0]['input']
    for transactions in ([], [raw]*101, [raw, {**raw,'new_device_flag':8}]):
        assert client.post('/predict-batch', json={'transactions':transactions}).status_code == 422
    r = client.post('/predict-batch', json={'transactions':[raw]*100})
    assert r.status_code == 200
    batch = BatchPredictionResponse.model_validate(r.json())
    assert batch.count == 100
    for response in batch.predictions:
        verify_prediction(response.model_dump(), cases[0])


def test_wrong_method_and_unknown_route(client):
    assert client.get('/predict').status_code == 405
    assert client.get('/not-a-route').status_code == 404


def test_model_unavailable(cases):
    def fail():
        raise RuntimeError('Simulated startup failure for pytest')
    with TestClient(create_app(fail)) as unavailable:
        assert unavailable.get('/health').status_code == 503
        assert unavailable.get('/model-info').status_code == 503
        assert unavailable.post('/predict',json=cases[0]['input']).status_code == 503
        assert unavailable.post('/predict-batch',json={'transactions':[cases[0]['input']]}).status_code == 503


def test_exact_threshold_contract():
    for score, flag in [(THRESHOLD,True),(THRESHOLD-1e-10,False)]:
        response = PredictionResponse(model_version='1.0.0',risk_score=score,threshold=THRESHOLD,review_required=flag,decision='FLAG_FOR_REVIEW' if flag else 'NO_REVIEW_FLAG')
        assert response.review_required is flag
    with pytest.raises(ValueError):
        PredictionResponse(model_version='1.0.0',risk_score=THRESHOLD,threshold=THRESHOLD,review_required=False,decision='NO_REVIEW_FLAG')
