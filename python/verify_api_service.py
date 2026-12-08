"""Phase 4.3/4.4 local smoke verification. No fit or held-out scoring."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from api.main import app, create_app
from api.inference import MODEL_SHA256, THRESHOLD


def main():
    models = ROOT / 'models'
    ref = json.loads((models / 'inference_reference.json').read_bytes())
    cases = ref['cases']
    raw = cases[0]['input']
    watched = [models / name for name in ('selected_pipeline.joblib','model_metadata.json','feature_schema.json','threshold_config.json','inference_reference.json')]
    watched += [ROOT / name for name in ('python/preprocessing.py','requirements.txt','requirements-lock.txt','requirements-api.txt','data/transactions.csv','output/selection_freeze.json','output/heldout_prediction_receipt.json','output/reports/heldout_test_scores.csv')]
    def hashes():
        return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
    before = hashes()
    results = []
    def check(name, ok):
        ok = bool(ok)
        results.append({'check': name, 'status': 'PASS' if ok else 'FAIL'})
        print(f'{name:<59} | {"PASS" if ok else "FAIL"}', flush=True)
        if not ok:
            raise AssertionError(name)
    def compare(rows):
        return len(rows) == len(cases) and all(math.isclose(r['risk_score'], c['expected_score'], rel_tol=1e-6, abs_tol=1e-7) and r['review_required'] is bool(c['expected_flag']) and r['threshold'] == THRESHOLD and r['model_version']=='1.0.0' and r['decision']==('FLAG_FOR_REVIEW' if c['expected_flag'] else 'NO_REVIEW_FLAG') for r,c in zip(rows,cases))
    print('===== LOCAL API SERVICE QA =====')
    check('Schema QA prerequisite passed', json.loads((ROOT/'output/api_schema_qa.json').read_bytes())['overall_status']=='PASS')
    check('Frozen model hash correct', before['models/selected_pipeline.joblib']==MODEL_SHA256)
    with TestClient(app) as client:
        h = client.get('/health')
        if h.status_code != 200:
            print('Health response:',h.text)
        check('Startup health and model readiness', h.status_code==200 and h.json()['model_loaded'] is True)
        service = app.state.service
        check('Root endpoint', client.get('/').status_code==200)
        info = client.get('/model-info')
        check('Model metadata and exact policy', info.status_code==200 and info.json()['model_sha256']==MODEL_SHA256 and info.json()['threshold']==THRESHOLD and info.json()['encoded_feature_count']==46)
        schema = client.get('/openapi.json')
        check('OpenAPI endpoint contract', schema.status_code==200 and set(schema.json()['paths'])=={'/','/health','/model-info','/predict','/predict-batch'})
        check('Swagger HTML accessible', client.get('/docs').status_code==200)
        responses = [client.post('/predict', json=c['input']) for c in cases]
        check('All 12 single requests successful', len(responses)==12 and all(r.status_code==200 for r in responses))
        single = [r.json() for r in responses]
        check('All 12 single scores and flags match', compare(single))
        batch = client.post('/predict-batch', json={'transactions':[c['input'] for c in cases]})
        check('Batch response count and status', batch.status_code==200 and batch.json()['count']==12)
        batch_rows = batch.json()['predictions']
        check('All 12 batch scores and flags match', compare(batch_rows))
        check('Single and batch parity', all(math.isclose(a['risk_score'],b['risk_score'],rel_tol=1e-6,abs_tol=1e-7) and a['review_required']==b['review_required'] for a,b in zip(single,batch_rows)))
        check('Both review decisions represented', {r['review_required'] for r in single}=={True,False})
        check('Same model instance reused', app.state.service is service)
        check('Invalid amount returns 422', client.post('/predict',json={**raw,'transaction_amount':-1}).status_code==422)
        check('Extra target field returns 422', client.post('/predict',json={**raw,'is_fraud':1}).status_code==422)
        check('Empty and oversized batches return 422', all(client.post('/predict-batch',json={'transactions':r}).status_code==422 for r in [[],[raw]*101]))
        check('100-record batch accepted', (lambda r:r.status_code==200 and r.json()['count']==100)(client.post('/predict-batch',json={'transactions':[raw]*100})))
        check('Wrong method returns 405', client.get('/predict').status_code==405)
        check('Unknown route returns 404', client.get('/not-a-route').status_code==404)
    check('Lifecycle shutdown releases model', app.state.service is None)
    def unavailable():
        raise RuntimeError('Simulated startup failure for QA')
    with TestClient(create_app(unavailable)) as client:
        check('Failed startup health returns 503', client.get('/health').status_code==503)
        check('Unavailable model refuses prediction and metadata', client.post('/predict',json=raw).status_code==503 and client.post('/predict-batch',json={'transactions':[raw]}).status_code==503 and client.get('/model-info').status_code==503)
    check('Frozen artifacts and test evidence unchanged', hashes()==before)
    max_single=max(abs(r['risk_score']-c['expected_score']) for r,c in zip(single,cases))
    max_batch=max(abs(r['risk_score']-c['expected_score']) for r,c in zip(batch_rows,cases))
    assert len(results)==24
    report={'overall_status':'PASS','qa_passed':len(results),'qa_total':len(results),'checks':results,'model_sha256':MODEL_SHA256,'threshold':THRESHOLD,'reference_cases':12,'single_max_abs_difference':max_single,'batch_max_abs_difference':max_batch,'retraining_performed':False,'new_test_predictions':0,'transport':'in-process TestClient; live HTTP pending'}
    (ROOT/'output/api_service_qa.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nSingle max absolute difference:',max_single)
    print('Batch max absolute difference:',max_batch)
    print('Example verified response:',json.dumps(single[0],indent=2))
    print('API SERVICE QA: 24/24 PASS')
    print('Retraining performed: NO | New test predictions: 0')
    print('Live HTTP and Docker parity: PENDING')

if __name__=='__main__':
    main()
