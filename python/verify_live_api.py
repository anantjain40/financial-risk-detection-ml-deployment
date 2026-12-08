"""Live HTTP regression checks, reusable for Windows or the Linux container.
Run from project root with the server already running. No fit or held-out scoring.
"""
import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODEL_SHA256 = '956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30'
THRESHOLD = 0.6168869137763977


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--label', choices=['windows','docker'], default='windows')
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme != 'http' or url.hostname not in ('127.0.0.1','localhost') or url.username or url.password or url.path not in ('','/') or url.query or url.fragment:
        parser.error('Use a local HTTP base URL only, e.g. http://127.0.0.1:8000')
    watched = [ROOT / name for name in ('models/selected_pipeline.joblib','models/model_metadata.json','models/feature_schema.json','models/threshold_config.json','models/inference_reference.json','python/preprocessing.py','requirements.txt','requirements-lock.txt','requirements-api.txt','data/transactions.csv','output/selection_freeze.json','output/heldout_prediction_receipt.json','output/reports/heldout_test_scores.csv')]
    def hashes():
        return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in watched}
    before = hashes()
    ref = json.loads((ROOT/'models/inference_reference.json').read_bytes())
    cases = ref['cases']; raw = cases[0]['input']
    checks = []
    def check(name, ok):
        ok = bool(ok)
        print(f'{name:<60} | {"PASS" if ok else "FAIL"}', flush=True)
        checks.append({'check':name,'status':'PASS' if ok else 'FAIL'})
        if not ok: raise AssertionError(name)
    def matches(row, case):
        return (set(row)=={'model_version','risk_score','threshold','review_required','decision'} and row['model_version']=='1.0.0' and type(row['risk_score']) in (int,float) and math.isfinite(row['risk_score']) and 0<=row['risk_score']<=1 and math.isclose(row['risk_score'],case['expected_score'],rel_tol=1e-6,abs_tol=1e-7) and row['threshold']==THRESHOLD and row['review_required'] is bool(case['expected_flag']) and row['review_required']==(row['risk_score']>=THRESHOLD) and row['decision']==('FLAG_FOR_REVIEW' if case['expected_flag'] else 'NO_REVIEW_FLAG'))
    print(f'===== LIVE HTTP QA: {args.label.upper()} =====')
    check('Frozen local model and validation references',before['models/selected_pipeline.joblib']==MODEL_SHA256==ref['model_sha256'] and ref['threshold']==THRESHOLD and ref['source_partition']=='validation' and len(cases)==12 and {c['expected_flag'] for c in cases}=={0,1})
    try:
        with httpx.Client(base_url=args.url, timeout=30.0, trust_env=False) as client:
            h=client.get('/health')
            check('Live health and readiness',h.status_code==200 and h.json()=={'status':'healthy','model_loaded':True,'model_version':'1.0.0'})
            r=client.get('/')
            check('Live root endpoint',r.status_code==200 and r.json()['model_version']=='1.0.0')
            r=client.get('/model-info')
            check('Live model identity and frozen threshold',r.status_code==200 and r.json()['model_sha256']==MODEL_SHA256 and r.json()['threshold']==THRESHOLD and r.json()['encoded_feature_count']==46)
            r=client.get('/openapi.json')
            check('Live OpenAPI contract',r.status_code==200 and set(r.json()['paths'])=={'/','/health','/model-info','/predict','/predict-batch'})
            r=client.get('/docs')
            check('Live Swagger HTML',r.status_code==200 and 'swagger' in r.text.lower())
            single=[]; timings=[]
            for case in cases:
                start=time.perf_counter(); r=client.post('/predict',json=case['input']); timings.append((time.perf_counter()-start)*1000)
                r.raise_for_status(); single.append(r.json())
            check('All 12 live single scores and decisions match',len(single)==12 and all(matches(a,b) for a,b in zip(single,cases)))
            start=time.perf_counter(); r=client.post('/predict-batch',json={'transactions':[c['input'] for c in cases]}); batch_ms=(time.perf_counter()-start)*1000
            r.raise_for_status(); body=r.json(); batch=body['predictions']
            check('Live batch count and order',body['count']==len(batch)==12 and all(matches(a,b) for a,b in zip(batch,cases)))
            check('Live single and batch numerical parity',all(math.isclose(a['risk_score'],b['risk_score'],rel_tol=1e-6,abs_tol=1e-7) and a['review_required']==b['review_required'] for a,b in zip(single,batch)))
            check('Both review decisions observed',{a['review_required'] for a in single}=={True,False})
            for field,value in [('transaction_amount',-1),('is_fraud',1),('payment_channel','unsupported'),('new_device_flag',7)]:
                r=client.post('/predict',json={**raw,field:value})
                check('Invalid '+field+' rejected with 422',r.status_code==422 and all('input' not in e for e in r.json()['detail']))
            r=client.post('/predict-batch',json={'transactions':[raw]*100})
            check('Live 100-record batch accepted',r.status_code==200 and r.json()['count']==len(r.json()['predictions'])==100 and all(matches(a,cases[0]) for a in r.json()['predictions']))
            check('Live empty and oversized batches rejected',all(client.post('/predict-batch',json={'transactions':items}).status_code==422 for items in ([],[raw]*101)))
            check('Live HTTP routing errors correct',client.get('/predict').status_code==405 and client.get('/not-a-route').status_code==404)
    except httpx.RequestError as exc:
        raise SystemExit(f'Live server unreachable or timed out at {args.url}: {exc}. Confirm Uvicorn is running in a separate terminal.') from exc
    check('Frozen artifacts and held-out evidence unchanged',hashes()==before)
    single_diff=max(abs(a['risk_score']-b['expected_score']) for a,b in zip(single,cases))
    batch_diff=max(abs(a['risk_score']-b['expected_score']) for a,b in zip(batch,cases))
    report={'overall_status':'PASS','qa_passed':len(checks),'qa_total':len(checks),'checks':checks,'target':args.label,'url':args.url,'model_sha256':MODEL_SHA256,'threshold':THRESHOLD,'reference_cases':12,'single_max_abs_difference':single_diff,'batch_max_abs_difference':batch_diff,'single_latency_ms':timings,'median_single_latency_ms':statistics.median(timings),'max_single_latency_ms':max(timings),'batch_12_latency_ms':batch_ms,'latency_scope':'12 sequential warmed local HTTP calls; not a load test or SLA','retraining_performed':False,'new_test_predictions':0,'reference_predictions':single,'batch_predictions':batch}
    assert len(checks)==18
    out=ROOT/'output'/f'{args.label}_live_api_qa.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\nSingle max absolute difference:',single_diff)
    print('Batch max absolute difference:',batch_diff)
    print(f'Median single HTTP latency: {statistics.median(timings):.2f} ms')
    print(f'Max single HTTP latency: {max(timings):.2f} ms')
    print(f'12-record batch HTTP latency: {batch_ms:.2f} ms')
    print(f'LIVE HTTP QA: {len(checks)}/{len(checks)} PASS')
    print('Retraining performed: NO | New held-out predictions: 0')
    print('Report:',out)


if __name__=='__main__':
    main()
