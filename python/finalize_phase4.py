"""Phase 4 closure: read-only release audit, local monitoring and planning scenarios."""
import hashlib
import json
import math
import statistics
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
REPORTS = OUT / 'reports'
FIGURES = OUT / 'figures'
MODEL_HASH = '956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30'
DATA_HASH = 'bcf416b83741e958c7cadfb0459621e5b2d30f52183fc6d8f09c124c4ff458a8'
THRESHOLD = 0.6168869137763977
URL = 'http://127.0.0.1:8001'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def passed(report, count):
    return report['overall_status'] == 'PASS' and report['qa_passed'] == report['qa_total'] == count


def score_digest(values):
    """The exact little-endian float64 representation used at selection."""
    return hashlib.sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def read_score_csv(path):
    # Retain original decimal score text; other columns use normal inference.
    return pd.read_csv(path, dtype={'risk_score': str}, keep_default_na=False)


def read_frozen_validation_scores(path, expected_hash):
    table = read_score_csv(path)
    text_scores = table['risk_score'].tolist()
    # First support an already-full-precision export; otherwise restore the
    # original XGBoost float32 scores. Neither route relaxes the frozen hash.
    direct = np.asarray([float(x) for x in text_scores], dtype='<f8')
    restored = np.asarray(text_scores, dtype='<f4').astype('<f8')
    for name, candidate in [('float64 decimal round trip', direct),
                            ('float32 round trip -> float64', restored)]:
        if (len(candidate) == 2250 and np.isfinite(candidate).all()
                and ((candidate >= 0) & (candidate <= 1)).all()
                and score_digest(candidate) == expected_hash):
            table['risk_score'] = candidate
            return table, candidate, name
    print('Expected validation score SHA-256:', expected_hash, flush=True)
    print('Direct float64 SHA-256:', score_digest(direct), flush=True)
    print('Restored float32 SHA-256:', score_digest(restored), flush=True)
    # Return original decoded data so the existing named QA check fails.
    table['risk_score'] = direct
    return table, direct, 'NO EXACT MATCH - integrity check must fail'


def workload_scenarios(metrics):
    """Expected counts (not integer forecasts) under unchanged held-out rates."""
    n = metrics['evaluated_transactions']
    rows = []
    for volume in (2250, 10000, 50000, 100000):
        factor = volume / n
        reviews = metrics['review_transactions'] * factor
        fn = metrics['fn'] * factor
        cost = reviews * 50 + fn * 1000
        baseline = metrics['actual_fraud_cases'] * factor * 1000
        rows.append({'transaction_volume': volume, 'expected_fraud_cases': metrics['actual_fraud_cases']*factor,
                     'expected_reviews': reviews, 'expected_tp': metrics['tp']*factor,
                     'expected_fp': metrics['fp']*factor, 'expected_fn': fn,
                     'review_capacity': volume*.08, 'capacity_headroom': volume*.08-reviews,
                     'staff_hours_at_5_min': reviews*5/60, 'review_cost_inr': reviews*50,
                     'missed_case_cost_inr': fn*1000, 'scenario_cost_inr': cost,
                     'no_review_cost_inr': baseline, 'scenario_cost_reduction_inr': baseline-cost,
                     'assumption': 'Constant held-out rates, 5 min/review, INR 50/review, INR 1000/missed case; not a forecast'})
    return pd.DataFrame(rows)


def main():
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
        print(f'{name:<66} | {"PASS" if condition else "FAIL"}', flush=True)
        if not condition:
            raise AssertionError(name)

    print('===== PHASE 4 FINAL DEPLOYMENT QA =====')
    watch = ['models/selected_pipeline.joblib','models/model_metadata.json','models/feature_schema.json',
             'models/threshold_config.json','models/inference_reference.json','python/preprocessing.py',
             'requirements.txt','requirements-lock.txt','requirements-api.txt','data/transactions.csv',
             'output/selection_freeze.json','output/heldout_prediction_receipt.json',
             'output/reports/heldout_test_scores.csv','output/reports/xgb_weighted_validation_scores.csv']
    before = {name:digest(ROOT/name) for name in watch}
    meta = read('models/model_metadata.json')
    policy = read('output/selection_freeze.json')
    receipt = read('output/heldout_prediction_receipt.json')
    dep = read('output/dependency_manifest.json')
    release = read('output/deployment_artifact_qa.json')
    check('Frozen release and policy integrity', passed(release,20) and before[watch[0]]==MODEL_HASH==meta['model_sha256']==policy['model_sha256'] and before[watch[1]]==release['metadata_sha256'] and meta['threshold']==policy['threshold']==THRESHOLD)
    check('Frozen dataset, dependency locks and held-out receipt', before['data/transactions.csv']==DATA_HASH==meta['dataset_sha256'] and before['output/reports/heldout_test_scores.csv']==receipt['score_file_sha256'] and before['output/selection_freeze.json']==receipt['policy_sha256'] and all(digest(ROOT/k)==v for k,v in dep['dependency_file_hashes'].items()))
    schema = read('output/api_schema_qa.json'); service = read('output/api_service_qa.json')
    check('API schema and in-process service reports', passed(schema,24) and passed(service,24))
    xml=ET.parse(OUT/'pytest_report.xml').getroot()
    suites=[xml] if xml.tag=='testsuite' else list(xml.findall('testsuite'))
    counts={k:sum(int(s.get(k,'0')) for s in suites) for k in ('tests','failures','errors','skipped')}
    check('JUnit report: 27 passed, none failed or skipped', counts=={'tests':27,'failures':0,'errors':0,'skipped':0})
    windows=read('output/windows_live_api_qa.json'); docker=read('output/docker_live_api_qa.json')
    check('Both saved live HTTP reports: 18/18', all(passed(r,18) and r['model_sha256']==MODEL_HASH and r['threshold']==THRESHOLD and r['new_test_predictions']==0 and not r['retraining_performed'] for r in (windows,docker)) and windows['target']=='windows' and docker['target']=='docker')
    check('Windows/Linux saved predictions and decisions match', all(len(r[k])==12 for r in (windows,docker) for k in ('reference_predictions','batch_predictions')) and all(math.isclose(a['risk_score'],b['risk_score'],rel_tol=1e-6,abs_tol=1e-7) and a['review_required']==b['review_required'] for k in ('reference_predictions','batch_predictions') for a,b in zip(windows[k],docker[k])))
    image=read('output/docker_image_inspect.json')[0]; container=read('output/docker_container_inspect.json')[0]
    check('Saved Docker image is Linux AMD64 and matches container', image['Os']=='linux' and image['Architecture']=='amd64' and image['Id']==container['Image'] and image['Config']['User']=='10001:10001')
    host=container['HostConfig']; bindings=host['PortBindings']['8000/tcp']
    check('Saved container security and resource limits', host['Memory']==1073741824 and host['NanoCpus']==2000000000 and 'ALL' in host['CapDrop'] and any(x.startswith('no-new-privileges') for x in host['SecurityOpt']) and bindings==[{'HostIp':'127.0.0.1','HostPort':'8001'}])
    check('Saved container running and healthy', container['State']['Running'] and container['State']['Health']['Status']=='healthy' and not container['State']['OOMKilled'])
    log=(OUT/'docker_build.log').read_text(encoding='utf-8',errors='replace')
    check('Build log contains locked dependency and model verification', 'Linux runtime pin verification: 25/25 PASS' in log and 'Frozen model checksum: PASS' in log)
    check('Container resource and startup evidence exists', all((OUT/p).stat().st_size>0 for p in ('docker_runtime_stats.txt','docker_startup.log')))

    # Read cached scores only; never fit a model or score a held-out record.
    # XGBoost predict_proba yields float32 scores. The candidate CSV was
    # exported from that dtype, using shortest round-trip decimal strings.
    # Selection hashed the original scores AFTER promotion to float64.
    # Reconstruct that representation before verifying the exact hash.
    val, val_scores, score_precision = read_frozen_validation_scores(
        REPORTS/'xgb_weighted_validation_scores.csv',
        policy['validation_score_sha256'])
    print('Validation score decoding:', score_precision, flush=True)
    check('Validation score fingerprint matches selection freeze', len(val)==2250 and np.isfinite(val_scores).all() and ((val_scores>=0)&(val_scores<=1)).all() and score_digest(val_scores)==policy['validation_score_sha256'])
    # Held-out scores were explicitly exported as float64 with 17 significant
    # digits. Parse their decimal text directly, without pandas float rounding.
    test = read_score_csv(REPORTS/'heldout_test_scores.csv')
    test['risk_score'] = np.asarray([float(x) for x in test['risk_score']], dtype='<f8')
    if not np.array_equal(test['risk_score'].to_numpy() >= THRESHOLD,
                          test['flag_for_review'].to_numpy() == 1):
        raise AssertionError('Cached held-out flags disagree with exact scores')
    check('Historical score populations valid and disjoint', len(test)==2250 and val['transaction_id'].is_unique and test['transaction_id'].is_unique and set(val['transaction_id']).isdisjoint(test['transaction_id']) and all(np.isfinite(d['risk_score']).all() and d['risk_score'].between(0,1).all() for d in (val,test)))
    src=pd.read_csv(ROOT/'data/transactions.csv',skiprows=range(1,10501),nrows=2250)
    raw_cols=meta['raw_input_columns']
    check('Validation records and scores aligned', src['transaction_id'].equals(val['transaction_id']) and len(raw_cols)==12 and set(raw_cols).issubset(src.columns) and src['is_fraud'].equals(val['is_fraud']))
    chosen=np.random.default_rng(42).choice(len(val),size=100,replace=False)
    sample=src.iloc[chosen][raw_cols]
    # to_json uses bounded decimal precision; monetary inputs have two decimals.
    payload=json.loads(sample.to_json(orient='records',double_precision=15))
    expected=val_scores[chosen]; timings=[]; responses=[]; errors=0
    with httpx.Client(base_url=URL,timeout=30,trust_env=False) as client:
        h=client.get('/health')
        check('Current Docker health endpoint', h.status_code==200 and h.json()=={'status':'healthy','model_loaded':True,'model_version':'1.0.0'})
        info=client.get('/model-info'); info.raise_for_status()
        check('Current live model identity and threshold', info.json()['model_sha256']==MODEL_HASH and info.json()['threshold']==THRESHOLD)
        for _ in range(3):
            start=time.perf_counter(); response=client.post('/predict-batch',json={'transactions':payload}); timings.append((time.perf_counter()-start)*1000)
            errors+=int(response.status_code!=200)
            response.raise_for_status(); body=response.json()
            if body['count']!=100 or len(body['predictions'])!=100:
                raise AssertionError('Unexpected batch response count')
            responses.append(body['predictions'])
    live=np.array([r['risk_score'] for r in responses[0]],dtype=float)
    maxdiff=max(float(np.max(np.abs(np.array([r['risk_score'] for r in batch])-expected))) for batch in responses)
    check('All 300 validation scores match saved reference scores', all(np.allclose([r['risk_score'] for r in b],expected,rtol=1e-6,atol=1e-7) for b in responses))
    check('All 300 review decisions and policy match', all(all(r['review_required']==bool(s>=THRESHOLD) and r['threshold']==THRESHOLD and r['model_version']=='1.0.0' and r['decision']==('FLAG_FOR_REVIEW' if s>=THRESHOLD else 'NO_REVIEW_FLAG') for r,s in zip(b,expected)) for b in responses))
    check('Three monitoring requests succeed with finite timing', errors==0 and len(timings)==3 and all(math.isfinite(x) and x>0 for x in timings))
    m=meta['heldout_metrics']; flags=test['risk_score'].ge(THRESHOLD); fraud=test['is_fraud'].eq(1)
    check('Held-out cached counts and costs reconcile', int(flags.sum())==m['review_transactions']==176 and int((flags&fraud).sum())==27 and int((~flags&fraud).sum())==78 and m['scenario_cost_inr']==176*50+78*1000)
    summary=[]
    for label,scores in [('validation_full_cached',val_scores),('heldout_full_cached',test['risk_score'].to_numpy()),('validation_sample_cached',expected),('docker_validation_sample',live)]:
        summary.append({'population':label,'rows':len(scores),'mean_score':float(np.mean(scores)), 'median_score':float(np.median(scores)), 'p90_score':float(np.quantile(scores,.9)), 'review_count':int((scores>=THRESHOLD).sum()), 'review_rate':float(np.mean(scores>=THRESHOLD)), 'reference_capacity_rate':.08,'above_capacity_reference':bool(np.mean(scores>=THRESHOLD)>.08)})
    summary=pd.DataFrame(summary)
    scenarios=workload_scenarios(m)
    check('Monitoring and planning arithmetic reconciled', summary.iloc[0]['review_count']==178 and summary.iloc[1]['review_count']==176 and summary.iloc[2]['review_count']==summary.iloc[3]['review_count'] and scenarios.iloc[0]['scenario_cost_inr']==86800 and np.allclose(scenarios.expected_reviews,scenarios.expected_tp+scenarios.expected_fp))
    latency=pd.DataFrame([{'environment':r['target'],'median_single_ms':r['median_single_latency_ms'],'max_single_ms':r['max_single_latency_ms'],'batch_12_ms':r['batch_12_latency_ms'],'effective_batch_records_per_sec':12000/r['batch_12_latency_ms'],'single_max_abs_difference':r['single_max_abs_difference'],'batch_max_abs_difference':r['batch_max_abs_difference']} for r in (windows,docker)])
    for name,table in [('monitoring_score_summary.csv',summary),('financial_scenarios.csv',scenarios),('deployment_latency_comparison.csv',latency)]:
        table.to_csv(REPORTS/name,index=False)
    fig,ax=plt.subplots(figsize=(9,5)); bins=np.linspace(0,1,21)
    ax.hist(val_scores,bins=bins,weights=np.ones(len(val))/len(val),histtype='step',linewidth=2,color='#245C46',label='Validation (cached)')
    ax.hist(test['risk_score'],bins=bins,weights=np.ones(len(test))/len(test),histtype='step',linewidth=2,color='#8064A2',label='Held-out (cached)')
    ax.axvline(THRESHOLD,color='#B45353',linestyle='--',label='Frozen threshold'); ax.set(xlabel='Uncalibrated risk score',ylabel='Fraction of transactions per bin',title='Historical score distribution — retrospective monitoring baseline'); ax.legend(); fig.tight_layout()
    figure=FIGURES/'15_monitoring_score_distribution.png'; fig.savefig(figure,dpi=150); plt.close(fig)
    plan=ROOT/'docs/monitoring_plan.md'
    plan.write_text('''# Monitoring plan — local prototype\n\nThis is a one-time monitoring demonstration, not continuous production monitoring.\n\n| Signal | Proposed cadence | Proposed response |\n|---|---|---|\n| Health and model identity | Startup and periodic | Investigate unavailable or mismatched release; stop serving if invalid |\n| Latency and HTTP errors | Daily aggregate | Investigate persistent increases; set SLA only after load testing |\n| Score and feature distributions | Weekly | Compare representative current data to reference distributions; investigate drift |\n| Review workload | Daily | Investigate sustained rates above 8%; do not silently change threshold |\n| Labelled fraud recall, AP and precision | When reliable labels mature | Evaluate with delayed outcomes, compare with historical performance |\n| Monetary exposure and missed high-value fraud | When labels mature | Prioritize amount-sensitive analysis in a new development cycle |\n| Training-serving skew | Each release | Replay frozen reference cases and check feature/score parity |\n\nData drift means a change in input distributions; prediction drift means a change in score distributions; concept drift means a change in the relationship between inputs and outcomes. Distribution change alone does not prove concept drift. The current demonstration uses a random validation sample for API replay and cached historical validation/test scores for retrospective comparison, not real incoming production traffic. The three successful batch requests are not a load test or estimate of real production error rate. A fixed threshold does not guarantee an 8% live review rate. Real fraud outcomes may be delayed and incomplete; review decisions are not fraud labels. Monitoring is proposed, not scheduled.\n\nOperational projections assume unchanged held-out rates, 5 minutes/review, INR 50/review, INR 1,000/missed case and no equivalent residual cost for correctly flagged fraud. They are illustrative, not actual savings or forecasts. No cloud deployment was attempted; zero-cost eligibility was not established.\n\nKnown maintenance items: Starlette TestClient HTTPX deprecation and pandas dayofweek deprecation; preserve frozen versions and code until a separately verified upgrade.\n''',encoding='utf-8')
    check('Monitoring reports, figure and plan created', all(p.stat().st_size>0 for p in [figure,plan,*[REPORTS/n for n in ('monitoring_score_summary.csv','financial_scenarios.csv','deployment_latency_comparison.csv')]]))
    check('Frozen artifacts and historical scores remain unchanged', before=={name:digest(ROOT/name) for name in watch})
    report={'overall_status':'PASS','qa_passed':sum(checks.values()),'qa_total':len(checks),'checks':checks,'model_sha256':MODEL_HASH,'threshold':THRESHOLD,'image_id':image['Id'],'image_size_bytes':image['Size'],'container_id':container['Id'],'validation_score_decoding':score_precision,'monitoring_batch_records':100,'monitoring_requests':3,'monitoring_request_errors':errors,'monitoring_batch_latency_ms':timings,'monitoring_median_batch_latency_ms':statistics.median(timings),'monitoring_max_abs_score_difference':maxdiff,'sample_review_rate':float(np.mean(live>=THRESHOLD)),'phase4_prior_checks':111,'phase4_total_checks':111+len(checks),'retraining_performed':False,'new_test_predictions':0,'cloud_deployment':'NOT_ATTEMPTED_ZERO_COST_NOT_VERIFIED','scope':'One-time local monitoring demonstration; no production monitoring or load-test claims'}
    (OUT/'phase4_final_qa.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\n===== MONITORING SCORE SUMMARY ====='); print(summary.to_string(index=False))
    print('\n===== OPERATIONAL SCENARIOS ====='); print(scenarios.drop(columns='assumption').round(2).to_string(index=False))
    print('\n===== FINAL DEPLOYMENT SUMMARY ====='); print('Image ID:', image['Id']); print('Image size bytes:',image['Size']); print('Monitoring batch latency ms:',[round(x,2) for x in timings]); print('Maximum score difference:',maxdiff); print('Monitoring batch request errors:',errors,'/ 3')
    print(f'PHASE 4 FINAL QA: {sum(checks.values())}/{len(checks)} PASS'); print(f'PHASE 4 CONSOLIDATED QA: {111+len(checks)}/{111+len(checks)} PASS'); print('Retraining performed: NO | New held-out predictions: 0')

if __name__=='__main__':
    main()
