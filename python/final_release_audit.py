"""Project 13 offline release reconciliation. No fitting, scoring, servers or installs."""
import hashlib
import json
import math
import re
import sys
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from importlib import metadata

import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from python.train_models import evaluate_scores
from python.finalize_phase4 import read_frozen_validation_scores

OUT = ROOT / 'output'
DEST = OUT / 'final_release_audit.json'
MODEL = '956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30'
DATA = 'bcf416b83741e958c7cadfb0459621e5b2d30f52183fc6d8f09c124c4ff458a8'
TH = 0.6168869137763977

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name): return json.loads((ROOT/name).read_bytes())
def csv(name, **kw): return pd.read_csv(OUT/'reports'/name, **kw)
def passed(r,n): return r['overall_status']=='PASS' and r['qa_passed']==r['qa_total']==n
def close(a,b,atol=1e-8): return bool(np.allclose(a,b,rtol=1e-10,atol=atol))
def metrics_equal(a,b): return set(a)==set(b) and all(close(a[k],b[k]) for k in a)
def snapshot():
    paths = [p for folder in ('data','models','output','experiments','api','python','tests','docs','notebooks') for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc' and p!=DEST]
    paths += [ROOT/n for n in ('requirements.txt','requirements-lock.txt','requirements-api.txt','Dockerfile','.dockerignore')]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def main():
    checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        print(f'{name:<72} | {"PASS" if condition else "FAIL"}',flush=True)
        if not condition: raise AssertionError(name)
    print('===== FINAL OFFLINE RELEASE AUDIT =====',flush=True)
    before=snapshot()
    manifest=read('output/dataset_freeze_manifest.json'); policy=read('output/selection_freeze.json'); meta=read('models/model_metadata.json'); receipt=read('output/heldout_prediction_receipt.json'); release=read('output/deployment_artifact_qa.json'); dep=read('output/dependency_manifest.json')
    check('Frozen interpreter and dependency versions',sys.platform=='win32' and Path(sys.executable).resolve()==(ROOT/'.venv/Scripts/python.exe').resolve() and sys.version.split()[0]=='3.13.16' and all(metadata.version(k)==v for k,v in dep['development_environment']['packages'].items()))
    pip=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
    check('pip check and three frozen dependency files',pip.returncode==0 and all(before[k]==v for k,v in dep['dependency_file_hashes'].items()))
    check('Dataset, model, metadata and policy checksums',before['data/transactions.csv']==DATA==manifest['sha256']==meta['dataset_sha256']==policy['dataset_sha256'] and before['models/selected_pipeline.joblib']==MODEL==meta['model_sha256']==policy['model_sha256'] and before['models/model_metadata.json']==release['metadata_sha256'] and before['output/selection_freeze.json']==meta['policy_sha256']==receipt['policy_sha256'])
    check('Preprocessing and deployment sidecar checksums',before['python/preprocessing.py']==meta['preprocessing_sha256'] and before['output/dependency_manifest.json']==meta['dependency_manifest_sha256'] and all(before['models/'+k]==v for k,v in meta['deployment_file_sha256'].items()))
    df=pd.read_csv(ROOT/'data/transactions.csv',parse_dates=['transaction_timestamp']); tr,va,te=df.iloc[:10500],df.iloc[10500:12750],df.iloc[12750:]
    check('Dataset rows, unique IDs, labels and quality',df.shape==(15000,16) and df.transaction_id.is_unique and not df.isna().any().any() and df.customer_id.nunique()==2198 and df.is_fraud.sum()==710 and set(df.is_fraud)=={0,1} and manifest['overall_status']=='PASS' and manifest['synthetic'] is True)
    check('Chronological partition counts, labels and non-overlap',[(len(x),int(x.is_fraud.sum())) for x in (tr,va,te)]==[(10500,506),(2250,99),(2250,105)] and df.transaction_timestamp.is_monotonic_increasing and tr.transaction_timestamp.max()<va.transaction_timestamp.min() and va.transaction_timestamp.max()<te.transaction_timestamp.min())
    fraud=df[df.is_fraud.eq(1)]; legit=df[df.is_fraud.eq(0)]
    totals=[len(df),len(legit),len(fraud),df.customer_id.nunique(),100*len(fraud)/len(df),df.transaction_amount.sum(),legit.transaction_amount.sum(),fraud.transaction_amount.sum(),100*fraud.transaction_amount.sum()/df.transaction_amount.sum(),df.transaction_amount.mean(),fraud.transaction_amount.mean(),legit.transaction_amount.mean(),fraud.transaction_amount.mean()/legit.transaction_amount.mean()]
    check('Portfolio financial totals and 13 canonical KPIs',close(totals,csv('financial_risk_kpis.csv')['value'],1e-6) and close(totals[5:8],[58015805.54,54055682.43,3960123.11],.005))
    masks=[tr.location_mismatch_flag.eq(1),tr.transaction_amount.div(tr.avg_transaction_amount_30d).ge(4),tr.failed_attempts_last_24h.ge(2),tr.new_device_flag.eq(1),tr.transactions_last_24h.ge(8),tr.transaction_amount.ge(10000),tr.international_transaction_flag.eq(1)]
    segments=[(int(m.sum()),int(tr.loc[m,'is_fraud'].sum()),float(tr.loc[m&tr.is_fraud.eq(1),'transaction_amount'].sum())) for m in masks]
    check('Seven executive-report training segments independently reproduced',close(segments,[(574,64,340524.22),(610,62,914349.54),(363,36,187163.47),(1245,111,568956.39),(775,66,344334.04),(914,73,1527505.52),(942,65,235342.36)],.005))
    check('Frozen candidate and threshold precede held-out evaluation',policy['candidate']=='xgb_weighted' and meta['model_version']=='1.0.0' and policy['threshold']==meta['threshold']==receipt['threshold']==TH and policy['threshold_comparator']=='>=' and policy['held_out_test_used_for_selection'] is False and policy['review_rate_limit']==.08)
    vc,vs,decoding=read_frozen_validation_scores(OUT/'reports/xgb_weighted_validation_scores.csv',policy['validation_score_sha256'])
    check('Validation fingerprint and reference alignment',hashlib.sha256(np.asarray(vs,dtype='<f8').tobytes()).hexdigest()==policy['validation_score_sha256'] and np.array_equal(vc.transaction_id,va.transaction_id) and np.array_equal(vc.is_fraud,va.is_fraud) and close(vc.transaction_amount,va.transaction_amount))
    vm,vf=evaluate_scores(va.is_fraud,vs,va.transaction_amount,TH)
    check('All frozen validation metrics and operating counts',metrics_equal(vm,policy['validation_metrics']) and (vm['tp'],vm['fp'],vm['fn'],vm['tn'])==(29,149,70,2002) and vm['review_transactions']*50+vm['fn']*1000==78900)
    tc=csv('heldout_test_scores.csv',dtype={'risk_score':str},keep_default_na=False); ts=np.array([float(v) for v in tc.risk_score])
    check('Held-out cache receipt and row alignment',before['output/reports/heldout_test_scores.csv']==receipt['score_file_sha256'] and receipt['model_sha256']==MODEL and receipt['dataset_sha256']==DATA and receipt['rows']==2250 and np.array_equal(tc.transaction_id,te.transaction_id) and np.array_equal(tc.is_fraud,te.is_fraud) and close(tc.transaction_amount,te.transaction_amount))
    hm,tf=evaluate_scores(te.is_fraud,ts,te.transaction_amount,TH); hm['test_prevalence']=hm.pop('validation_prevalence'); hm['review_capacity']=180; hm['capacity_excess']=max(0,hm['review_transactions']-180); hm['review_cost_inr']=50*hm['review_transactions']; hm['missed_case_scenario_cost_inr']=1000*hm['fn']; hm['scenario_cost_inr']=hm['review_cost_inr']+hm['missed_case_scenario_cost_inr']; hm['no_review_scenario_cost_inr']=1000*hm['actual_fraud_cases']; hm['scenario_cost_reduction_inr']=hm['no_review_scenario_cost_inr']-hm['scenario_cost_inr']; hm['scenario_cost_reduction_rate']=hm['scenario_cost_reduction_inr']/hm['no_review_scenario_cost_inr']; hm['ap_multiplier_vs_no_skill']=hm['average_precision']/hm['test_prevalence']
    check('All held-out metrics reconcile to metadata and canonical CSV',metrics_equal(hm,meta['heldout_metrics']) and metrics_equal(hm,dict(csv('heldout_test_metrics.csv').set_index('metric')['value'])))
    check('Held-out decisions, confusion matrix and review capacity',np.array_equal(tf,tc.flag_for_review) and (hm['tn'],hm['fp'],hm['fn'],hm['tp'])==(1996,149,78,27) and hm['review_transactions']==176 and hm['capacity_excess']==0)
    misses=te.loc[(te.is_fraud.to_numpy()==1)&(tf==0)]; high=misses[misses.transaction_amount.ge(10000)]
    check('Monetary exposure and high-value missed cases',close([hm['fraud_value_total'],hm['fraud_value_flagged'],hm['fraud_value_missed'],high.transaction_amount.sum()],[685615.78,230590.63,455025.15,291022],.005) and len(high)==12 and len(misses)==78)
    sc=csv('financial_scenarios.csv'); f=sc.transaction_volume/2250
    check('All four operating scenarios and cost arithmetic',sc.transaction_volume.tolist()==[2250,10000,50000,100000] and all(close(sc[k],v*f) for k,v in {'expected_fraud_cases':105,'expected_reviews':176,'expected_tp':27,'expected_fp':149,'expected_fn':78,'review_capacity':180,'capacity_headroom':4,'staff_hours_at_5_min':176*5/60,'review_cost_inr':8800,'missed_case_cost_inr':78000,'scenario_cost_inr':86800,'no_review_cost_inr':105000,'scenario_cost_reduction_inr':18200}.items()))
    check('Model release and fresh-process evidence',passed(release,20) and release['model_sha256']==MODEL and release['threshold']==TH and not release['retraining_performed'] and release['new_test_predictions']==0)
    s=read('output/api_schema_qa.json'); a=read('output/api_service_qa.json'); w=read('output/windows_live_api_qa.json'); d=read('output/docker_live_api_qa.json'); p4=read('output/phase4_final_qa.json')
    xml=ET.parse(OUT/'pytest_report.xml').getroot(); suites=[xml] if xml.tag=='testsuite' else xml.findall('testsuite'); counts={k:sum(int(x.get(k,'0')) for x in suites) for k in ('tests','failures','errors','skipped')}
    check('Schema, service and pytest evidence',passed(s,24) and passed(a,24) and counts=={'tests':27,'failures':0,'errors':0,'skipped':0})
    check('Windows and Docker saved HTTP parity',all(passed(r,18) and r['model_sha256']==MODEL and r['threshold']==TH and r['single_max_abs_difference']==r['batch_max_abs_difference']==0 and not r['retraining_performed'] and r['new_test_predictions']==0 for r in (w,d)) and all(len(w[k])==len(d[k])==12 and all(x['risk_score']==y['risk_score'] and x['review_required']==y['review_required'] for x,y in zip(w[k],d[k])) for k in ('reference_predictions','batch_predictions')))
    im=read('output/docker_image_inspect.json')[0]; co=read('output/docker_container_inspect.json')[0]; host=co['HostConfig']
    check('Historical Docker image, security, limits and health',im['Id']==co['Image']==p4['image_id'] and im['Size']==p4['image_size_bytes']==699375751 and im['Os']=='linux' and im['Architecture']=='amd64' and im['Config']['User']=='10001:10001' and host['Memory']==1073741824 and host['NanoCpus']==2000000000 and 'ALL' in host['CapDrop'] and any(x.startswith('no-new-privileges') for x in host['SecurityOpt']) and host['PortBindings']['8000/tcp']==[{'HostIp':'127.0.0.1','HostPort':'8001'}] and co['State']['Health']['Status']=='healthy')
    check('Phase 4 monitoring and no-cloud scope',passed(p4,23) and p4['phase4_total_checks']==134 and p4['monitoring_requests']==3 and p4['monitoring_batch_records']==100 and p4['monitoring_request_errors']==0 and p4['monitoring_max_abs_score_difference']==0 and p4['cloud_deployment']=='NOT_ATTEMPTED_ZERO_COST_NOT_VERIFIED' and p4['new_test_predictions']==0)
    nr=read('output/notebook_qa_report.json'); nbp=ROOT/'notebooks/financial_risk_detection.ipynb'; nb=nbformat.read(nbp,as_version=4); nbformat.validate(nb); cells=[c for c in nb.cells if c.cell_type=='code']
    # The notebook runner counts files at execution time. Later QA scripts can
    # increase that inventory; a freshly generated report must reconcile to it.
    # A previously generated audit report may have been added after the runner.
    from python.verify_clean_notebook import snapshot as notebook_snapshot
    inventory = notebook_snapshot()
    allowed_counts = {len(inventory)}
    if DEST.relative_to(ROOT).as_posix() in inventory:
        allowed_counts.add(len(inventory)-1)
    current_hash = digest(nbp)
    notebook_checks = {
        '41/41 report status': passed(nr,41),
        'Fresh kernel': nr['fresh_kernel'] is True,
        'Protected files unchanged': nr['protected_files_unchanged'] is True,
        'Protected inventory count': type(nr['protected_files']) is int and nr['protected_files'] in allowed_counts,
        'Exact notebook SHA-256': nr['notebook_sha256']==current_hash,
        '30 cells / 14 code cells': len(nb.cells)==30 and len(cells)==14 and nr['notebook_cells']==30 and nr['executed_code_cells']==14,
        'Sequential execution counts': [c.execution_count for c in cells]==nr['execution_counts']==list(range(1,15)),
        'No error outputs': nr['error_outputs']==0 and not any(o.output_type=='error' for c in cells for o in c.outputs),
        'No training, test scoring or new MLflow runs': nr['new_test_predictions']==nr['new_mlflow_runs']==0 and nr['retraining_performed'] is False,
    }
    print('Notebook protected files reported:', nr['protected_files'], '| Current permitted counts:', sorted(allowed_counts), flush=True)
    print('Notebook expected SHA-256:', nr['notebook_sha256'], flush=True)
    print('Notebook actual SHA-256:  ', current_hash, flush=True)
    for label, ok in notebook_checks.items():
        print(f'  Notebook: {label:<46} | {"PASS" if ok else "FAIL"}', flush=True)
    check('Verified notebook hash, fresh-kernel report and outputs', all(notebook_checks.values()))
    ep=OUT/'reports/executive_decision_report.md'; text=ep.read_text(encoding='utf-8'); links=re.findall(r'\]\(([^)]+)\)',text); missing=[x for x in links if not (ep.parent/x).is_file()]; print('Executive relative links:',len(links),'| Missing:',missing)
    check('Executive report relative evidence links resolve',len(links)>0 and not missing)
    check('Executive report key numerical and scope statements',all(x in text for x in ['15,000','58,015,805.54','3,960,123.11','0.6168869137763977','455,025.15','86,800','18,200','699,375,751','63.55','266.42','66.89','synthetic','not measured losses']))
    screenshots=sorted((OUT/'screenshots').glob('*.png')); prefixes={p.name[:2] for p in screenshots if p.stat().st_size>0 and p.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'}
    check('All twelve screenshot slots contain nonempty PNG files',all(f'{i:02d}' in prefixes for i in range(1,13)))
    check('All protected release files unchanged',before==snapshot())
    result={'overall_status':'PASS','qa_passed':sum(checks.values()),'qa_total':len(checks),'checks':checks,'model_sha256':MODEL,'dataset_sha256':DATA,'threshold':TH,'notebook_sha256':nr['notebook_sha256'],'protected_files':len(before),'protected_files_unchanged':True,'validation_score_decoding':decoding,'executive_links':len(links),'screenshot_slots':12,'prior_phase2_5_checks':539,'cumulative_checks':539+len(checks),'retraining_performed':False,'new_test_predictions':0,'new_mlflow_runs':0,'scope':'Offline reconciliation of selected report claims and historical deployment evidence; no server contacted or model scored.'}
    DEST.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(f'FINAL RELEASE AUDIT: {len(checks)}/{len(checks)} PASS')
    print(f'CUMULATIVE PHASE 2-5 QA: {539+len(checks)}/{539+len(checks)} PASS')
    print('Retraining performed: NO | New held-out predictions: 0 | MLflow runs created: 0')
    print('Report:',DEST)
if __name__=='__main__': main()
