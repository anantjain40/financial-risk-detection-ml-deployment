"""Project 13 step 3.10: finalize the existing frozen model, without fitting.
Save in python/finalize_deployment.py; run from the project root.
The --verify-only child process needs only the deployment artifacts and code.
"""
import hashlib
import json
import math
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from python.preprocessing import RAW_COLUMNS, MODEL_FEATURES, build_features

MODELS = ROOT / 'models'
OUTPUT = ROOT / 'output'
REPORTS = OUTPUT / 'reports'
RTOL, ATOL = 1e-6, 1e-7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def preserve_json(path, obj):
    """Deterministic metadata; never silently overwrite a differing release."""
    if path.exists():
        if load_json(path) != obj:
            raise RuntimeError(f'Existing release file differs: {path}. Inspect before changing.')
    else:
        with path.open('x', encoding='utf-8') as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write('\n')


def scores(model, frame):
    assert np.array_equal(model.classes_, [0, 1]), 'Unexpected class order'
    result = np.asarray(model.predict_proba(frame)[:, 1], dtype=float)
    assert result.shape == (len(frame),)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    return result


def score_digest(values):
    return hashlib.sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def verify_only():
    """Fresh-process inference: no notebook, training CSV, or MLflow needed."""
    meta = load_json(MODELS / 'model_metadata.json')
    schema = load_json(MODELS / 'feature_schema.json')
    config = load_json(MODELS / 'threshold_config.json')
    fixture = load_json(MODELS / 'inference_reference.json')
    model_file = ROOT / meta['model_path']
    assert digest(model_file) == meta['model_sha256'] == fixture['model_sha256']
    assert digest(ROOT / 'python' / 'preprocessing.py') == meta['preprocessing_sha256']
    for name, value in meta['deployment_file_sha256'].items():
        assert digest(MODELS / name) == value, name
    assert platform.python_version() == meta['python_version']
    expected_deps = meta['runtime_dependencies']['windows' if sys.platform == 'win32' else 'linux']
    for name, version in expected_deps.items():
        assert metadata.version(name) == version, name
    assert schema['raw_input_columns'] == RAW_COLUMNS
    assert config['comparator'] == '>=' and config['threshold'] == meta['threshold'] == fixture['threshold']
    model = joblib.load(model_file)  # locally created, integrity-checked artifact only
    assert list(model.named_steps) == ['features', 'encode', 'model']
    assert model.named_steps['features'].func is build_features
    assert list(model.named_steps['encode'].feature_names_in_) == MODEL_FEATURES
    assert len(model.named_steps['encode'].get_feature_names_out()) == 46
    assert meta['encoded_feature_names'] == list(model.named_steps['encode'].get_feature_names_out())
    frame = pd.DataFrame([row['input'] for row in fixture['cases']], columns=RAW_COLUMNS)
    expected = np.array([row['expected_score'] for row in fixture['cases']], dtype=float)
    flags = np.array([row['expected_flag'] for row in fixture['cases']], dtype=int)
    threshold = config['threshold']
    batch = scores(model, frame)
    single = np.array([scores(model, frame.iloc[[i]])[0] for i in range(len(frame))])
    np.testing.assert_allclose(batch, expected, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(single, expected, rtol=RTOL, atol=ATOL)
    assert np.array_equal((batch >= threshold).astype(int), flags)
    assert np.array_equal((single >= threshold).astype(int), flags)
    print(json.dumps({'status': 'PASS', 'cases': len(frame),
                      'batch_max_abs_difference': float(np.max(np.abs(batch-expected))),
                      'single_max_abs_difference': float(np.max(np.abs(single-expected))),
                      'batch_flags_match': True, 'single_flags_match': True}))


def main():
    checks = {}

    def check(name, value):
        checks[name] = bool(value)
        print(f'{name:<58} | {"PASS" if value else "FAIL"}', flush=True)
        if not value:
            raise AssertionError(name)

    print('===== FROZEN RELEASE VERIFICATION =====')
    policy_path = OUTPUT / 'selection_freeze.json'
    policy = load_json(policy_path)
    policy_hash = digest(policy_path)
    selected = load_json(OUTPUT / 'selection_run_reference.json')
    test = load_json(OUTPUT / 'heldout_run_reference.json')
    receipt = load_json(OUTPUT / 'heldout_prediction_receipt.json')
    dataset = load_json(OUTPUT / 'dataset_freeze_manifest.json')
    deps = load_json(OUTPUT / 'dependency_manifest.json')
    feature_path = OUTPUT / 'feature_schema.json'
    schema = load_json(feature_path)
    model_file = ROOT / policy['model_path']
    threshold = float(policy['threshold'])
    check('Selection and held-out QA passed', selected['overall_status']=='PASS' and selected['qa_passed']==selected['qa_total']==29 and test['overall_status']=='PASS' and test['qa_passed']==test['qa_total']==33)
    check('Frozen candidate and exact policy', policy['candidate']=='xgb_weighted' and threshold==0.6168869137763977 and policy['threshold_comparator']=='>=' and policy['held_out_test_used_for_selection'] is False and test['held_out_test_used_for_selection'] is False)
    check('Original frozen model checksum', model_file.is_file() and digest(model_file)==policy['model_sha256']==test['model_sha256']==receipt['model_sha256'])
    check('Policy and test receipt linked', policy_hash==test['policy_sha256']==receipt['policy_sha256'] and threshold==test['threshold']==receipt['threshold'] and receipt['rows']==2250)
    check('Source dataset unchanged', digest(ROOT/'data'/'transactions.csv')==dataset['sha256']==policy['dataset_sha256']==receipt['dataset_sha256'])
    check('Original held-out score cache unchanged', digest(REPORTS/'heldout_test_scores.csv')==receipt['score_file_sha256'])
    check('Run lineage reconciled', selected['source_run_id']==test['source_run_id']==policy['source_run_id'] and selected['run_id']==test['selection_run_id'])
    m=test['metrics']
    check('Actual held-out business metrics reconcile', (m['tn'],m['fp'],m['fn'],m['tp'])==(1996,149,78,27) and m['review_transactions']==176 and m['review_capacity']==180 and m['scenario_cost_inr']==86800 and math.isclose(m['fraud_value_flagged'],230590.63,abs_tol=.01))
    check('Feature schema verified', schema['overall_status']=='PASS' and schema['raw_input_columns']==RAW_COLUMNS and schema['model_features']==MODEL_FEATURES)
    check('Dependency locks unchanged', all(digest(ROOT/name)==value for name,value in deps['dependency_file_hashes'].items()))
    core=['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','python-dateutil','six']
    win=deps['development_environment']['packages']; linux=deps['deployment_environment']['packages']
    runtime={'windows':{k:win[k] for k in [*core,'xgboost']}, 'linux':{k:linux[k] for k in [*core,'xgboost-cpu']}}
    check('Windows inference versions match freeze', platform.python_version()==deps['development_environment']['python'] and all(metadata.version(k)==v for k,v in runtime['windows'].items()))
    check('Shared Linux inference versions match', all(win[k]==linux[k] for k in core) and win['xgboost']==linux['xgboost-cpu'])
    # Read only validation rows for fresh inference references. Do not score test rows.
    train_info=next(x for x in dataset['proposed_partitions'] if x['partition']=='train')
    val_info=next(x for x in dataset['proposed_partitions'] if x['partition']=='validation')
    val=pd.read_csv(ROOT/'data'/'transactions.csv',skiprows=range(1,train_info['rows']+1),nrows=val_info['rows'],parse_dates=['transaction_timestamp'])
    check('Validation-only reference population', len(val)==2250 and val['transaction_timestamp'].min()==pd.Timestamp(val_info['start']) and val['transaction_timestamp'].max()==pd.Timestamp(val_info['end']))
    model=joblib.load(model_file)
    check('Complete fitted pipeline and positive class', list(model.named_steps)==['features','encode','model'] and np.array_equal(model.classes_,[0,1]) and model.named_steps['features'].func is build_features)
    names=list(model.named_steps['encode'].get_feature_names_out())
    check('Encoded feature schema reconciles', len(names)==len(set(names))==46 and list(model.named_steps['encode'].feature_names_in_)==MODEL_FEATURES)
    val_scores=scores(model,val[RAW_COLUMNS])
    check('Exact full validation replay fingerprint', score_digest(val_scores)==policy['validation_score_sha256'] and int((val_scores>=threshold).sum())==178)
    below=np.flatnonzero(val_scores<threshold); above=np.flatnonzero(val_scores>=threshold)
    indices=list(dict.fromkeys([*below[np.argsort(-val_scores[below],kind='stable')[:4]].tolist(), *above[np.argsort(val_scores[above],kind='stable')[:4]].tolist(), *np.linspace(0,len(val)-1,4,dtype=int).tolist(), *range(len(val))]))[:12]
    cases=[]
    for i in indices:
        row=val.iloc[i]
        raw={k:(row[k].isoformat(sep=' ') if k=='transaction_timestamp' else row[k].item() if isinstance(row[k],np.generic) else row[k]) for k in RAW_COLUMNS}
        cases.append({'transaction_id':row['transaction_id'],'input':raw,'expected_score':float(val_scores[i]),'expected_flag':int(val_scores[i]>=threshold)})
    check('Twelve validation reference cases and both decisions', len(cases)==12 and len({r['transaction_id'] for r in cases})==12 and {r['expected_flag'] for r in cases}=={0,1})
    threshold_config={'threshold':threshold,'comparator':'>=','positive_class':1,'review_rate_limit':policy['review_rate_limit'],'review_cost_inr':policy['review_cost_inr'],'missed_case_cost_inr':policy['missed_case_cost_inr'],'capacity_note':'Validation target, not a guaranteed live review cap.'}
    fixture={'source_partition':'validation','model_sha256':policy['model_sha256'],'threshold':threshold,'relative_tolerance':RTOL,'absolute_tolerance':ATOL,'cases':cases}
    preserve_json(MODELS/'feature_schema.json',schema)
    preserve_json(MODELS/'threshold_config.json',threshold_config)
    preserve_json(MODELS/'inference_reference.json',fixture)
    meta={'model_name':'Weighted XGBoost','candidate':policy['candidate'],'model_version':'1.0.0','model_path':policy['model_path'],'model_sha256':policy['model_sha256'],'dataset_sha256':policy['dataset_sha256'],'policy_sha256':policy_hash,'preprocessing_sha256':digest(ROOT/'python'/'preprocessing.py'),'feature_schema_source_sha256':digest(feature_path),'dependency_manifest_sha256':digest(OUTPUT/'dependency_manifest.json'),'python_version':deps['development_environment']['python'],'runtime_dependencies':runtime,'linux_lock_sha256':deps['dependency_file_hashes']['requirements-api.txt'],'linux_base_image':deps['deployment_environment']['python_base_image'],'training_period':train_info,'validation_period':val_info,'test_period':next(x for x in dataset['proposed_partitions'] if x['partition']=='test'),'raw_input_columns':RAW_COLUMNS,'encoded_feature_names':names,'target_mapping':{'0':'legitimate','1':'fraud'},'threshold':threshold,'threshold_comparator':'>=','score_semantics':'Uncalibrated positive-class risk score; not confirmed fraud or probability estimate.','validation_metrics':policy['validation_metrics'],'validation_scenario_cost_inr':policy['validation_scenario_cost_inr'],'heldout_metrics':m,'source_run_id':policy['source_run_id'],'selection_run_id':selected['run_id'],'heldout_run_id':test['run_id'],'deployment_file_sha256':{name:digest(MODELS/name) for name in ['feature_schema.json','threshold_config.json','inference_reference.json']},'limitations':['Synthetic data only; human review prototype.','Held-out recall 27/105; 78 missed cases, INR 455025.15 associated missed value.','Cost assumptions illustrative; fixed threshold does not guarantee future review capacity.','Actual FastAPI and Docker prediction parity pending Phase 4.']}
    preserve_json(MODELS/'model_metadata.json',meta)
    check('Portable deployment metadata created', load_json(MODELS/'model_metadata.json')==meta and all(digest(MODELS/k)==v for k,v in meta['deployment_file_sha256'].items()))
    # New interpreter: no notebook objects, no fit, no test scoring, no tracking database.
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--verify-only'],cwd=ROOT,capture_output=True,text=True,timeout=180)
    if result.returncode:
        print(result.stdout); print(result.stderr,file=sys.stderr)
        raise RuntimeError('Independent inference process failed.')
    evidence=json.loads(result.stdout.strip().splitlines()[-1])
    check('Fresh interpreter batch and single-row parity', evidence['status']=='PASS' and evidence['cases']==12 and evidence['batch_flags_match'] and evidence['single_flags_match'])
    check('Frozen inputs and test evidence unchanged', digest(model_file)==policy['model_sha256'] and digest(policy_path)==policy_hash and digest(ROOT/'data'/'transactions.csv')==policy['dataset_sha256'] and digest(REPORTS/'heldout_test_scores.csv')==receipt['score_file_sha256'])
    report={'overall_status':'PASS','qa_passed':sum(checks.values()),'qa_total':len(checks),'checks':checks,'model_sha256':policy['model_sha256'],'metadata_sha256':digest(MODELS/'model_metadata.json'),'threshold':threshold,'fresh_process':evidence,'new_test_predictions':0,'retraining_performed':False,'phase4_api_docker_parity':'PENDING'}
    (OUTPUT/'deployment_artifact_qa.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('\n===== DEPLOYMENT ARTIFACT SUMMARY =====')
    for name in ['selected_pipeline.joblib','model_metadata.json','feature_schema.json','threshold_config.json','inference_reference.json']:
        print(f'{name:<30} | {(MODELS/name).stat().st_size:,} bytes')
    print('Model SHA-256:',policy['model_sha256'])
    print('Exact threshold:',repr(threshold))
    print('Fresh process:',json.dumps(evidence))
    print(f'DEPLOYMENT ARTIFACT QA: {sum(checks.values())}/{len(checks)} PASS')
    print('Retraining performed: NO | New test predictions: 0')
    print('Actual API and Docker parity: PENDING PHASE 4')


if __name__=='__main__':
    if sys.argv[1:]==['--verify-only']:
        verify_only()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit('Usage: finalize_deployment.py [--verify-only]')
