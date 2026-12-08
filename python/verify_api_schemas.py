"""Phase 4 schema QA. No model loading, scoring, fitting, or package changes."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pydantic import ValidationError, __version__
from api.schemas import (TransactionInput, BatchPredictionRequest,
                         PredictionResponse, BatchPredictionResponse, MAX_BATCH_SIZE)


def main():
    schema = json.loads((ROOT / 'models/feature_schema.json').read_text(encoding='utf-8'))
    reference = json.loads((ROOT / 'models/inference_reference.json').read_text(encoding='utf-8'))
    cases = reference['cases']
    raw = cases[0]['input']
    threshold = reference['threshold']
    results = []

    def check(name, condition):
        passed = bool(condition)
        results.append({'check': name, 'status': 'PASS' if passed else 'FAIL'})
        print(f'{name:<58} | {"PASS" if passed else "FAIL"}')

    def rejects(model, payload):
        try:
            model.model_validate(payload)
        except ValidationError:
            return True
        return False

    def altered(key, value):
        return {**raw, key: value}

    def response(score):
        flag = score >= threshold
        return dict(model_version='1.0.0', risk_score=score, threshold=threshold,
                    review_required=flag, decision='FLAG_FOR_REVIEW' if flag else 'NO_REVIEW_FLAG')

    print('===== API SCHEMA CONTRACT QA =====')
    print('Pydantic:', __version__)
    check('Exactly 12 raw fields in frozen order', list(TransactionInput.model_fields) == schema['raw_input_columns'] and len(TransactionInput.model_fields)==12)
    check('All 12 input fields required', all(f.is_required() for f in TransactionInput.model_fields.values()))
    parsed = [TransactionInput.model_validate(row['input']).model_dump() for row in cases]
    check('All 12 validation references accepted', len(parsed)==12)
    check('Reference numeric and categorical values preserved', all(all(p[k]==r['input'][k] for k in raw if k!='transaction_timestamp') for p,r in zip(parsed,cases)))
    check('ISO T separator accepted and normalized', TransactionInput.model_validate(altered('transaction_timestamp','2026-08-01T01:02:03')).transaction_timestamp=='2026-08-01 01:02:03')
    check('Invalid calendar date rejected', rejects(TransactionInput,altered('transaction_timestamp','2026-02-30T01:02:03')))
    check('Timezone-aware timestamp rejected', rejects(TransactionInput,altered('transaction_timestamp','2026-08-01T01:02:03Z')))
    check('Missing required field rejected', rejects(TransactionInput,{k:v for k,v in raw.items() if k!='transaction_amount'}))
    check('Target and identifiers rejected', all(rejects(TransactionInput,altered(k,v)) for k,v in [('is_fraud',1),('customer_id','C00001'),('transaction_id','T000001')]))
    check('Negative and zero amount rejected', all(rejects(TransactionInput,altered('transaction_amount',v)) for v in [-1,0]))
    check('Zero historical average rejected', rejects(TransactionInput,altered('avg_transaction_amount_30d',0)))
    check('Non-finite amounts rejected', all(rejects(TransactionInput,altered('transaction_amount',v)) for v in [float('nan'),float('inf'),-float('inf')]))
    check('Numeric strings and boolean amounts rejected', all(rejects(TransactionInput,altered('transaction_amount',v)) for v in ['100',True]))
    check('Negative count rejected', rejects(TransactionInput,altered('transactions_last_24h',-1)))
    check('Fractional counts rejected', rejects(TransactionInput,altered('failed_attempts_last_24h',1.5)))
    check('Malformed binary flags rejected', all(rejects(TransactionInput,altered(k,v)) for k in ['new_device_flag','international_transaction_flag','location_mismatch_flag'] for v in [-1,2,True,'1',1.0]))
    check('Unknown categories rejected', all(rejects(TransactionInput,altered(k,'unknown')) for k in ['transaction_type','merchant_category','payment_channel']))
    check('Empty batch rejected', rejects(BatchPredictionRequest,{'transactions':[]}))
    check('100-record batch accepted', len(BatchPredictionRequest.model_validate({'transactions':[raw]*MAX_BATCH_SIZE}).transactions)==MAX_BATCH_SIZE)
    check('Oversized batch rejected', rejects(BatchPredictionRequest,{'transactions':[raw]*(MAX_BATCH_SIZE+1)}))
    check('Invalid member rejects batch', rejects(BatchPredictionRequest,{'transactions':[raw,altered('transaction_amount',-1)]}))
    check('Both response decisions and exact boundary accepted', all(PredictionResponse.model_validate(response(s)).review_required == (s>=threshold) for s in [0.0,threshold,1.0]))
    check('Inconsistent decision rejected', rejects(PredictionResponse,{**response(threshold),'review_required':False}))
    check('Batch response count reconciled', rejects(BatchPredictionResponse,{'count':2,'predictions':[response(threshold)]}) and BatchPredictionResponse.model_validate({'count':1,'predictions':[response(threshold)]}).count==1)
    passed=sum(r['status']=='PASS' for r in results)
    status='PASS' if passed==len(results)==24 else 'FAIL'
    report={'overall_status':status,'qa_passed':passed,'qa_total':len(results),'pydantic_version':__version__,'checks':results,'model_scoring_performed':False}
    (ROOT/'output/api_schema_qa.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'API SCHEMA QA: {passed}/{len(results)} {status}')
    print('Model scoring performed: NO')
    if status!='PASS':
        raise SystemExit(1)

if __name__=='__main__':
    main()
