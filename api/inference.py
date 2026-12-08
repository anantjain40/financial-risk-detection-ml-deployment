"""Read-only inference service for the frozen Project 13 model release."""
import hashlib
import io
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd
from python.preprocessing import RAW_COLUMNS, MODEL_FEATURES, build_features
from api.schemas import TransactionInput, PredictionResponse, MAX_BATCH_SIZE

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = '1.0.0'
MODEL_SHA256 = '956c2eeb8a43f56d76689119c6e2658b9d6a206d813ed456714e5254233dbb30'
THRESHOLD = 0.6168869137763977


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class InferenceService:
    """Load a trusted local artifact once; never fit or modify it."""
    def __init__(self, root=ROOT):
        root = Path(root)
        models = root / 'models'
        meta = json.loads((models / 'model_metadata.json').read_bytes())
        require(meta['model_version'] == MODEL_VERSION and meta['candidate'] == 'xgb_weighted', 'Unexpected model release')
        require(meta['model_path'] == 'models/selected_pipeline.joblib', 'Unexpected model path')
        require(meta['model_sha256'] == MODEL_SHA256, 'Unexpected model fingerprint')
        require(meta['threshold'] == THRESHOLD and meta['threshold_comparator'] == '>=', 'Unexpected decision policy')
        require(meta['raw_input_columns'] == RAW_COLUMNS == list(TransactionInput.model_fields), 'Raw schema mismatch')
        require(digest((root / 'python/preprocessing.py').read_bytes()) == meta['preprocessing_sha256'], 'Preprocessing checksum mismatch')
        expected_files = {'feature_schema.json', 'threshold_config.json', 'inference_reference.json'}
        require(set(meta['deployment_file_sha256']) == expected_files, 'Release file list mismatch')
        release = {}
        for name in sorted(expected_files):
            data = (models / name).read_bytes()
            require(digest(data) == meta['deployment_file_sha256'][name], f'Release checksum mismatch: {name}')
            release[name] = json.loads(data)
        schema = release['feature_schema.json']
        policy = release['threshold_config.json']
        reference = release['inference_reference.json']
        require(schema['raw_input_columns'] == RAW_COLUMNS and schema['model_features'] == MODEL_FEATURES, 'Feature contract mismatch')
        require(policy['threshold'] == THRESHOLD and policy['comparator'] == '>=' and policy['positive_class'] == 1, 'Policy mismatch')
        require(reference['threshold'] == THRESHOLD and reference['model_sha256'] == MODEL_SHA256 and reference['source_partition'] == 'validation', 'Reference contract mismatch')
        require(platform.python_version() == meta['python_version'], 'Python version mismatch')
        require(sys.platform in ('win32', 'linux'), 'Unsupported runtime platform')
        expected = meta['runtime_dependencies']['windows' if sys.platform == 'win32' else 'linux']
        core = {'numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','python-dateutil','six', 'xgboost' if sys.platform == 'win32' else 'xgboost-cpu'}
        require(set(expected) == core, 'Runtime dependency contract mismatch')
        for name, version in expected.items():
            require(metadata.version(name) == version, f'Runtime version mismatch: {name}')
        # Deserialize the same trusted bytes that were hashed, not another file read.
        model_bytes = (models / 'selected_pipeline.joblib').read_bytes()
        require(digest(model_bytes) == MODEL_SHA256, 'Model checksum mismatch')
        self._model = joblib.load(io.BytesIO(model_bytes))
        require(list(self._model.named_steps) == ['features','encode','model'], 'Pipeline structure mismatch')
        require(self._model.named_steps['features'].func is build_features, 'Feature function mismatch')
        require(np.array_equal(self._model.classes_, [0,1]), 'Class order mismatch')
        encoder = self._model.named_steps['encode']
        require(list(encoder.feature_names_in_) == MODEL_FEATURES, 'Encoder feature mismatch')
        names = list(encoder.get_feature_names_out())
        require(len(names) == len(set(names)) == 46 and names == meta['encoded_feature_names'], 'Encoded feature mismatch')
        self._lock = Lock()
        self.version = MODEL_VERSION
        self.threshold = THRESHOLD
        self.info = {
            'model_name': meta['model_name'], 'candidate': meta['candidate'],
            'model_version': self.version, 'model_sha256': MODEL_SHA256,
            'threshold': self.threshold, 'comparator': '>=',
            'raw_input_columns': RAW_COLUMNS, 'encoded_feature_count': len(names),
            'score_semantics': meta['score_semantics'],
            'validation_metrics': meta['validation_metrics'],
            'heldout_metrics': meta['heldout_metrics'],
            'review_rate_limit': policy['review_rate_limit'],
            'capacity_note': policy['capacity_note'],
            'limitations': meta['limitations'],
        }
        # Readiness includes numerical validation-reference replay, never held-out scoring.
        cases = reference['cases']
        require(len(cases) == 12 and {c['expected_flag'] for c in cases} == {0,1}, 'Reference cases invalid')
        responses = self.predict_batch([TransactionInput.model_validate(c['input']) for c in cases])
        require(np.allclose([r.risk_score for r in responses], [c['expected_score'] for c in cases], rtol=1e-6, atol=1e-7), 'Startup reference scores differ')
        require([int(r.review_required) for r in responses] == [c['expected_flag'] for c in cases], 'Startup reference flags differ')

    def predict_batch(self, transactions):
        require(1 <= len(transactions) <= MAX_BATCH_SIZE, 'Invalid batch length')
        require(all(isinstance(t, TransactionInput) for t in transactions), 'Validated transactions required')
        frame = pd.DataFrame([t.model_dump() for t in transactions], columns=RAW_COLUMNS)
        # Serialize inference in each worker to keep thread/CPU use predictable.
        with self._lock:
            scores = np.asarray(self._model.predict_proba(frame)[:, 1], dtype=float)
        require(scores.shape == (len(frame),) and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), 'Invalid model scores')
        responses = []
        for value in scores:
            score = float(value)
            flag = score >= self.threshold
            responses.append(PredictionResponse(model_version=self.version, risk_score=score, threshold=self.threshold, review_required=flag, decision='FLAG_FOR_REVIEW' if flag else 'NO_REVIEW_FLAG'))
        return responses

    def predict(self, transaction):
        return self.predict_batch([transaction])[0]
