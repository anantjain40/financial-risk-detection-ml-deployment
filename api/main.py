"""Local FastAPI application for human-assisted financial risk review."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from api.inference import InferenceService, MODEL_VERSION
from api.schemas import TransactionInput, BatchPredictionRequest, PredictionResponse, BatchPredictionResponse

logger = logging.getLogger(__name__)


def create_app(service_factory=InferenceService):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = None
        try:
            app.state.service = service_factory()
        except Exception as exc:
            # Do not expose stack traces or transaction data through HTTP.
            logger.error('Model initialization failed: %s: %s', type(exc).__name__, str(exc))
        try:
            yield
        finally:
            app.state.service = None

    app = FastAPI(title='Financial Risk Intelligence Engine', version=MODEL_VERSION,
                  description='Synthetic-data prototype for human-assisted transaction review. Scores are uncalibrated; no automatic transaction blocking.', lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Do not echo raw invalid inputs (including NaN/Infinity) or internal context.
        return JSONResponse(status_code=422, content={'detail': [
            {'loc': [str(p) if not isinstance(p, int) else p for p in e['loc']],
             'msg': e['msg'], 'type': e['type']} for e in exc.errors()]})

    def ready(request):
        service = getattr(request.app.state, 'service', None)
        if service is None:
            raise HTTPException(status_code=503, detail='Model not ready')
        return service

    @app.get('/')
    def root():
        return {'service': 'Financial Risk Intelligence Engine', 'model_version': MODEL_VERSION, 'docs': '/docs', 'health': '/health', 'purpose': 'Human-assisted review prototype'}

    @app.get('/health')
    def health(request: Request):
        service = getattr(request.app.state, 'service', None)
        return JSONResponse(status_code=200 if service is not None else 503,
                            content={'status': 'healthy' if service is not None else 'not_ready', 'model_loaded': service is not None, 'model_version': service.version if service is not None else None})

    @app.get('/model-info')
    def model_info(request: Request):
        return ready(request).info

    @app.post('/predict', response_model=PredictionResponse, responses={503: {'description': 'Model not ready'}, 500: {'description': 'Inference failure'}})
    def predict(transaction: TransactionInput, request: Request):
        service = ready(request)
        try:
            return service.predict(transaction)
        except Exception as exc:
            logger.error('Single inference failure: %s', type(exc).__name__)
            raise HTTPException(status_code=500, detail='Inference failed') from None

    @app.post('/predict-batch', response_model=BatchPredictionResponse, responses={503: {'description': 'Model not ready'}, 500: {'description': 'Inference failure'}})
    def predict_batch(payload: BatchPredictionRequest, request: Request):
        service = ready(request)
        try:
            predictions = service.predict_batch(payload.transactions)
            return BatchPredictionResponse(count=len(predictions), predictions=predictions)
        except Exception as exc:
            logger.error('Batch inference failure: %s', type(exc).__name__)
            raise HTTPException(status_code=500, detail='Inference failed') from None

    return app


app = create_app()
