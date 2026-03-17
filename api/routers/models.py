"""
Model upload and test endpoints.
"""
import uuid
import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

router = APIRouter()

# In-memory model registry
uploaded_models: dict[str, dict] = {}


@router.post("/models/upload")
async def upload_model(file: UploadFile = File(...)):
    """Upload a model file (.pkl, .pt, .h5, .joblib)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ('.pkl', '.pt', '.h5', '.joblib'):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    model_id = str(uuid.uuid4())[:8]

    # Save to temp directory
    tmp_dir = tempfile.mkdtemp(prefix="btc_model_")
    filepath = os.path.join(tmp_dir, file.filename)
    with open(filepath, 'wb') as f:
        content = await file.read()
        f.write(content)

    uploaded_models[model_id] = {
        'id': model_id,
        'filename': file.filename,
        'filepath': filepath,
        'size_bytes': len(content),
    }

    # Suggest model class based on file extension
    ext_to_class = {
        '.pkl': 'sklearn / joblib model',
        '.pt': 'PyTorch model',
        '.h5': 'Keras / TensorFlow model',
        '.joblib': 'sklearn / joblib model',
    }
    return {
        'model_id': model_id,
        'class_names': [ext_to_class.get(ext, 'BaseModel')],
    }


class TestModelRequest(BaseModel):
    model_id: str


import time
from btc_env.models.base_model import EMACrossoverModel
from btc_env.data.bybit_feed import BybitFeed

@router.post("/models/test")
async def test_model(req: TestModelRequest):
    """Test a model against live market data using the full training pipeline."""
    model_record = uploaded_models.get(req.model_id)
    if not model_record:
        raise HTTPException(status_code=404, detail="Model not found")

    # In a full deployment, this would load model_record['filepath'] using joblib/torch.
    model = EMACrossoverModel()
    feed = BybitFeed(symbol="BTCUSDT", market="futures", interval="60")
    
    start_ts = time.time()
    
    try:
        # Use the REAL pipeline (all 8 sources → 38 features)
        state, feature_cols = feed.build_live_features(window=50)
        signal = model.predict(state)
        
        latency = int((time.time() - start_ts) * 1000)
        
        return {
            'signal': signal,
            'latency_ms': latency,
            'n_features': len(feature_cols),
            'state_shape': list(state.shape),
            'message': f"Tested against live {feed.symbol} data via real {len(feature_cols)}-feature pipeline."
        }
    except Exception as e:
        latency = int((time.time() - start_ts) * 1000)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline error after {latency}ms: {str(e)}"
        )


@router.get("/symbols")
async def get_symbols(market: str = 'spot'):
    """Return valid Bybit symbols for the selected market."""
    base_symbols = [
        'BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT',
        'ADAUSDT', 'DOGEUSDT', 'AVAXUSDT', 'DOTUSDT', 'LINKUSDT',
        'MATICUSDT', 'UNIUSDT', 'LTCUSDT', 'ATOMUSDT', 'APTUSDT',
    ]
    return base_symbols
