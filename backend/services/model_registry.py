import joblib
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Any
from logger import get_logger
from services.model_loader_compat import load_h5_model_safe

log = get_logger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"

class ModelRegistry:
    def __init__(self):
        self._lock = threading.RLock()
        self._models: Dict[str, Any] = {}
        self._metadata: Dict[str, dict] = {}
        
    def load_all(self):
        with self._lock:
            # Load pickle models
            self._load_pkl("crop_model", "crop_model.pkl")
            self._load_pkl("crop_price_classifier", "crop_price_classifier.pkl")
            self._load_pkl("scaler", "scaler.pkl")
            self._load_pkl("feature_scaler", "feature_scaler.pkl")
            self._load_pkl("features", "features.pkl")
            self._load_pkl("feature_columns", "feature_columns.pkl")
            self._load_pkl("label_encoders", "label_encoders.pkl")
            self._load_pkl("kmeans_clusterer", "kmeans_clusterer.pkl")
            
            # Load Keras models
            self._load_h5("ann_model", "ann_model.h5")
            self._load_h5("dnn_model", "dnn_model.h5")
            self._load_h5("fruit_classifier", "fruit_classifier.h5")
            self._load_h5("cnn_food_quality", "cnn_food_quality_model.h5")
            
            log.info(f"Model registry loaded: {list(self._models.keys())}")
    
    def _load_pkl(self, key: str, filename: str):
        path = MODELS_DIR / filename
        if not path.exists():
            log.warning(f"Model file not found: {filename}")
            self._metadata[key] = {"loaded": False, "error": "File not found", "path": str(path)}
            return
        try:
            model = joblib.load(path)
            self._models[key] = model
            self._metadata[key] = {
                "loaded": True,
                "filename": filename,
                "version": str(int(path.stat().st_mtime)),
                "loaded_at": time.time(),
                "type": "pkl"
            }
            log.info(f"Loaded {key} from {filename}")
        except Exception as e:
            log.error(f"Failed to load {key}: {e}")
            self._metadata[key] = {"loaded": False, "error": str(e), "filename": filename}
    
    def _load_h5(self, key: str, filename: str):
        path = MODELS_DIR / filename
        
        log.info(f"Attempting to load {key} from {path}")
        log.info(f"File exists: {path.exists()}")
        log.info(f"Absolute path: {path.resolve()}")
        
        if not path.exists():
            log.error(f"Model file not found: {filename} at {path}")
            self._metadata[key] = {
                "loaded": False, 
                "error": "File not found", 
                "path": str(path.resolve()),
                "exists": False
            }
            return
        
        try:
            # Use custom loader that handles version incompatibilities
            model = load_h5_model_safe(path)
            
            self._models[key] = model
            self._metadata[key] = {
                "loaded": True,
                "filename": filename,
                "path": str(path.resolve()),
                "exists": True,
                "version": str(int(path.stat().st_mtime)),
                "loaded_at": time.time(),
                "type": "h5",
                "input_shape": str(model.input_shape) if hasattr(model, 'input_shape') else None,
                "output_shape": str(model.output_shape) if hasattr(model, 'output_shape') else None
            }
            log.info(f"Successfully loaded {key} from {filename}")
            log.info(f"  Input shape: {model.input_shape if hasattr(model, 'input_shape') else 'N/A'}")
            log.info(f"  Output shape: {model.output_shape if hasattr(model, 'output_shape') else 'N/A'}")
            
        except Exception as e:
            log.error(f"Failed to load {key} from {filename}: {type(e).__name__}: {e}")
            import traceback
            log.error(f"Traceback: {traceback.format_exc()}")
            self._metadata[key] = {
                "loaded": False, 
                "error": f"{type(e).__name__}: {str(e)}", 
                "filename": filename,
                "path": str(path.resolve()),
                "exists": path.exists()
            }
    
    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            return self._models.get(key)
    
    def get_metadata(self, key: str) -> dict:
        with self._lock:
            return self._metadata.get(key, {"loaded": False, "error": "Not found"})
    
    def all_metadata(self) -> Dict[str, dict]:
        with self._lock:
            return dict(self._metadata)
    
    def is_loaded(self, key: str) -> bool:
        with self._lock:
            return key in self._models

registry = ModelRegistry()
