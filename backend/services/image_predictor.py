import time
import numpy as np
from logger import get_logger

log = get_logger(__name__)

CLASS_NAMES = ["Fresh", "Rotten"]

class ImagePredictorService:
    def __init__(self, registry, preprocessing):
        self.registry = registry
        self.preprocessing = preprocessing
    
    def predict_fruit_freshness(self, image_bytes: bytes) -> dict:
        """Predict fruit freshness using fruit_classifier or cnn_food_quality"""
        t0 = time.perf_counter()
        
        # Try fruit_classifier first, fallback to cnn_food_quality
        model = self.registry.get("fruit_classifier")
        model_key = "fruit_classifier"
        
        if not model:
            model = self.registry.get("cnn_food_quality")
            model_key = "cnn_food_quality"
        
        if not model:
            raise RuntimeError("No fruit freshness model loaded")
        
        # Preprocess image
        tensor = self.preprocessing.preprocess_image(image_bytes)
        
        # Predict
        probs = model.predict(tensor, verbose=0)[0]
        class_idx = int(np.argmax(probs))
        freshness = CLASS_NAMES[class_idx]
        confidence = float(probs[class_idx])
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metadata = self.registry.get_metadata(model_key)
        
        return {
            "freshness": freshness,
            "confidence": confidence,
            "class_code": class_idx,
            "model_used": model_key,
            "model_version": metadata.get("version", "unknown"),
            "latency_ms": latency_ms
        }
