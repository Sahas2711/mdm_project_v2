import numpy as np
from typing import Dict, List, Any
from logger import get_logger

log = get_logger(__name__)

class PreprocessingService:
    def __init__(self, registry):
        self.registry = registry
    
    def get_label_encoder_classes(self) -> Dict[str, List[str]]:
        """Return all label encoder classes for frontend dropdowns"""
        encoders = self.registry.get("label_encoders")
        if not encoders:
            return {}
        
        result = {}
        for key, encoder in encoders.items():
            if hasattr(encoder, 'classes_'):
                result[key] = encoder.classes_.tolist()
        return result
    
    def get_feature_columns(self) -> List[str]:
        """Return feature column names"""
        cols = self.registry.get("feature_columns")
        if cols:
            return cols
        cols = self.registry.get("features")
        if cols:
            return cols
        return ["min_price", "max_price"]
    
    def encode_categorical(self, field: str, value: str) -> int:
        """Encode a categorical value using label encoders"""
        encoders = self.registry.get("label_encoders")
        if not encoders or field not in encoders:
            log.warning(f"No encoder for field: {field}")
            return 0
        
        encoder = encoders[field]
        try:
            return int(encoder.transform([value])[0])
        except ValueError:
            log.warning(f"Unknown value '{value}' for field '{field}', using 0")
            return 0
    
    def prepare_features(self, data: Dict[str, Any]) -> np.ndarray:
        """Prepare feature array from input dict"""
        feature_cols = self.get_feature_columns()
        features = []
        
        for col in feature_cols:
            if col in data:
                features.append(data[col])
            else:
                log.warning(f"Missing feature: {col}, using 0")
                features.append(0)
        
        return np.array([features])
    
    def scale_features(self, features: np.ndarray) -> np.ndarray:
        """Scale features using available scaler"""
        scaler = self.registry.get("feature_scaler")
        if not scaler:
            scaler = self.registry.get("scaler")
        
        if not scaler:
            log.warning("No scaler available, returning unscaled features")
            return features
        
        return scaler.transform(features)
    
    def preprocess_image(self, image_bytes: bytes, target_size=(224, 224)):
        """Preprocess image for CNN models (normalized 0-1)"""
        from PIL import Image
        from io import BytesIO
        
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img = img.resize(target_size, Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)
    
    def preprocess_image_raw(self, image_bytes: bytes, target_size=(224, 224)):
        """Preprocess image for CNN models (raw 0-255)"""
        from PIL import Image
        from io import BytesIO
        
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img = img.resize(target_size, Image.BILINEAR)
        arr = np.array(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)
