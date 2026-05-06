import time
import numpy as np
from typing import Dict, Any
from logger import get_logger
from intelligence import enrich

log = get_logger(__name__)

class CropPredictorService:
    def __init__(self, registry, preprocessing):
        self.registry = registry
        self.preprocessing = preprocessing
    
    def predict_crop_price(self, input_data: Dict[str, Any], model_key: str = "crop_price_classifier") -> dict:
        """Predict crop price using specified model"""
        t0 = time.perf_counter()
        
        # Try primary model first, fallback to crop_model
        model = self.registry.get(model_key)
        if not model:
            model_key = "crop_model"
            model = self.registry.get(model_key)
        
        if not model:
            raise RuntimeError("No crop price model loaded")
        
        # Prepare features
        features = self.preprocessing.prepare_features(input_data)
        scaled = self.preprocessing.scale_features(features)
        
        # Predict
        raw_prediction = model.predict(scaled)[0]
        
        # Handle different model output types
        if isinstance(raw_prediction, (int, np.integer)):
            prediction = int(raw_prediction)
        elif isinstance(raw_prediction, str):
            # Map string predictions to numeric codes
            price_map = {"Low": 0, "Medium": 1, "High": 2}
            prediction = price_map.get(raw_prediction, 1)
        else:
            try:
                prediction = int(raw_prediction)
            except (ValueError, TypeError):
                prediction = 1  # default to medium
        
        # Map prediction to recommendation
        if prediction == 0:  # Low price
            recommendation = "HOLD"
        elif prediction == 1:  # Medium price
            recommendation = "HOLD"
        else:  # High price (2)
            recommendation = "SELL"
        
        # Get confidence and insights
        min_price = input_data.get("min_price", 0)
        max_price = input_data.get("max_price", 0)
        
        # For binary classification compatibility
        binary_prediction = 1 if prediction >= 2 else 0
        intelligence = enrich(model, scaled, binary_prediction, min_price, max_price)
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metadata = self.registry.get_metadata(model_key)
        
        return {
            "model_used": model_key,
            "model_version": metadata.get("version", "unknown"),
            "prediction": prediction,
            "prediction_code": prediction,
            "recommendation": recommendation,
            "confidence": intelligence["confidence"],
            "price_range_analysis": intelligence["price_range_analysis"],
            "market_insight": intelligence["market_insight"],
            "input_used": input_data,
            "latency_ms": latency_ms
        }
    
    def predict_ann(self, input_data: Dict[str, Any]) -> dict:
        """Predict using ANN model"""
        t0 = time.perf_counter()
        
        model = self.registry.get("ann_model")
        if not model:
            raise RuntimeError("ANN model not loaded")
        
        features = self.preprocessing.prepare_features(input_data)
        scaled = self.preprocessing.scale_features(features)
        
        # Predict with Keras model
        probs = model.predict(scaled, verbose=0)[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        recommendation = "SELL" if prediction == 1 else "HOLD"
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metadata = self.registry.get_metadata("ann_model")
        
        return {
            "model_used": "ann_model",
            "model_version": metadata.get("version", "unknown"),
            "prediction": prediction,
            "recommendation": recommendation,
            "confidence": confidence,
            "probabilities": probs.tolist(),
            "latency_ms": latency_ms
        }
    
    def predict_dnn(self, input_data: Dict[str, Any]) -> dict:
        """Predict using DNN model"""
        t0 = time.perf_counter()
        
        model = self.registry.get("dnn_model")
        if not model:
            raise RuntimeError("DNN model not loaded")
        
        features = self.preprocessing.prepare_features(input_data)
        scaled = self.preprocessing.scale_features(features)
        
        # Predict with Keras model
        probs = model.predict(scaled, verbose=0)[0]
        prediction = int(np.argmax(probs))
        confidence = float(probs[prediction])
        recommendation = "SELL" if prediction == 1 else "HOLD"
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metadata = self.registry.get_metadata("dnn_model")
        
        return {
            "model_used": "dnn_model",
            "model_version": metadata.get("version", "unknown"),
            "prediction": prediction,
            "recommendation": recommendation,
            "confidence": confidence,
            "probabilities": probs.tolist(),
            "latency_ms": latency_ms
        }
    
    def compare_models(self, input_data: Dict[str, Any]) -> list:
        """Compare all available crop models"""
        results = []
        
        # Try crop_price_classifier / crop_model
        try:
            result = self.predict_crop_price(input_data)
            results.append({
                "model_name": result["model_used"],
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "recommendation": result["recommendation"],
                "latency_ms": result["latency_ms"],
                "status": "success"
            })
        except Exception as e:
            results.append({
                "model_name": "crop_price_classifier",
                "status": "error",
                "error": str(e)
            })
        
        # Try ANN
        if self.registry.is_loaded("ann_model"):
            try:
                result = self.predict_ann(input_data)
                results.append({
                    "model_name": "ann_model",
                    "prediction": result["prediction"],
                    "confidence": result["confidence"],
                    "recommendation": result["recommendation"],
                    "latency_ms": result["latency_ms"],
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "model_name": "ann_model",
                    "status": "error",
                    "error": str(e)
                })
        
        # Try DNN
        if self.registry.is_loaded("dnn_model"):
            try:
                result = self.predict_dnn(input_data)
                results.append({
                    "model_name": "dnn_model",
                    "prediction": result["prediction"],
                    "confidence": result["confidence"],
                    "recommendation": result["recommendation"],
                    "latency_ms": result["latency_ms"],
                    "status": "success"
                })
            except Exception as e:
                results.append({
                    "model_name": "dnn_model",
                    "status": "error",
                    "error": str(e)
                })
        
        return results
