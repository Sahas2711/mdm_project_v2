import time
from typing import Dict, Any, Optional
from logger import get_logger

log = get_logger(__name__)

class SmartDecisionService:
    def __init__(self, crop_predictor, image_predictor, cluster_predictor):
        self.crop_predictor = crop_predictor
        self.image_predictor = image_predictor
        self.cluster_predictor = cluster_predictor
    
    def make_decision(
        self, 
        input_data: Dict[str, Any], 
        image_bytes: Optional[bytes] = None
    ) -> dict:
        """Make smart decision combining crop price, freshness, and clustering"""
        t0 = time.perf_counter()
        
        models_used = []
        
        # Step 1: Crop price prediction
        crop_result = self.crop_predictor.predict_crop_price(input_data)
        models_used.append(crop_result["model_used"])
        
        # Step 2: Fruit freshness (if image provided)
        freshness_result = None
        if image_bytes:
            try:
                freshness_result = self.image_predictor.predict_fruit_freshness(image_bytes)
                models_used.append(freshness_result["model_used"])
            except Exception as e:
                log.warning(f"Freshness prediction failed: {e}")
        
        # Step 3: Clustering (optional)
        cluster_result = None
        try:
            cluster_result = self.cluster_predictor.predict_cluster(input_data)
            models_used.append(cluster_result["model_used"])
        except Exception as e:
            log.warning(f"Clustering failed: {e}")
        
        # Step 4: Combine results
        if freshness_result and freshness_result["freshness"] == "Rotten":
            final_recommendation = "DO NOT SELL"
            reason = "Crop quality is poor (Rotten). Selling is not advisable regardless of market conditions."
        else:
            final_recommendation = crop_result["recommendation"]
            if freshness_result:
                reason = f"Crop is {freshness_result['freshness']} and market conditions suggest {final_recommendation}. {crop_result['market_insight']}"
            else:
                reason = f"Market conditions suggest {final_recommendation}. {crop_result['market_insight']}"
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        
        result = {
            "final_recommendation": final_recommendation,
            "reason": reason,
            "crop_prediction": crop_result,
            "confidence": crop_result["confidence"],
            "model_used": models_used,
            "latency_ms": latency_ms
        }
        
        if freshness_result:
            result["freshness"] = freshness_result
        
        if cluster_result:
            result["cluster"] = cluster_result
        
        return result
