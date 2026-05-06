import time
import numpy as np
from typing import Dict, Any
from logger import get_logger

log = get_logger(__name__)

CLUSTER_EXPLANATIONS = {
    0: "Low price segment - value-seeking buyers, suitable for bulk liquidation",
    1: "Stable segment - balanced demand-supply with low variance",
    2: "High demand segment - strong willingness-to-pay and trade velocity",
    3: "Volatile segment - fast price swings, requires tighter thresholds"
}

class ClusterPredictorService:
    def __init__(self, registry, preprocessing):
        self.registry = registry
        self.preprocessing = preprocessing
    
    def predict_cluster(self, input_data: Dict[str, Any]) -> dict:
        """Predict cluster using K-means"""
        t0 = time.perf_counter()
        
        model = self.registry.get("kmeans_clusterer")
        if not model:
            raise RuntimeError("K-means clusterer not loaded")
        
        # Prepare and scale features
        features = self.preprocessing.prepare_features(input_data)
        scaled = self.preprocessing.scale_features(features)
        
        # Predict cluster
        cluster_id = int(model.predict(scaled)[0])
        
        # Get distance to cluster center
        distances = model.transform(scaled)[0]
        distance_to_center = float(distances[cluster_id])
        
        # Get explanation
        explanation = CLUSTER_EXPLANATIONS.get(cluster_id, f"Cluster {cluster_id}")
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        metadata = self.registry.get_metadata("kmeans_clusterer")
        
        return {
            "cluster_id": cluster_id,
            "distance_to_center": distance_to_center,
            "cluster_explanation": explanation,
            "model_used": "kmeans_clusterer",
            "model_version": metadata.get("version", "unknown"),
            "latency_ms": latency_ms
        }
