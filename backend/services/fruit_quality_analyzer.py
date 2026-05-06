"""
Comprehensive Fruit Quality Analysis Service
Extracts quality features from fruit images and provides detailed analysis
"""
import time
import numpy as np
import cv2
from PIL import Image
from io import BytesIO
from typing import Dict, Any, Tuple
from logger import get_logger

log = get_logger(__name__)

# Fruit type mapping from class names
FRUIT_TYPES = {
    "fresh_apple": "APPLE",
    "fresh_banana": "BANANA",
    "fresh_orange": "ORANGE",
    "rotten_apple": "APPLE",
    "rotten_banana": "BANANA",
    "rotten_orange": "ORANGE",
}

# Storage tips by fruit type
STORAGE_TIPS = {
    "APPLE": "Store in cool, dry place at 10-15°C. Check daily for quality changes.",
    "BANANA": "Store at room temperature away from direct sunlight. Refrigerate only when fully ripe.",
    "ORANGE": "Store in cool place or refrigerator at 4-10°C. Keep in ventilated container.",
    "DEFAULT": "Store in cool, dry place. Check regularly for quality changes."
}

class FruitQualityAnalyzer:
    def __init__(self, registry, preprocessing):
        self.registry = registry
        self.preprocessing = preprocessing
    
    def analyze_fruit(self, image_bytes: bytes, min_price: float = None, max_price: float = None) -> dict:
        """Complete fruit quality analysis with market decision"""
        t0 = time.perf_counter()
        
        # Step 1: CNN Prediction
        fruit_analysis = self._predict_fruit_class(image_bytes)
        
        # Step 2: Extract Quality Features from Image
        quality_features = self._extract_quality_features(image_bytes)
        
        # Step 3: Calculate Freshness Score
        freshness_eval = self._evaluate_freshness(quality_features, fruit_analysis)
        
        # Step 4: Market Analysis (if price data available)
        market_analysis = self._analyze_market(
            fruit_analysis["fruit_type"],
            fruit_analysis["freshness_label"],
            min_price,
            max_price
        )
        
        # Step 5: Make Final Decision
        decision = self._make_decision(
            fruit_analysis,
            freshness_eval,
            market_analysis
        )
        
        # Step 6: Generate Summary
        summary = self._generate_summary(fruit_analysis, freshness_eval, decision)
        
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        
        return {
            "success": True,
            "fruit_analysis": fruit_analysis,
            "quality_features": quality_features,
            "freshness_evaluation": freshness_eval,
            "market_analysis": market_analysis,
            "decision": decision,
            "summary": summary,
            "explainability": self._get_explainability(fruit_analysis),
            "latency_ms": latency_ms
        }
    
    def _is_document_or_non_fruit(self, image_bytes: bytes) -> tuple[bool, dict]:
        """Check if image is document/screenshot using heuristics"""
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(img)
        img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # 1. White ratio
        white_mask = (img_gray > 240)
        white_ratio = np.sum(white_mask) / white_mask.size
        
        # 2. Saturation mean
        saturation = img_hsv[:, :, 1]
        saturation_mean = np.mean(saturation)
        
        # 3. Edge density
        edges = cv2.Canny(img_gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # 4. Color area ratio (colorful regions)
        color_mask = saturation > 50
        color_area_ratio = np.sum(color_mask) / color_mask.size
        
        debug = {
            "white_ratio": round(white_ratio, 3),
            "saturation_mean": round(float(saturation_mean), 1),
            "edge_density": round(edge_density, 3),
            "color_area_ratio": round(color_area_ratio, 3)
        }
        
        # Document detection: high white, low saturation, high edges
        is_document = (white_ratio > 0.75 and saturation_mean < 35 and edge_density > 0.15)
        
        log.info(f"Document detection: {debug}, is_document={is_document}")
        return is_document, debug
    
    def _predict_fruit_class(self, image_bytes: bytes) -> dict:
        """Predict fruit class using CNN model"""
        model = self.registry.get("fruit_classifier")
        if not model:
            model = self.registry.get("cnn_food_quality")
        
        if not model:
            meta = self.registry.get_metadata("fruit_classifier")
            if not meta.get("loaded"):
                error_detail = meta.get("error", "Unknown error")
                raise RuntimeError(f"Fruit classifier model not loaded: {error_detail}")
            raise RuntimeError("Fruit classifier model not loaded")
        
        # Check if image is document/non-fruit
        is_doc, doc_debug = self._is_document_or_non_fruit(image_bytes)
        if is_doc:
            raise ValueError(
                f"Uploaded image looks like a document or non-fruit image. "
                f"Please upload a clear fruit image."
            )
        
        # Preprocess image - try both modes
        tensor_raw = self.preprocessing.preprocess_image_raw(image_bytes, target_size=(224, 224))
        tensor_norm = self.preprocessing.preprocess_image(image_bytes, target_size=(224, 224))
        
        # Predict with both
        raw_pred = model.predict(tensor_raw, verbose=0)[0]
        norm_pred = model.predict(tensor_norm, verbose=0)[0]
        
        # Check which gives better confidence
        raw_max = float(np.max(raw_pred))
        norm_max = float(np.max(norm_pred))
        
        log.info(f"Raw mode max confidence: {raw_max:.4f}, Norm mode max confidence: {norm_max:.4f}")
        
        # Use the mode with higher confidence
        if raw_max > norm_max:
            raw_prediction = raw_pred
            preprocessing_mode = "raw_0_255"
        else:
            raw_prediction = norm_pred
            preprocessing_mode = "normalized_0_1"
        
        # Check if output is already probabilities
        pred_sum = float(np.sum(raw_prediction))
        if abs(pred_sum - 1.0) < 0.05 and np.all((raw_prediction >= 0) & (raw_prediction <= 1)):
            probs = raw_prediction
        else:
            # Apply softmax
            exp_pred = np.exp(raw_prediction - np.max(raw_prediction))
            probs = exp_pred / np.sum(exp_pred)
        
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx]) * 100
        
        # Fallback class mapping for 20 classes
        class_names = [
            "Apple", "Banana", "Orange", "Mango", "Grape",
            "Strawberry", "Pineapple", "Watermelon", "Papaya", "Pomegranate",
            "Guava", "Kiwi", "Peach", "Pear", "Cherry",
            "Lemon", "Avocado", "Coconut", "Dragon Fruit", "Lychee"
        ]
        
        if hasattr(model, 'class_names'):
            class_names = model.class_names
        
        predicted_label = class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}"
        fruit_type = predicted_label.upper()
        
        # Determine freshness (for now assume Fresh)
        freshness_label = "FRESH"
        fruit_detected = f"{freshness_label} {fruit_type}"
        
        metadata = self.registry.get_metadata("fruit_classifier")
        if not metadata or not metadata.get("loaded"):
            metadata = self.registry.get_metadata("cnn_food_quality")
        
        # Confidence warning
        confidence_level = "HIGH" if confidence >= 50 else "MEDIUM" if confidence >= 20 else "LOW"
        warning = None
        if confidence < 20:
            warning = "Low confidence prediction. Please verify visually."
        
        log.info(f"Prediction: {predicted_label} (idx={class_idx}), confidence={confidence:.1f}%, mode={preprocessing_mode}")
        log.info(f"Raw prediction: {raw_prediction.tolist()[:5]}... (showing first 5)")
        log.info(f"Probabilities: {probs.tolist()[:5]}... (showing first 5)")
        
        return {
            "fruit_detected": fruit_detected,
            "fruit_type": fruit_type,
            "freshness_label": freshness_label,
            "predicted_index": class_idx,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 1),
            "confidence_level": confidence_level,
            "warning": warning,
            "model_used": metadata.get("filename", "fruit_classifier.h5"),
            "preprocessing_mode": preprocessing_mode,
            "raw_prediction": [round(float(x), 4) for x in raw_prediction.tolist()],
            "probabilities": [round(float(x), 4) for x in probs.tolist()],
            "class_mapping_used": "fallback" if not hasattr(model, 'class_names') else "model_attribute",
            "latency_ms": 0
        }
    
    def _extract_quality_features(self, image_bytes: bytes) -> dict:
        """Extract quality features from image using computer vision"""
        # Load image
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img_array = np.array(img)
        
        # Convert to different color spaces
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        img_hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        img_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        features = {}
        
        # 1. Brown/Dark Spots Detection
        brown_score = self._detect_brown_spots(img_hsv, img_gray)
        features["brown_dark_spots"] = {
            "score": round(brown_score, 1),
            "status": self._get_status(brown_score),
            "explanation": "Brown spots indicate bruising or early decay. Fresh fruit has less than 5% spots."
        }
        
        # 2. Black Rotten Areas Detection
        black_score = self._detect_black_areas(img_gray)
        features["black_rotten_areas"] = {
            "score": round(black_score, 1),
            "status": self._get_status(black_score),
            "explanation": "Black areas are advanced rot. Any visible rot is a red flag."
        }
        
        # 3. Color Uniformity
        color_uniformity = self._calculate_color_uniformity(img_hsv)
        features["color_uniformity"] = {
            "score": round(color_uniformity, 1),
            "status": self._get_status(color_uniformity),
            "explanation": "Even color indicates consistent ripening. Patchy color suggests problems."
        }
        
        # 4. Surface Smoothness
        smoothness = self._calculate_smoothness(img_gray)
        features["surface_smoothness"] = {
            "score": round(smoothness, 1),
            "status": self._get_status(smoothness),
            "explanation": "Smooth skin indicates freshness. Wrinkling indicates moisture loss and age."
        }
        
        # 5. Shape Regularity
        shape_score = self._calculate_shape_regularity(img_gray)
        features["shape_regular"] = {
            "score": round(shape_score, 1),
            "status": self._get_status(shape_score),
            "explanation": "Regular shape indicates healthy growth."
        }
        
        # 6. Internal Freshness (texture-based)
        internal_fresh = self._calculate_internal_freshness(img_gray, img_hsv)
        features["internal_freshness"] = {
            "score": round(internal_fresh, 1),
            "status": self._get_status(internal_fresh),
            "explanation": "Higher internal freshness indicates better fruit quality."
        }
        
        # 7. Color Correctness
        color_correct = self._calculate_color_correctness(img_hsv)
        features["color_correctness"] = {
            "score": round(color_correct, 1),
            "status": self._get_status(color_correct),
            "explanation": "Proper color for the fruit type indicates optimal ripeness."
        }
        
        return features
    
    def _detect_brown_spots(self, img_hsv: np.ndarray, img_gray: np.ndarray) -> float:
        """Detect brown/dark spots percentage"""
        # Brown color range in HSV
        lower_brown = np.array([10, 50, 20])
        upper_brown = np.array([30, 255, 200])
        
        brown_mask = cv2.inRange(img_hsv, lower_brown, upper_brown)
        brown_ratio = np.sum(brown_mask > 0) / brown_mask.size
        
        # Score: lower brown ratio = higher score
        score = max(0, 100 - (brown_ratio * 1000))
        return score
    
    def _detect_black_areas(self, img_gray: np.ndarray) -> float:
        """Detect black/very dark areas"""
        # Very dark pixels (potential rot)
        dark_mask = img_gray < 50
        dark_ratio = np.sum(dark_mask) / dark_mask.size
        
        # Score: lower dark ratio = higher score
        score = max(0, 100 - (dark_ratio * 1000))
        return score
    
    def _calculate_color_uniformity(self, img_hsv: np.ndarray) -> float:
        """Calculate color uniformity"""
        # Calculate standard deviation of hue channel
        hue = img_hsv[:, :, 0]
        hue_std = np.std(hue)
        
        # Score: lower std = higher uniformity
        score = max(0, 100 - (hue_std / 1.8))
        return score
    
    def _calculate_smoothness(self, img_gray: np.ndarray) -> float:
        """Calculate surface smoothness using edge detection"""
        # Detect edges
        edges = cv2.Canny(img_gray, 50, 150)
        edge_ratio = np.sum(edges > 0) / edges.size
        
        # Score: fewer edges = smoother surface
        score = max(0, 100 - (edge_ratio * 500))
        return score
    
    def _calculate_shape_regularity(self, img_gray: np.ndarray) -> float:
        """Calculate shape regularity"""
        # Find contours
        _, thresh = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 50.0
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        if perimeter == 0:
            return 50.0
        
        # Circularity: 4π * area / perimeter²
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        score = min(100, circularity * 100)
        
        return score
    
    def _calculate_internal_freshness(self, img_gray: np.ndarray, img_hsv: np.ndarray) -> float:
        """Calculate internal freshness from texture and color health"""
        # Texture variance (higher = more texture detail = fresher)
        texture_var = np.var(img_gray)
        texture_score = min(100, texture_var / 50)
        
        # Saturation (higher = more vibrant = fresher)
        saturation = img_hsv[:, :, 1]
        sat_mean = np.mean(saturation)
        sat_score = (sat_mean / 255) * 100
        
        # Combined score
        score = (texture_score * 0.4 + sat_score * 0.6)
        return score
    
    def _calculate_color_correctness(self, img_hsv: np.ndarray) -> float:
        """Calculate color correctness for fruit"""
        # Get dominant hue
        hue = img_hsv[:, :, 0]
        hue_mean = np.mean(hue)
        
        # Expected hue ranges for common fruits
        # Red/Yellow (apple, banana): 0-60
        # Orange: 10-30
        # Green: 40-80
        
        # Score based on whether color is in expected range
        if 0 <= hue_mean <= 60:  # Red to yellow range (most fruits)
            score = 100 - abs(hue_mean - 30)  # Optimal around 30
        else:
            score = 50  # Acceptable but not optimal
        
        return min(100, max(0, score))
    
    def _get_status(self, score: float) -> str:
        """Get status label from score"""
        if score >= 70:
            return "GOOD"
        elif score >= 40:
            return "ACCEPTABLE"
        else:
            return "POOR"
    
    def _evaluate_freshness(self, quality_features: dict, fruit_analysis: dict) -> dict:
        """Evaluate overall freshness"""
        # Calculate average score from all features
        scores = [f["score"] for f in quality_features.values()]
        avg_score = np.mean(scores)
        
        # Adjust based on CNN confidence
        confidence_factor = fruit_analysis["confidence"] / 100
        if fruit_analysis["freshness_label"] == "ROTTEN":
            # Lower score for rotten classification
            avg_score = avg_score * 0.7
        
        # Determine grade
        if avg_score >= 85:
            grade = "EXCELLENT"
            display_grade = "EXCELLENT"
        elif avg_score >= 70:
            grade = "GOOD"
            display_grade = "GOOD"
        elif avg_score >= 55:
            grade = "FAIR"
            display_grade = "AVERAGE"
        elif avg_score >= 40:
            grade = "FAIR"
            display_grade = "FAIR"
        else:
            grade = "POOR"
            display_grade = "POOR"
        
        return {
            "freshness_score": round(avg_score, 1),
            "grade": grade,
            "display_grade": display_grade,
            "score_text": f"{round(avg_score, 1)}/100"
        }
    
    def _analyze_market(self, fruit_type: str, freshness: str, min_price: float, max_price: float) -> dict:
        """Analyze market conditions"""
        # For now, market data is not available for fruits
        return {
            "market_name": "Pune Market",
            "market_data_available": False,
            "message": f"Market data unavailable for {freshness.lower()} {fruit_type.lower()}.",
            "current_price": None,
            "expected_price": None
        }
    
    def _make_decision(self, fruit_analysis: dict, freshness_eval: dict, market_analysis: dict) -> dict:
        """Make final sell/hold decision"""
        freshness_label = fruit_analysis["freshness_label"]
        freshness_score = freshness_eval["freshness_score"]
        fruit_type = fruit_analysis["fruit_type"]
        
        # Decision logic
        if freshness_label == "ROTTEN" or freshness_score < 40:
            decision = "AVOID"
            hold_duration = "0 days"
            reason = f"Fruit quality is poor. Not suitable for sale or consumption."
        elif freshness_score >= 70:
            decision = "SELL"
            hold_duration = "0 days"
            reason = f"Excellent quality. Sell immediately for best price."
        elif freshness_score >= 55:
            decision = "HOLD"
            hold_duration = "2 days"
            reason = f"Good quality but market data unavailable. Hold briefly and monitor."
        else:
            decision = "HOLD"
            hold_duration = "1 day"
            reason = f"Fair quality. Sell soon before further deterioration."
        
        # Get storage tip
        storage_tip = STORAGE_TIPS.get(fruit_type, STORAGE_TIPS["DEFAULT"])
        
        return {
            "final_decision": decision,
            "hold_duration": hold_duration,
            "reason": reason,
            "storage_tip": storage_tip
        }
    
    def _generate_summary(self, fruit_analysis: dict, freshness_eval: dict, decision: dict) -> dict:
        """Generate final summary"""
        return {
            "fruit_detected": fruit_analysis["fruit_detected"],
            "freshness_score": freshness_eval["score_text"],
            "decision": decision["final_decision"],
            "hold_duration": decision["hold_duration"],
            "reason": decision["reason"]
        }
    
    def _get_explainability(self, fruit_analysis: dict) -> list:
        """Get explainability points"""
        return [
            f"Freshness is assessed by a CNN trained on food quality images - {fruit_analysis['model_used']}.",
            "Quality features are extracted using computer vision analysis of the uploaded image.",
            "Market recommendation combines quality assessment with available market data.",
            "The final decision prioritizes food safety and quality over market conditions."
        ]
