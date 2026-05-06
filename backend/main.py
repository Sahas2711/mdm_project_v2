import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import settings
from logger import get_logger
from services.model_registry import registry
from services.preprocessing import PreprocessingService
from services.crop_predictor import CropPredictorService
from services.image_predictor import ImagePredictorService
from services.cluster_predictor import ClusterPredictorService
from services.smart_decision import SmartDecisionService
from services.fruit_quality_analyzer import FruitQualityAnalyzer

log = get_logger(__name__)

# Global service instances
preprocessing_service = None
crop_predictor_service = None
image_predictor_service = None
cluster_predictor_service = None
smart_decision_service = None
fruit_quality_analyzer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global preprocessing_service, crop_predictor_service, image_predictor_service
    global cluster_predictor_service, smart_decision_service, fruit_quality_analyzer
    
    log.info("Starting up — loading ML artifacts")
    registry.load_all()
    
    # Initialize services
    preprocessing_service = PreprocessingService(registry)
    crop_predictor_service = CropPredictorService(registry, preprocessing_service)
    image_predictor_service = ImagePredictorService(registry, preprocessing_service)
    cluster_predictor_service = ClusterPredictorService(registry, preprocessing_service)
    smart_decision_service = SmartDecisionService(
        crop_predictor_service, image_predictor_service, cluster_predictor_service
    )
    fruit_quality_analyzer = FruitQualityAnalyzer(registry, preprocessing_service)
    
    log.info("Startup complete")
    yield
    log.info("Shutting down")


app = FastAPI(
    title="Crop Price Prediction API",
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    t0 = time.perf_counter()

    log.info(
        "Request started",
        extra={"request_id": request_id, "method": request.method, "path": request.url.path},
    )

    response = await call_next(request)
    elapsed = round((time.perf_counter() - t0) * 1000, 2)

    log.info(
        "Request finished",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "duration_ms": elapsed,
        },
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time-Ms"] = str(elapsed)
    return response


# ── Pydantic Models ───────────────────────────────────────────────────────────
class CropPriceRequest(BaseModel):
    min_price: float
    max_price: float
    state: Optional[str] = None
    district: Optional[str] = None
    market: Optional[str] = None
    commodity: Optional[str] = None
    variety: Optional[str] = None
    grade: Optional[str] = None
    arrival_date: Optional[str] = None

class ClusterRequest(BaseModel):
    min_price: float
    max_price: float

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Return health status and all model loading states"""
    all_meta = registry.all_metadata()
    models = []
    
    for key, meta in all_meta.items():
        models.append({
            "name": key,
            "loaded": meta.get("loaded", False),
            "filename": meta.get("filename", "unknown"),
            "version": meta.get("version", "unknown"),
            "type": meta.get("type", "unknown"),
            "error": meta.get("error") if not meta.get("loaded") else None
        })
    
    loaded_count = sum(1 for m in models if m["loaded"])
    
    return {
        "status": "ok",
        "app_version": settings.app_version,
        "models_loaded": loaded_count,
        "models_total": len(models),
        "models": models
    }


@app.get("/debug/fruit-model")
def debug_fruit_model():
    """Debug endpoint for fruit classifier model"""
    model = registry.get("fruit_classifier")
    metadata = registry.get_metadata("fruit_classifier")
    
    if not model:
        return {
            "loaded": False,
            "error": metadata.get("error", "Model not found"),
            "metadata": metadata
        }
    
    # Fallback class mapping
    class_names = [
        "Apple", "Banana", "Orange", "Mango", "Grape",
        "Strawberry", "Pineapple", "Watermelon", "Papaya", "Pomegranate",
        "Guava", "Kiwi", "Peach", "Pear", "Cherry",
        "Lemon", "Avocado", "Coconut", "Dragon Fruit", "Lychee"
    ]
    
    if hasattr(model, 'class_names'):
        class_names = model.class_names
    
    return {
        "loaded": True,
        "input_shape": str(model.input_shape) if hasattr(model, 'input_shape') else None,
        "output_shape": str(model.output_shape) if hasattr(model, 'output_shape') else None,
        "model_path": metadata.get("path", "unknown"),
        "class_count": len(class_names),
        "class_mapping": class_names,
        "class_mapping_source": "model_attribute" if hasattr(model, 'class_names') else "fallback",
        "preprocessing_mode": "auto_detect_raw_or_normalized",
        "target_size": "224x224",
        "metadata": metadata
    }


@app.get("/model-metadata")
def model_metadata():
    """Return model metadata including label encoder options for frontend"""
    label_classes = preprocessing_service.get_label_encoder_classes()
    feature_columns = preprocessing_service.get_feature_columns()
    
    return {
        "feature_columns": feature_columns,
        "label_encoders": label_classes,
        "available_models": list(registry.all_metadata().keys())
    }


@app.post("/predict")
def predict(payload: CropPriceRequest):
    """Legacy endpoint - predict crop price using default model"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        result = crop_predictor_service.predict_crop_price(input_data)
        return result
    except ValueError as exc:
        log.warning("Validation error", extra={"detail": str(exc)})
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        log.error("Runtime error", extra={"detail": str(exc)})
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("Unexpected prediction error")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/predict/crop-price")
def predict_crop_price(payload: CropPriceRequest):
    """Predict crop price with full categorical encoding support"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        
        # Encode categorical fields if provided
        if payload.state:
            input_data["state_encoded"] = preprocessing_service.encode_categorical("state", payload.state)
        if payload.district:
            input_data["district_encoded"] = preprocessing_service.encode_categorical("district", payload.district)
        if payload.market:
            input_data["market_encoded"] = preprocessing_service.encode_categorical("market", payload.market)
        if payload.commodity:
            input_data["commodity_encoded"] = preprocessing_service.encode_categorical("commodity", payload.commodity)
        if payload.variety:
            input_data["variety_encoded"] = preprocessing_service.encode_categorical("variety", payload.variety)
        if payload.grade:
            input_data["grade_encoded"] = preprocessing_service.encode_categorical("grade", payload.grade)
        if payload.arrival_date:
            input_data["arrival_date_encoded"] = preprocessing_service.encode_categorical("arrival_date", payload.arrival_date)
        
        result = crop_predictor_service.predict_crop_price(input_data)
        return result
    except Exception as exc:
        log.exception("Crop price prediction error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/ann")
def predict_ann(payload: CropPriceRequest):
    """Predict using ANN model"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        result = crop_predictor_service.predict_ann(input_data)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("ANN prediction error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/dnn")
def predict_dnn(payload: CropPriceRequest):
    """Predict using DNN model"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        result = crop_predictor_service.predict_dnn(input_data)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("DNN prediction error")
        raise HTTPException(status_code=500, detail=str(exc))


ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


@app.post("/predict-image")
async def predict_image(file: UploadFile = File(..., description="Food image (JPEG/PNG/WEBP/BMP)")):
    """Predict fruit freshness from image"""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        result = image_predictor_service.predict_fruit_freshness(image_bytes)
        return result
    except RuntimeError as exc:
        log.error("CNN model unavailable", extra={"detail": str(exc)})
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("Unexpected image prediction error")
        raise HTTPException(status_code=500, detail="Image prediction failed.")


@app.post("/predict/fruit")
async def predict_fruit(file: UploadFile = File(...)):
    """Alias for /predict-image"""
    return await predict_image(file)


@app.post("/cluster")
def cluster(payload: ClusterRequest):
    """Predict cluster using K-means"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        result = cluster_predictor_service.predict_cluster(input_data)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        log.exception("Clustering error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/smart-decision")
async def smart_decision(
    file: UploadFile = File(..., description="Fruit image (JPEG/PNG/WEBP/BMP)"),
    min_price: Optional[float] = Query(None, gt=0, description="Minimum market price (INR)"),
    max_price: Optional[float] = Query(None, gt=0, description="Maximum market price (INR)"),
):
    """Comprehensive fruit quality analysis and market decision"""
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    image_bytes = await file.read()

    if len(image_bytes) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    if min_price and max_price and min_price > max_price:
        raise HTTPException(status_code=422, detail="min_price must be <= max_price.")

    try:
        result = fruit_quality_analyzer.analyze_fruit(image_bytes, min_price, max_price)
        result["uploaded_image_name"] = file.filename
        return result
    except ValueError as exc:
        # Only reject if it's a document/non-fruit image
        if "looks like a document" in str(exc):
            log.warning(f"Document/non-fruit image uploaded: {exc}")
            return {
                "success": False,
                "error_type": "invalid_image",
                "message": str(exc)
            }
        # For other ValueError (shouldn't happen now), log and return error
        log.warning("Smart decision validation error", extra={"detail": str(exc)})
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        # Model not loaded
        log.error("Smart decision runtime error", extra={"detail": str(exc)})
        return {
            "success": False,
            "error_type": "model_not_loaded",
            "message": str(exc)
        }
    except Exception as exc:
        log.exception("Unexpected smart decision error")
        raise HTTPException(status_code=500, detail="Smart decision failed.")


@app.post("/compare-models")
def compare_models(payload: CropPriceRequest):
    """Compare all available crop price models on same input"""
    try:
        input_data = {"min_price": payload.min_price, "max_price": payload.max_price}
        results = crop_predictor_service.compare_models(input_data)
        return {"models": results}
    except Exception as exc:
        log.exception("Model comparison error")
        raise HTTPException(status_code=500, detail=str(exc))
