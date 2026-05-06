"""
Smart decision engine — combines CNN freshness + ML price prediction
into a single actionable recommendation.

Decision rules:
  Rotten  → "DO NOT SELL"  (regardless of market signal)
  Fresh   → use ML recommendation ("SELL" or "HOLD")
"""

import time

from logger import get_logger
import predict as price_predictor
import predict_image as image_predictor

log = get_logger(__name__)

# ── Reason templates ──────────────────────────────────────────────────────────
_ROTTEN_REASON = (
    "Crop quality is poor (Rotten). Selling is not advisable regardless of "
    "market conditions — it risks rejection, price penalties, or reputational damage."
)

_FRESH_SELL_REASON = (
    "Crop is Fresh and market conditions are favorable. "
    "The ML model signals strong demand — this is a good time to sell."
)

_FRESH_HOLD_REASON = (
    "Crop is Fresh but current market conditions suggest waiting. "
    "Holding preserves quality while monitoring for a better price window."
)


def _build_reason(freshness: str, ml_recommendation: str, market_insight: str) -> str:
    if freshness == "Rotten":
        return _ROTTEN_REASON
    if ml_recommendation == "SELL":
        return f"{_FRESH_SELL_REASON} {market_insight}"
    return f"{_FRESH_HOLD_REASON} {market_insight}"


def decide(
    image_bytes: bytes,
    min_price: float,
    max_price: float,
    model_type: str = "best",
) -> dict:
    """
    Run both models and combine results.

    Returns:
        freshness, freshness_confidence, recommendation,
        market_insight, price_range_analysis,
        ml_model_used, final_decision_reason, latency_ms
    """
    t0 = time.perf_counter()

    # ── Step 1: CNN freshness ─────────────────────────────────────────────────
    image_result = image_predictor.predict_image(image_bytes)
    freshness: str = image_result["freshness"]
    freshness_confidence: float = image_result["confidence"]

    # ── Step 2: ML price prediction ───────────────────────────────────────────
    price_result = price_predictor.predict(min_price, max_price, model_type=model_type)
    ml_recommendation: str = price_result["recommendation"]
    market_insight: str = price_result["market_insight"]
    price_range_analysis: str = price_result["price_range_analysis"]
    ml_model_used: str = price_result["model_used"]

    # ── Step 3: Combine ───────────────────────────────────────────────────────
    final_recommendation = "DO NOT SELL" if freshness == "Rotten" else ml_recommendation
    final_reason = _build_reason(freshness, ml_recommendation, market_insight)

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    log.info(
        "Smart decision complete",
        extra={
            "freshness": freshness,
            "freshness_confidence": freshness_confidence,
            "ml_recommendation": ml_recommendation,
            "final_recommendation": final_recommendation,
            "ml_model": ml_model_used,
            "latency_ms": latency_ms,
        },
    )

    return {
        "freshness": freshness,
        "confidence": freshness_confidence,
        "recommendation": final_recommendation,
        "market_insight": market_insight,
        "price_range_analysis": price_range_analysis,
        "ml_model_used": ml_model_used,
        "final_decision_reason": final_reason,
        "latency_ms": latency_ms,
    }
