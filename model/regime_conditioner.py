"""Regime-based post-processor for Kronos predictions.

Adjusts Kronos prediction confidence based on external market context
WITHOUT adding traditional indicators to the model itself. Kronos's
value is that it works on raw OHLCV — this post-processor is a bridge
until proper conditioning is fine-tuned into the transformer.

Conditioning vector (applied post-prediction):
- VIX level: bucketed (< 15, 15-25, 25-35, > 35)
- Market regime: UPTREND/DOWNTREND/SIDEWAYS from SMA50/SMA200
- Day of week: Monday/Friday effects on momentum

Usage:
    predictor = KronosPredictor(model, tokenizer)
    raw_preds = predictor.predict(df, ...)
    adjusted = adjust_prediction_confidence(raw_preds, vix=22, regime="uptrend")
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class VIXBucket(StrEnum):
    LOW = "low"  # < 15
    NORMAL = "normal"  # 15-25
    ELEVATED = "elevated"  # 25-35
    EXTREME = "extreme"  # > 35


class SimpleRegime(StrEnum):
    UPTREND = "uptrend"  # SMA50 > SMA200
    DOWNTREND = "downtrend"  # SMA50 < SMA200
    SIDEWAYS = "sideways"  # Within 1% band


@dataclass
class ConditioningContext:
    """External conditioning context for Kronos predictions."""

    vix: float | None = None
    regime: SimpleRegime = SimpleRegime.SIDEWAYS
    day_of_week: int = 2  # 0=Mon, 4=Fri, default=Wed (neutral)

    @property
    def vix_bucket(self) -> VIXBucket:
        if self.vix is None:
            return VIXBucket.NORMAL
        if self.vix < 15:
            return VIXBucket.LOW
        if self.vix < 25:
            return VIXBucket.NORMAL
        if self.vix < 35:
            return VIXBucket.ELEVATED
        return VIXBucket.EXTREME


@dataclass
class AdjustedPrediction:
    """Kronos prediction with regime-adjusted confidence."""

    direction: str  # "UP", "DOWN", "NEUTRAL"
    raw_confidence: float  # Original Kronos confidence
    adjusted_confidence: float  # After regime adjustment
    adjustment_factor: float  # Multiplier applied
    adjustment_reason: str  # Why adjusted
    context: ConditioningContext


def classify_prediction_direction(
    predicted_close: float,
    current_close: float,
    threshold_pct: float = 0.1,
) -> tuple[str, float]:
    """Classify Kronos prediction into direction + confidence.

    Args:
        predicted_close: Kronos predicted close price.
        current_close: Current actual close price.
        threshold_pct: Minimum % move to count as directional.

    Returns:
        (direction, confidence) where confidence is 0-1.
    """
    if current_close <= 0:
        return "NEUTRAL", 0.0

    pct_change = (predicted_close - current_close) / current_close * 100

    if abs(pct_change) < threshold_pct:
        return "NEUTRAL", 0.3

    direction = "UP" if pct_change > 0 else "DOWN"
    # Confidence scales with magnitude, capped at 1.0
    confidence = min(1.0, abs(pct_change) / 5.0)  # 5% move = max confidence
    return direction, round(confidence, 3)


def adjust_prediction_confidence(
    direction: str,
    confidence: float,
    context: ConditioningContext,
) -> AdjustedPrediction:
    """Apply regime-based confidence adjustment to Kronos prediction.

    Rules (heuristic bridge until proper model conditioning):
    1. Kronos predicts UP but regime is STRONG_DOWNTREND → reduce 40%
    2. Kronos predicts DOWN but regime is STRONG_UPTREND → reduce 40%
    3. VIX EXTREME → reduce all predictions 30% (high uncertainty)
    4. VIX LOW + directional prediction → boost 10% (low vol = trend continues)
    5. Monday/Friday effects: Monday reversal bias (-10%), Friday continuation (+5%)
    """
    factor = 1.0
    reasons: list[str] = []

    # 1. Regime contradiction penalty
    if direction == "UP" and context.regime == SimpleRegime.DOWNTREND:
        factor *= 0.60
        reasons.append("UP prediction in downtrend (-40%)")
    elif direction == "DOWN" and context.regime == SimpleRegime.UPTREND:
        factor *= 0.60
        reasons.append("DOWN prediction in uptrend (-40%)")
    elif direction == "UP" and context.regime == SimpleRegime.UPTREND:
        factor *= 1.10
        reasons.append("UP prediction aligned with uptrend (+10%)")
    elif direction == "DOWN" and context.regime == SimpleRegime.DOWNTREND:
        factor *= 1.10
        reasons.append("DOWN prediction aligned with downtrend (+10%)")

    # 2. VIX adjustment
    vix_bucket = context.vix_bucket
    if vix_bucket == VIXBucket.EXTREME:
        factor *= 0.70
        reasons.append(f"Extreme VIX ({context.vix:.0f}) — high uncertainty (-30%)")
    elif vix_bucket == VIXBucket.LOW and direction != "NEUTRAL":
        factor *= 1.10
        reasons.append("Low VIX — trend continuation bias (+10%)")

    # 3. Day-of-week micro-effects
    if context.day_of_week == 0:  # Monday
        factor *= 0.90
        reasons.append("Monday reversal bias (-10%)")
    elif context.day_of_week == 4:  # Friday
        factor *= 1.05
        reasons.append("Friday continuation (+5%)")

    adjusted = round(min(1.0, max(0.0, confidence * factor)), 3)

    return AdjustedPrediction(
        direction=direction,
        raw_confidence=confidence,
        adjusted_confidence=adjusted,
        adjustment_factor=round(factor, 3),
        adjustment_reason="; ".join(reasons) if reasons else "No adjustment",
        context=context,
    )


def detect_simple_regime(
    closes: list[float],
    sma_fast: int = 50,
    sma_slow: int = 200,
) -> SimpleRegime:
    """Detect market regime from close prices using SMA cross.

    This is a simplified version for post-processing only.
    NOT added as a feature to Kronos — that would violate its
    'raw OHLCV only' design principle.
    """
    if len(closes) < sma_slow:
        return SimpleRegime.SIDEWAYS

    fast = sum(closes[-sma_fast:]) / sma_fast
    slow = sum(closes[-sma_slow:]) / sma_slow

    spread_pct = (fast - slow) / slow * 100 if slow > 0 else 0

    if spread_pct > 1.0:
        return SimpleRegime.UPTREND
    if spread_pct < -1.0:
        return SimpleRegime.DOWNTREND
    return SimpleRegime.SIDEWAYS
