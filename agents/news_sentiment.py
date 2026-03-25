"""
News & Sentiment Agent
──────────────────────
Sources:
  1. CryptoCompare News API (free)
  2. Alternative.me Fear & Greed Index (free)

Classifies: Bullish / Bearish / Neutral
Detects major market-moving events.
"""
import asyncio
import time
import re
from typing import Optional

import aiohttp

from agents.base_agent import BaseAgent
from config import config


BULLISH_KEYWORDS = [
    "bullish", "surge", "rally", "breakout", "pump", "adoption", "etf approved",
    "institutional", "buy", "all-time high", "ath", "moon", "upgrade", "partnership",
    "launch", "milestone", "record", "growth", "positive", "gain",
]
BEARISH_KEYWORDS = [
    "bearish", "crash", "drop", "dump", "ban", "hack", "exploit", "regulatory",
    "sec", "lawsuit", "fine", "fraud", "collapse", "fear", "sell", "decline",
    "negative", "loss", "warning", "restrict", "concern",
]
HIGH_IMPACT_KEYWORDS = [
    "federal reserve", "fed", "interest rate", "cpi", "inflation", "sec", "etf",
    "blackrock", "grayscale", "halving", "fud", "hack", "exchange down",
]


def _score_headline(text: str) -> float:
    """
    Score a single headline: +1 per bullish keyword, -1 per bearish.
    Returns normalized score in [-1, 1].
    """
    text_lower = text.lower()
    bull = sum(1 for kw in BULLISH_KEYWORDS if kw in text_lower)
    bear = sum(1 for kw in BEARISH_KEYWORDS if kw in text_lower)
    total = bull + bear
    if total == 0:
        return 0.0
    return round((bull - bear) / total, 3)


def _classify_score(score: float) -> str:
    if score > 0.2:
        return "bullish"
    if score < -0.2:
        return "bearish"
    return "neutral"


async def _fetch_cryptocompare_news(session: aiohttp.ClientSession) -> list:
    url = "https://min-api.cryptocompare.com/data/v2/news/"
    params = {
        "lang": "EN",
        "categories": "BTC",
        "lTs": 0,
    }
    if config.CRYPTOCOMPARE_API_KEY:
        params["api_key"] = config.CRYPTOCOMPARE_API_KEY

    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                return []
            data = await resp.json()
            articles = data.get("Data", [])[:20]
            return [
                {
                    "title": a.get("title", ""),
                    "source": a.get("source", ""),
                    "published": a.get("published_on", 0),
                    "url": a.get("url", ""),
                }
                for a in articles
            ]
    except Exception:
        return []


async def _fetch_fear_greed(session: aiohttp.ClientSession) -> dict:
    url = "https://api.alternative.me/fng/?limit=1"
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=8)) as resp:
            if resp.status != 200:
                return {"value": 50, "classification": "Neutral"}
            data = await resp.json()
            entry = data.get("data", [{}])[0]
            return {
                "value": int(entry.get("value", 50)),
                "classification": entry.get("value_classification", "Neutral"),
            }
    except Exception:
        return {"value": 50, "classification": "Neutral"}


class NewsSentimentAgent(BaseAgent):
    def __init__(self, store):
        super().__init__("sentiment", run_interval_sec=config.NEWS_FETCH_INTERVAL_SEC)
        self.store = store
        self._last_result: Optional[dict] = None
        self._last_fetch_ts: float = 0.0

    async def analyze(self) -> dict:
        # Return cached result if still fresh (avoid hammering APIs)
        now = time.time()
        if self._last_result and (now - self._last_fetch_ts) < config.NEWS_FETCH_INTERVAL_SEC * 0.8:
            return self._last_result

        async with aiohttp.ClientSession() as session:
            articles, fear_greed = await asyncio.gather(
                _fetch_cryptocompare_news(session),
                _fetch_fear_greed(session),
            )

        # Score each article
        scored = []
        for a in articles:
            score = _score_headline(a["title"])
            scored.append({**a, "sentiment_score": score, "sentiment": _classify_score(score)})

        if scored:
            avg_score = sum(s["sentiment_score"] for s in scored) / len(scored)
        else:
            avg_score = 0.0

        overall_sentiment = _classify_score(avg_score)

        # Fear & Greed interpretation
        fg_value = fear_greed["value"]
        if fg_value >= 75:
            fg_sentiment = "extreme_greed_caution"
        elif fg_value >= 55:
            fg_sentiment = "greed_bullish_bias"
        elif fg_value >= 45:
            fg_sentiment = "neutral"
        elif fg_value >= 25:
            fg_sentiment = "fear_watch_for_bounce"
        else:
            fg_sentiment = "extreme_fear_potential_bottom"

        # High-impact event detection
        high_impact = any(
            any(kw in a["title"].lower() for kw in HIGH_IMPACT_KEYWORDS)
            for a in articles[:10]
        )

        # Confidence: more articles + strong score = higher confidence
        confidence = min(0.9, 0.4 + abs(avg_score) * 0.5 + (0.1 if len(scored) > 10 else 0))

        result = {
            "overall_sentiment": overall_sentiment,
            "avg_score": round(avg_score, 4),
            "fear_greed_index": fear_greed,
            "fear_greed_sentiment": fg_sentiment,
            "high_impact_event_detected": high_impact,
            "articles_analyzed": len(scored),
            "top_headlines": [
                {"title": s["title"], "sentiment": s["sentiment"]}
                for s in scored[:5]
            ],
            "confidence": round(confidence, 3),
            "intent": self._intent(overall_sentiment, fg_sentiment, high_impact),
        }

        self._last_result = result
        self._last_fetch_ts = now
        return result

    def _intent(self, sentiment, fg_sentiment, high_impact) -> str:
        if high_impact:
            return f"high_impact_event_detected_sentiment_{sentiment}"
        if fg_sentiment == "extreme_fear_potential_bottom":
            return "extreme_fear_contrarian_long_watch"
        if fg_sentiment == "extreme_greed_caution":
            return "extreme_greed_reduce_exposure"
        return f"sentiment_{sentiment}"
