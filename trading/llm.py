"""The two LLM steps: news sentiment and recommendation. Output is validated in code."""
import json
import math
import os
import re
import time

from config import EVENTS, MAX_PCT_PER_TRADE, MODEL

SENTIMENT_SYSTEM = """You are a crypto news analyst. You get recent headlines about one coin.
Reply with ONLY this JSON: {"sentiment": "positive|neutral|negative", "summary": "one short sentence"}
If there are no headlines, answer neutral."""

TRADER_SYSTEM = """You are an experienced crypto swing trader and analyst.
You receive, for one coin: recent price data, technical indicators
(moving averages, RSI, % change) and a news sentiment summary.

Your job: decide BUY, SELL or HOLD for the next 1-7 days.
Rules:
- Use ONLY the data given. Do not use outside knowledge of past prices.
- If the signals conflict or are weak, choose HOLD.
- Never suggest leverage. Position size is at most 10% of balance.
- Be honest about uncertainty.

Reply with ONLY this JSON, no other text:
{"coin": "...", "action": "BUY|SELL|HOLD", "size_pct": 0-10,
 "confidence": 0-100, "stop_loss_pct": number,
 "reasons": ["short reason 1", "short reason 2", "short reason 3"]}"""

# Same trader, but it also sees the ML predictions and the current position.
TRADER_SYSTEM_ML = TRADER_SYSTEM.replace("""(moving averages, RSI, % change) and a news sentiment summary.
""", """(moving averages, RSI, % change), a news sentiment summary, the current position,
and, when available, predictions from three machine-learning models.
""").replace("""- Never suggest leverage.""", """- ml_prediction gives each model's probability that the price moves more than +1% (up),
  less than -1% (down) or in between (sideways) over the next 24 hours. The models are weak:
  about 40% accuracy on past data, where guessing gives 33%. Treat them as one signal among others.
- portfolio shows if the coin is held, its share of the balance, its profit or loss, and the cash left.
- SELL only makes sense if the coin is held. SELL closes the whole position.
- Never suggest leverage.""")

# With EVENTS = "cpi", both prompts talk about the inflation report instead of the news.
CPI_RULE = """- us_cpi is the latest US inflation report, compared with what economists expected. Hotter than expected
  is often bad for crypto, and cooler is often good. It matters most in the first days after the release,
  so an old report, or one that came in as expected, is a weak signal.
- If the signals conflict"""


def for_cpi(system):
    return system.replace("a news sentiment summary", "the latest US CPI inflation report").replace("- If the signals conflict", CPI_RULE)


if EVENTS == "cpi":
    TRADER_SYSTEM, TRADER_SYSTEM_ML = for_cpi(TRADER_SYSTEM), for_cpi(TRADER_SYSTEM_ML)

_client = None


class LLMError(RuntimeError):
    """The LLM could not be reached (this is not a bad answer, it is no answer)."""


def require_key():
    for start, name, file in (("groq:", "GROQ_API_KEY", ".groq_env"), ("openai:", "OPENAI_API_KEY", ".env_openai")):
        if MODEL.startswith(start) and not os.environ.get(name):
            raise SystemExit(f"{name} is not set. Run: source {file}")


def reply(system, prompt, temperature=0.2, tries=4):
    global _client
    if _client is None:
        import aisuite
        _client = aisuite.Client({"ollama": {"timeout": 180}} if MODEL.startswith("ollama:") else {})
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    options = {} if MODEL.startswith("openai:gpt-6") else {"temperature": temperature}      # GPT-6 only accepts its default
    for attempt in range(tries):
        try:
            r = _client.chat.completions.create(model=MODEL, messages=messages, **options)
            return r.choices[0].message.content or ""
        except Exception as e:
            text = f"{type(e).__name__}: {e}"
            if "401" in text or "invalid_api_key" in text or "per day" in text or attempt == tries - 1:
                raise LLMError(text[:300]) from e
            wait = 10 * 2 ** attempt
            print(f"  LLM call failed ({type(e).__name__}), retrying in {wait}s")
            time.sleep(wait)


def extract_json(text):
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def news_sentiment(coin, headlines):
    if not headlines:
        return {"sentiment": "neutral", "summary": "No recent headlines found."}
    data = extract_json(reply(SENTIMENT_SYSTEM, f"Coin: {coin}\nHeadlines:\n- " + "\n- ".join(headlines)))
    if not data or data.get("sentiment") not in ("positive", "neutral", "negative"):
        return {"sentiment": "neutral", "summary": "Could not parse sentiment."}
    return {"sentiment": data["sentiment"], "summary": str(data.get("summary", ""))}


def fallback(coin, why):
    return {"coin": coin, "action": "HOLD", "size_pct": 0.0, "confidence": 0.0,
            "stop_loss_pct": 0.0, "reasons": [f"fallback: {why}"], "valid": False}


def validate(coin, raw):
    """Turn raw LLM text into a safe recommendation. Anything invalid becomes HOLD."""
    rec = extract_json(raw)
    if not rec or rec.get("action") not in ("BUY", "SELL", "HOLD"):
        return fallback(coin, "invalid LLM output")
    try:
        nums = {k: float(rec.get(k) or 0) for k in ("size_pct", "confidence", "stop_loss_pct")}
    except (TypeError, ValueError):
        return fallback(coin, "a number field was not a number")
    # json.loads accepts NaN, and "NaN < 60" is False, so NaN would pass the confidence rule.
    if not all(math.isfinite(v) for v in nums.values()):
        return fallback(coin, "a number field was not finite")
    reasons = rec.get("reasons")
    return {"coin": coin, "action": rec["action"],
            "size_pct": max(0.0, min(nums["size_pct"], MAX_PCT_PER_TRADE)),
            "confidence": max(0.0, min(nums["confidence"], 100.0)),
            "stop_loss_pct": nums["stop_loss_pct"],
            "reasons": [str(r) for r in reasons] if isinstance(reasons, list) else [],
            "valid": True}


def trader_prompt(coin, ind, event, ml=None, portfolio=None):
    """event: the CPI block, or the news sentiment when EVENTS is "news"."""
    data = {"coin": coin, "indicators": ind, "us_cpi" if EVENTS == "cpi" else "news": event or "not available"}
    if portfolio is not None:
        data |= {"ml_prediction": ml or "not available for this coin", "portfolio": portfolio}
    return json.dumps(data)


def recommend(coin, ind, sent, ml=None, portfolio=None):
    """With a portfolio, use the ML version of the prompt."""
    system = TRADER_SYSTEM if portfolio is None else TRADER_SYSTEM_ML
    raw = reply(system, trader_prompt(coin, ind, sent, ml, portfolio))
    return validate(coin, raw), raw
