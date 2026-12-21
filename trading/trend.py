"""Shared trend rule and optional paper BUY guard."""
import numpy as np
import pandas as pd

BAR = pd.Timedelta(hours=4)
HISTORY = 342  # 300 four-hour closes, plus a week for the earlier average


def entry_allowed(bars, decision):
    """Use HISTORY consecutive closed 4h bars, ending at or before decision (UTC)."""
    eligible = bars.loc[bars.index + BAR <= decision].tail(HISTORY)
    if len(eligible) != HISTORY or eligible.index[-1] + BAR != decision:
        raise ValueError("Missing or stale decision history")
    if not eligible.index.equals(pd.date_range(end=decision - BAR, periods=HISTORY, freq=BAR)):
        raise ValueError("Gap in decision history")
    if not np.isfinite(eligible.close).all() or (eligible.close <= 0).any():
        raise ValueError("Invalid prices")
    current = eligible.close.iloc[-300:].mean()
    previous = eligible.close.iloc[:300].mean()
    return bool(eligible.close.iloc[-1] > current > previous)


def check_buy(bars, probabilities, now):
    """Return the decision boundary and any reason for blocking a new purchase."""
    decision = pd.Timestamp(now).floor("4h")
    if probabilities is None:
        return decision, "missing ML forecast"
    if not (probabilities["up"] > probabilities["down"] and
            probabilities["up"] > probabilities["sideways"]):
        return decision, "ML forecast is not clearly up"
    try:
        passed = entry_allowed(bars.set_index("time"), decision)
    except ValueError as exc:
        return decision, str(exc)
    return decision, None if passed else "close must exceed a rising 50-day average"
