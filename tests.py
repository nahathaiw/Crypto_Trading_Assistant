"""Offline tests: no network, no API key. Run: python tests.py"""
import json
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
import cpi
from trading import journal
from trading import llm
import monitor
import news
import outcomes
import run_cycle
from trading.ml.features import build_features, hourly, make_labels, split_mask
from config import FEE, SLIPPAGE, START_CASH
from trading.ledger import PaperLedger, locked
from trading.market import headlines_for, indicators, rsi


def no_llm(*_, **__):
    raise AssertionError("a test tried to call the real LLM")


llm.reply = no_llm      # tests must never cost money
P = {"BTC": 100.0, "ETH": 10.0, "SOL": 1.0}


def rec(**kw):
    return {"coin": "BTC", "action": "BUY", "size_pct": 10, "confidence": 80, **kw}


def raw(**kw):
    return json.dumps({"action": "BUY", "size_pct": 5, "confidence": 80, "stop_loss_pct": 3, "reasons": ["a"], **kw})


def frame(closes):
    t = pd.date_range("2026-01-01", periods=len(closes), freq="4h", tz="UTC")
    return pd.DataFrame({"time": t, "open": closes, "low": closes, "close": closes}, dtype=None)


def test_indicators():
    i = indicators(frame([float(x) for x in range(1, 101)]))
    assert i["sma20_4h_candles"] == 90.5 and i["sma50_4h_candles"] == 75.5
    assert i["change_24h_pct"] == round((100 / 94 - 1) * 100, 2)


def test_rsi_extremes():
    up = pd.Series([float(x) for x in range(1, 60)])
    assert rsi(up).iloc[-1] == 100 and rsi(up[::-1].reset_index(drop=True)).iloc[-1] == 0


def test_headlines_match_whole_words():
    got = headlines_for("SOL", ["Solana jumps", "New solution launched", "SOL ETF filed"])
    assert got == ["Solana jumps", "SOL ETF filed"]


def test_valid_json_inside_text():
    r = llm.validate("BTC", "Here you go: " + raw())
    assert r["valid"] and r["action"] == "BUY" and r["size_pct"] == 5


def test_invalid_output_becomes_hold():
    for bad in ("", "buy now", "{broken", raw(action="LEVERAGE"), raw(confidence="high")):
        assert llm.validate("BTC", bad)["action"] == "HOLD", bad


def test_nan_becomes_hold():
    assert llm.validate("BTC", raw(confidence=float("nan")))["action"] == "HOLD"


def test_size_is_capped():
    assert llm.validate("BTC", raw(size_pct=100))["size_pct"] == 10


def test_buy_and_sell_fees():
    led = PaperLedger()
    led.execute(rec(), P)
    assert abs(led.cash - 9000) < 1e-9 and abs(led.qty["BTC"] - 1000 * (1 - FEE) / (100 * (1 + SLIPPAGE))) < 1e-9
    led.execute(rec(action="SELL"), P)
    assert led.qty["BTC"] == 0 and abs(led.cash - (9000 + 1000 * (1 - FEE) ** 2 * (1 - SLIPPAGE) / (1 + SLIPPAGE))) < 1e-6
    assert led.win_rate() == 0


def test_risk_rules():
    led = PaperLedger()
    assert led.risk_check(rec(), P)[0]
    for bad in (rec(action="HOLD"), rec(confidence=59), rec(size_pct=0), rec(size_pct=11), rec(action="SELL")):
        assert not led.risk_check(bad, P)[0], bad


def test_daily_limit_resets_next_day():
    led = PaperLedger()
    day1, day2 = (datetime(2026, 1, d, tzinfo=timezone.utc) for d in (1, 2))
    for _ in range(3):
        led.execute(rec(size_pct=5), P, day1)
    eth = rec(coin="ETH")
    assert not led.risk_check(eth, P, day1)[0] and led.risk_check(eth, P, day2)[0]


def test_daily_limit_never_blocks_a_sell():
    led = PaperLedger()
    for _ in range(3):
        led.execute(rec(size_pct=5), P)
    assert not led.risk_check(rec(coin="ETH"), P)[0] and led.risk_check(rec(action="SELL"), P)[0]


def test_limit_per_coin():
    led = PaperLedger()
    led.execute(rec(), P)
    led.execute(rec(size_pct=5), P)
    led.execute(rec(), P)                       # only about 5% of room is left, so this buy is cut
    assert 19.9 < led.exposure("BTC", P) < 20.01
    assert "limit for this coin" in led.risk_check(rec(), P, datetime.now(timezone.utc) + timedelta(days=1))[1]
    assert led.risk_check(rec(coin="ETH"), P, datetime.now(timezone.utc) + timedelta(days=1))[0]


def test_cooldown_after_stop_loss():
    led, t = PaperLedger(), datetime(2026, 1, 1, tzinfo=timezone.utc)
    led.execute(rec(), P, t)
    assert led.stop_loss("BTC", {**P, "BTC": 90.0}, t)
    assert "stop-loss" in led.risk_check(rec(), P, t + timedelta(hours=23))[1]
    assert led.risk_check(rec(), P, t + timedelta(hours=24))[0] and led.risk_check(rec(coin="ETH"), P, t)[0]


def test_ledger_save_and_load():
    with tempfile.TemporaryDirectory() as d:
        led, path = PaperLedger(), Path(d) / "ledger.json"
        led.execute(rec(), P)
        led.save(path, P)
        again = PaperLedger.load(path)
        assert again.cash == led.cash and again.qty == led.qty and again.trades == led.trades and again.cost == led.cost


def test_stop_loss():
    led = PaperLedger()
    assert not led.stop_loss("BTC", P)
    led.execute(rec(), P)
    assert not led.stop_loss("BTC", {**P, "BTC": 96.0}) and led.stop_loss("BTC", {**P, "BTC": 95.0})
    assert led.qty["BTC"] == 0 and led.trades[-1]["why"] == "stop-loss"
    assert led.buys_on(datetime.now(timezone.utc).date()) == 1      # the stop does not use up the daily limit


def test_backtest_stop_loss():
    df = frame([100.0] * 20)
    df.loc[5, "low"] = 80.0
    curve, trades, _, win = backtest.simulate("BTC", df, 0, lambda i, led: rec(action="BUY" if i == 0 else "HOLD"))
    assert trades == 2 and win == 0 and 9940 < curve[-1] < 9950


def test_backtest_trades_at_next_open():
    df = frame([100.0] * 20)
    df.loc[1, ["open", "low"]] = 50.0      # decision at candle 0 must fill here
    curve, trades, _, _ = backtest.simulate("BTC", df, 0, lambda i, led: rec(action="BUY" if i == 0 else "HOLD"))
    assert trades == 1 and curve[0] == START_CASH
    assert abs(curve[-1] - (9000 + 1000 * (1 - FEE) / (50 * (1 + SLIPPAGE)) * 100)) < 1e-6


def test_backtest_ma_ignores_the_future():
    closes = [100 + (i * 7 % 13) for i in range(80)]
    a = backtest.ma_decider("BTC", frame([float(c) for c in closes]))
    b = backtest.ma_decider("BTC", frame([float(c) for c in closes[:61]] + [9999.0] * 19))
    assert a(60, PaperLedger()) == b(60, PaperLedger())


def test_drawdown():
    assert backtest.max_drawdown([100, 120, 90, 110]) == -25


def hours(n=600):
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, .005, n)))
    t = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    return hourly(pd.DataFrame({"time": t, "open": c, "high": c * 1.002, "low": c * .998, "close": c, "volume": rng.uniform(1, 2, n)}))


def test_features_ignore_the_future():
    a = hours()
    b = a.copy()
    b.iloc[401:] *= 3
    fa, fb = (build_features(d, d, a.shift(3)).iloc[:401] for d in (a, b))
    assert fa.iloc[-1].notna().all() and np.allclose(fa, fb, equal_nan=True)


def test_features_do_not_depend_on_price_level():
    a = hours()
    b = a.copy()
    b[["open", "high", "low", "close"]] *= 1000
    assert np.allclose(build_features(a, a, a.shift(3)).iloc[-1], build_features(b, b, a.shift(3)).iloc[-1])


def test_labels():
    d = hours(60)
    d["close"] = 100.0
    d.iloc[34, d.columns.get_loc("close")] = 102.0
    d.iloc[35, d.columns.get_loc("close")] = 98.0
    y = make_labels(d)
    assert y.iloc[10] == 2 and y.iloc[11] == 0 and y.iloc[12] == 1 and y.iloc[-24:].isna().all()


def test_splits_do_not_overlap():
    i = pd.date_range("2025-06-01", "2026-08-01", freq="h", tz="UTC")
    parts = [i[split_mask(i, n)] for n in ("train", "val", "test")]
    for a, b in zip(parts, parts[1:]):
        assert b.min() - a.max() > pd.Timedelta(hours=24)


class Files:
    """Point the live programs at a temporary folder and fixed prices, so tests never touch the real ledger."""
    def __init__(self, prices):
        self.prices = prices

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger, self.log = Path(self.tmp.name) / "ledger.json", Path(self.tmp.name) / "log.csv"
        new = {"LEDGER_FILE": self.ledger, "LOG_FILE": self.log, "live_prices": lambda: dict(self.prices)}
        self.old = [(m, k, getattr(m, k)) for m in (journal, monitor, run_cycle) for k in new if hasattr(m, k)]
        for m, k, _ in self.old:
            setattr(m, k, new[k])
        return self

    def __exit__(self, *_):
        for m, k, v in self.old:
            setattr(m, k, v)
        self.tmp.cleanup()

    def buy(self, **kw):
        led = PaperLedger.load(self.ledger)
        led.execute(rec(**kw), P)
        led.save(self.ledger, P)


def full_rec(**kw):
    return {**rec(**kw), "stop_loss_pct": 3, "reasons": ["a"], "valid": True}


def test_monitor_sells_and_logs():
    with Files({**P, "BTC": 90.0}) as f:
        assert monitor.check() == "no open positions"
        f.buy()
        assert "sold BTC" in monitor.check() and PaperLedger.load(f.ledger).qty["BTC"] == 0
        row = pd.read_csv(f.log).iloc[-1]
        assert row["mode"] == "monitor" and row["risk_check"] == "stop-loss"


def test_monitor_survives_an_error():
    assert "WARNING" in monitor.safely(lambda: 1 / 0)


def test_stop_loss_runs_before_news_and_ml():
    with Files({**P, "BTC": 90.0}) as f:
        f.buy()
        old, run_cycle.ml_predictions = run_cycle.ml_predictions, lambda: 1 / 0
        try:
            run_cycle.run_cycle("auto")
        except ZeroDivisionError:
            pass
        finally:
            run_cycle.ml_predictions = old
        assert PaperLedger.load(f.ledger).qty["BTC"] == 0


def test_trade_uses_the_price_after_approval():
    with Files({**P, "BTC": 120.0}) as f:       # it was 100 when the LLM answered
        _, decision, price = run_cycle.settle("approval", "BTC", ({}, {}, full_rec(), 0, None), True)
        assert decision == "executed" and price == 120 and PaperLedger.load(f.ledger).trades[-1]["price"] > 120


def test_settle_sees_a_sale_by_the_monitor():
    with Files({**P, "BTC": 90.0}) as f:
        f.buy()
        monitor.check()                         # sells while a person is still thinking about "SELL"
        why, decision, _ = run_cycle.settle("approval", "BTC", ({}, {}, full_rec(action="SELL"), 0, None), True)
        assert decision == "skipped" and why == "nothing to sell" and len(PaperLedger.load(f.ledger).trades) == 2


def test_lock_makes_others_wait():
    with tempfile.TemporaryDirectory() as d:
        path, order = Path(d) / "x.json", []

        def other():
            with locked(path):
                order.append("second")
        with locked(path):
            t = threading.Thread(target=other)
            t.start()
            time.sleep(.1)
            order.append("first")
        t.join(5)
        assert order == ["first", "second"]


def test_headlines_are_saved_once():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "h.csv"
        a, b = ({"source": "x", "title": t, "published": "", "link": ""} for t in ("A, with comma", "B"))
        assert news.save_headlines([a], path) == 1 and news.save_headlines([b, a, b], path) == 1
        assert list(pd.read_csv(path)["title"]) == ["A, with comma", "B"]


def test_confidence_table():
    rows = [("BUY", 65, 2.0), ("BUY", 69, -1.0), ("SELL", 75, -3.0), ("HOLD", 80, 5.0), ("BUY", 65, None)]
    got = outcomes.by_confidence([dict(zip(("action", "confidence", "next_24h_pct"), r)) for r in rows])
    assert got == [{"confidence": "60-69", "answers": 2, "right": 1, "avg_gain_pct": 0.5},
                   {"confidence": "70-79", "answers": 1, "right": 1, "avg_gain_pct": 3.0}]


def test_cpi_is_never_known_early():
    t = cpi.load()
    release = pd.Timestamp("2026-11-10 13:30", tz="UTC")
    before, after = cpi.latest(release - pd.Timedelta(minutes=1), t), cpi.latest(release, t)
    assert before["month"] == "2026-09" and after["month"] == "2026-10" and after["days_since_release"] == 0
    assert before["days_to_next_release"] == 0 and after["days_to_next_release"] == 30
    assert cpi.latest(pd.Timestamp("2020-01-01", tz="UTC"), t) is None


def test_cpi_surprise():
    row = {"cpi_mom": .2, "core_mom": .2, "forecast_cpi_mom": .2, "forecast_core_mom": .2}
    assert cpi.surprise(row) == "as expected"
    assert cpi.surprise({**row, "core_mom": .3}) == "hotter than expected" and cpi.surprise({**row, "cpi_mom": .1}) == "cooler than expected"


def test_position_can_be_sent_to_the_llm():
    led = PaperLedger()
    prices = {c: np.float64(p) for c, p in P.items()}      # the backtest uses NumPy numbers
    led.execute(rec(), prices)
    assert json.loads(json.dumps(led.position("BTC", prices)))["holding"] is True


def test_research_scores_and_limits():
    from trading import research
    assert research.score("BUY", 0, "", 80)["edge_pct"] < 0
    assert research.score("SELL", -3, "", 80)["edge_pct"] > 2.8
    assert research.score("HOLD", 3, "", 80)["edge_pct"] == 0
    ask = lambda *_: '{"action":"BUY","size_pct":90,"confidence":70}'
    args = ("SOL", {}, {}, None, {}, {}, ask)
    assert research.recommend(*args)[0]["size_pct"] == 7
    assert research.recommend(*args, omit="sizing")[0]["size_pct"] == 10


def test_chain_publication_time():
    from trading import research
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "chain.csv"
        path.write_text("coin,available_at,total_transactions\nBTC,2026-01-01T00:00Z,1\n"
                        "ETH,2026-01-01T00:00Z,2\nBTC,2026-01-02T00:00Z,3\nBTC,2026-01-01,4\n")
        rows = research.chain_at("BTC", pd.Timestamp("2026-01-01T12:00Z"), path)
        assert [r["total_transactions"] for r in rows] == [1]


def test_research_backtest_and_cache():
    from unittest.mock import patch
    from trading import research
    bars = pd.DataFrame({"time": pd.date_range("2026-08-01", periods=219, freq="4h", tz="UTC"),
                         "close": np.linspace(99, 101, 219), "low": 99., "open": 100., "volume": 42.})
    reflections = []
    def answer(system, prompt):
        data = json.loads(prompt)
        assert data["coin"] == "SOL"
        if system == research.REFLECT:
            reflections.append(data["history"])
        if system in (research.MARKET, research.REFLECT):
            return '{"summary":"Mixed."}'
        return '{"action":"BUY","size_pct":10,"confidence":80,"reasons":["momentum"]}'

    with tempfile.TemporaryDirectory() as d, patch.object(backtest, "CACHE_FILE", Path(d) / "cache"), \
            patch.object(backtest, "get_candles", return_value=bars), patch.object(backtest, "RANDOM_RUNS", 2), \
            patch.object(backtest, "ML_COINS", []), patch.object(llm, "reply", answer):
        cache = {}
        result = backtest.backtest("SOL", 3, True, cache, None, enhanced=True, ablate=True)
        assert not result["unfinished"]
        assert [len(h) for h in reflections[:2]] == [1, 2]
        assert reflections[0][0]["market_pct"] == round(bars.close.iloc[206] - 100, 3)
        assert "reflection" not in result["decisions"]["Research"][0]["analysts"]
        assert "reflection" not in result["decisions"]["Without reflection"][1]["analysts"]
        assert result["strategies"]["Research"]["regimes"]["sideways"]["days"] == 3
        with patch.object(llm, "reply", no_llm):
            replay = backtest.backtest("SOL", 3, True, cache, None, False, True, True)
            assert replay == result


def test_live_reflection_filters():
    from unittest.mock import patch
    from trading import research
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "log.csv"
        path.write_text("time,coin,action,decision,valid_llm_output,risk_check,price,reasons,confidence\n"
                        "2026-01-01T00:00Z,BTC,BUY,executed,True,ok,100,trend,80\n"
                        "2026-01-01T01:00Z,BTC,SELL,skipped,True,blocked,100,trend,80\n"
                        "2026-01-02T00:00Z,BTC,HOLD,skipped,True,hold,100,trend,80\n")
        bars = pd.DataFrame({"time": [pd.Timestamp("2026-01-01T23:59Z")], "close": [102.]})
        with patch("trading.market.get_candles", return_value=bars) as get:
            history = research.live_history("BTC", pd.Timestamp("2026-01-02T02:00Z"), path)
            assert get.call_count == 1 and history[0]["market_pct"] == 2


def test_separate_targets():
    from experiments.train_separate import labels, threshold
    bars = pd.DataFrame({"close": np.linspace(100., 105., 300)})
    assert labels(bars, "fixed").equals(make_labels(bars))
    assert labels(bars, "tuned").equals(make_labels(bars))
    band = threshold(bars)
    assert band.dropna().between(.005, .03).all()
    assert labels(bars, "volatility").tail(24).isna().all()
    bars.loc[201:, "close"] *= 2
    assert threshold(bars).iloc[200] == band.iloc[200]
    assert labels(bars, "volatility").iloc[200] == 2


def test_separate_ensemble():
    from experiments.evaluate_separate import blend, calibrate
    p = np.array([np.eye(3) * .7 + .1] * 3)
    result = blend(p, **calibrate(p, np.arange(3)))
    assert np.allclose(result.sum(axis=1), 1)
    assert np.array_equal(result.argmax(axis=1), np.arange(3))


def test_separate_replay():
    from experiments.evaluate_separate import paper
    from trading.ml.features import VAL_END
    t = pd.date_range(VAL_END, periods=52, freq="h")
    bars = pd.DataFrame({"open": 100., "low": 100., "close": 100.}, index=t)
    signals = pd.DataFrame([[0, 0, 1], [1, 0, 0]], index=t[[3, 27]])
    result = paper("BTC", bars, signals)
    assert result["days"] == 2 and result["trades"] == 2
    assert result["return_pct"] < 0


def test_monthly_maturity_and_rolling_limit():
    from experiments.walk_forward import training_mask
    at = pd.Timestamp("2025-03-01T00:00Z")
    times = pd.DatetimeIndex([at - pd.DateOffset(months=4), at - pd.DateOffset(months=3),
                              at - pd.Timedelta(hours=26), at - pd.Timedelta(hours=25), at])
    assert training_mask(times, at, 3).tolist() == [False, True, True, False, False]
    assert training_mask(times, at, 0).tolist() == [True, True, True, False, False]


def test_derivative_alignment():
    from experiments.walk_forward import asof
    at = pd.Timestamp("2025-01-01T00:00Z")
    times = pd.date_range(at, periods=6, freq="h")
    raw = pd.DataFrame({"value": [1, 2]}, index=[at, at + pd.Timedelta(hours=3, minutes=1)])
    aligned = asof(raw, times, "2h").value
    assert aligned.iloc[2] == 1 and pd.isna(aligned.iloc[3]) and aligned.iloc[4] == 2


def test_monthly_fit_ignores_future():
    from experiments.walk_forward import fit_month, START, FEATURES
    index = pd.date_range("2024-12-01 03:00", "2025-01-31 23:00", freq="4h", tz="UTC")
    x = pd.DataFrame(np.random.default_rng(12).normal(size=(len(index), len(FEATURES))),
                     index=index, columns=FEATURES)
    x["label"] = np.arange(len(index)) % 3
    task = (("shared", "logistic", FEATURES, 0, True), START, {"BTC": x, "ETH": x})
    before, audit = fit_month(task)
    x.loc[START:, "label"] = 0
    x.loc[index > START + pd.Timedelta(hours=3), FEATURES] = 99
    after, _ = fit_month(task)
    assert all(a["last_label_available"] < START for a in audit)
    np.testing.assert_allclose(before[0].iloc[0, :3].astype(float), after[0].iloc[0, :3].astype(float))


def test_paired_blocks():
    from experiments.walk_checks import paired_interval
    np.testing.assert_allclose(paired_interval(np.zeros(60)), [0, 0])
    np.testing.assert_allclose(paired_interval(np.ones(60)), [100, 100])


def test_trend_filter_inputs():
    from trading.trend import BAR, HISTORY, check_buy
    bars = frame(np.arange(1, HISTORY + 1, dtype=float))
    at = bars.time.iloc[-1] + BAR
    up = dict(up=.5, sideways=.3, down=.2)
    assert check_buy(bars, up, at)[1] is None
    assert check_buy(bars, None, at)[1]
    assert check_buy(bars, dict(up=.4, down=.4, sideways=.2), at)[1]
    assert check_buy(bars.iloc[1:], up, at)[1]
    assert check_buy(bars, up, at + BAR)[1]
    bars.loc[HISTORY - 1, "close"] = 1.
    assert check_buy(bars, up, at)[1]
    bars["close"] = np.arange(HISTORY, 0, -1, dtype=float)
    bars.loc[HISTORY - 1, "close"] = 200.
    assert check_buy(bars, up, at)[1]


def test_trend_buy_guard_and_expiry():
    now = datetime.now(timezone.utc)
    ledger = PaperLedger()
    assert ledger.risk_check(rec(), P, now)[0]
    assert not ledger.risk_check(rec(trend_filter="missing ML forecast"), P, now)[0]
    buy = rec(trend_filter="passed", trend_expires=now + timedelta(minutes=1))
    assert ledger.risk_check(buy, P, now)[0]
    assert not ledger.risk_check(buy, P, buy["trend_expires"])[0]
    ledger.execute(buy, P, now)
    assert ledger.risk_check(rec(action="SELL", trend_filter="blocked"), P, now)[0]


def test_trend_cli_defaults():
    for flags in ([], ["--auto"], ["--research"], ["--auto", "--research"]):
        assert run_cycle.parse_args(flags).trend_filter
        assert not run_cycle.parse_args(flags + ["--no-trend-filter"]).trend_filter
    assert run_cycle.parse_args(["--trend-filter"]).trend_filter


def test_trend_filter_cycle():
    from unittest.mock import patch
    from trading.trend import HISTORY
    with patch.object(run_cycle, "get_candles", return_value=frame(np.arange(1, HISTORY+1))) as fetch, \
            patch.object(run_cycle, "EVENTS", "news"), patch.object(llm, "recommend", return_value=(full_rec(), "")):
        analysis = run_cycle.analyse("BTC", [], None, {})
        assert fetch.call_args.kwargs["limit"] == HISTORY
        with Files(P) as f:
            why, decision, _ = run_cycle.settle("auto", "BTC", analysis, True)
            assert decision == "skipped" and "missing ML" in why
            assert pd.read_csv(f.log).iloc[0]["trend_filter"] == "missing ML forecast"
        assert "trend_filter" not in run_cycle.analyse("BTC", [], None, {}, trend_filter=False)[2]


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS ", name)
        except Exception as e:
            failed += 1
            print("FAIL ", name, type(e).__name__, e)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(bool(failed))
