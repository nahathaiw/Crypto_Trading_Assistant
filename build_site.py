"""Build docs/index.html from the saved results in data/. Sections without data say so."""
import csv
import html
import json
import shutil

from config import (BACKTEST_FILE, COOLDOWN_HOURS, DATA, DOCS, FEE, LEDGER_FILE, LOG_FILE, LONG_BACKTEST_FILE, MAX_COIN_PCT,
                    MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MIN_CONFIDENCE, MODEL, ROOT, SCENARIO_FILE, SLIPPAGE, START_CASH, STOP_LOSS_PCT)

SERIES = ["AI trader", f"Buy and hold {MAX_PCT_PER_TRADE}%", "MA crossover", "Random (average)", "AI + ML", "ML only"]
W, H, L, R, T, B = 760, 300, 62, 12, 12, 30
e = lambda x: html.escape(str(x))
MISSING = '<p class="note">Not run yet.</p>'


RISING_TEXT = "The AI trader bought more often when prices rose, and made a small profit. It still earned less than holding 10%. AI + ML never traded in either market."
BULL_FILE = DATA / "backtest_bull.json"     # backtest.py BTC ETH --days 90 --end "2026-10-01 04:00", then renamed


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def cell(c):
    """Style only: buy/sell/hold as a tag, signed percentages as a gain or a loss."""
    if c in ("BUY", "SELL", "HOLD"):
        return f'<span class="tag {c}">{c}</span>'
    if str(c)[:1] in "+-" and str(c).endswith("%") and float(c[:-1]):
        return f'<span class="{"gain" if c[0] == "+" else "loss"}">{e(c)}</span>'
    return e(c)


def table(head, rows, numeric=()):
    cls = lambda i: ' class="num"' if i in numeric else ""
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th{cls(i)}>{e(h)}</th>" for i, h in enumerate(head))
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td{cls(i)}>{cell(c)}</td>" for i, c in enumerate(r))
                                               + "</tr>" for r in rows) + "</tbody></table></div>")


def chart(coin, res):
    names = [s for s in SERIES if s in res["strategies"]]
    curves = [res["strategies"][s]["curve"] for s in names]
    times, lo, hi = res["times"], min(map(min, curves)), max(map(max, curves))
    pad = (hi - lo) * .06 or 1
    lo, hi = lo - pad, hi + pad
    x = lambda i: L + i * (W - L - R) / (len(times) - 1)
    y = lambda v: T + (hi - v) * (H - T - B) / (hi - lo)
    svg = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        svg.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:,.0f}</text>')
    for k in range(5):
        i = round((len(times) - 1) * k / 4)
        anchor = "start" if k == 0 else "end" if k == 4 else "middle"
        svg.append(f'<text x="{x(i):.1f}" y="{H - 8}" text-anchor="{anchor}">{times[i][5:10]}</text>')
    for s, c in zip(names, curves):
        svg.append(f'<path class="s{SERIES.index(s) + 1}" d="M' + "L".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c)) + '"/>')
    legend = "".join(f'<span><i class="b{SERIES.index(s) + 1}"></i>{e(s)}</span>' for s in names)
    data = json.dumps({"names": names, "slots": [SERIES.index(s) + 1 for s in names], "times": times, "curves": curves})
    return (f'<figure class="chart"><figcaption>{e(coin)}: paper balance in USDT</figcaption><div class="legend">{legend}</div>'
            f'<div class="plot"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(coin)} balance by strategy">{"".join(svg)}'
            f'<line class="cross" y1="{T}" y2="{H - B}" hidden/></svg><div class="tip" hidden></div></div>'
            f'<script type="application/json">{data}</script></figure>')


def ai_backtest():
    """The current model's backtest, or the earlier gpt-oss-120b one until that is finished."""
    return BACKTEST_FILE if BACKTEST_FILE.exists() else DATA / "backtest.json"


def backtest_section(path):
    d = load(path)
    if not d:
        return MISSING
    out = [f'<p>{d["days"]} days of real {e(d["interval"])} candles, one decision per day, filled at the next candle\'s open. '
           f'Every strategy starts with {START_CASH:,} USDT and pays the same {FEE * 100:g}% fee and {SLIPPAGE * 100:g}% slippage. The AI, crossover and random '
           f'traders may put at most {MAX_PCT_PER_TRADE}% into each buy and {MAX_COIN_PCT}% into one coin. They share a {STOP_LOSS_PCT}% stop-loss, with no new buy for {COOLDOWN_HOURS} hours after it.</p>']
    if d["model"]:
        out.append(f'<p>The AI in this test is {e(d["model"].split(":", 1)[1])}. "AI + ML" is the same AI, but it also sees the machine-learning predictions and its own position.</p>')
    else:
        out.append('<p class="note">This run does not include the AI trader, because it would need too many LLM calls. It covers the whole period that the machine-learning models have not seen.</p>')
    for coin, res in d["coins"].items():
        rows = [[n, f'{s["return_pct"]:+.2f}%', f'{s["max_drawdown_pct"]:.2f}%', s["trades"], "-" if s["win_rate_pct"] is None else f'{s["win_rate_pct"]:g}%', f'{s["avg_invested_pct"]}%']
                for n, s in res["strategies"].items()]
        lo, hi = res["strategies"]["Random (average)"]["range_5_95"]
        out.append(f"<h3>{e(coin)}</h3>" + chart(coin, res)
                   + table(["Strategy", "Return", "Max drawdown", "Trades", "Win rate", "Average invested"], rows, (1, 2, 3, 4, 5)))
        note = f"Random is the average of 200 runs; 90% of them ended between {lo:+.2f}% and {hi:+.2f}%."
        if res["ai_answers"]:
            note += " AI answers: " + ", ".join(f"{k} {v}" for k, v in res["ai_answers"].items()) + "."
        if res["ai_ml_answers"]:
            note += " AI + ML answers: " + ", ".join(f"{k} {v}" for k, v in res["ai_ml_answers"].items()) + "."
        if res["unfinished"]:
            note += f" Not finished, so left out: {', '.join(res['unfinished'])}."
        out.append(f'<p class="note">{e(note)} Buy and hold 100% is left off the chart because its scale would flatten the other lines.</p>')
    return "".join(out)


def two_markets(fall, rise):
    """One row per strategy, one column per coin and market."""
    names = ["AI trader", "AI + ML", "ML only", "MA crossover", "Buy and hold 10%", "Random (average)"]
    cell = lambda d, c, n: f'{d["coins"][c]["strategies"][n]["return_pct"]:+.2f}%' if n in d["coins"][c]["strategies"] else "-"
    return table(["Strategy", "BTC falling", "ETH falling", "BTC rising", "ETH rising"],
                 [[n] + [cell(d, c, n) for d in (fall, rise) for c in ("BTC", "ETH")] for n in names], (1, 2, 3, 4))


def summary_section():
    fall, rise = load(ai_backtest()), load(BULL_FILE)
    if not fall or not rise:
        return MISSING
    return (f'<p>Paper-money returns after fees and slippage, tested with real past prices: {fall["days"]} days of falling prices (to 21 December 2026) and '
            f'{rise["days"]} days of rising prices (to 1 October 2026).</p>' + two_markets(fall, rise)
            + f'<p>{RISING_TEXT} The project has not shown that the AI can beat the market.</p>')


def ml_section():
    d = load(DATA / "ml_results.json")
    if not d:
        return MISSING
    label = {"always_up": "Always say up (most common in training)", "always_sideways": "Always say sideways", "random_forest": "Random Forest",
             "xgboost": "XGBoost", "lstm": "LSTM", "average_of_3": "Average of the three"}
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    m, best = d["models"], d["models"]["average_of_3"]
    return (f'<p>Three models learned from hourly BTC and ETH prices from 2017 to June 2025. They predict whether the price will be up more than '
            f'{d["threshold"]:.0%}, down more than {d["threshold"]:.0%}, or in between {d["horizon_h"]} hours later. This is their score from {d["start"]} to '
            f'{d["end"]}, a period not used for training or tuning.</p>'
            + table(["Model", "Accuracy", "Balanced accuracy", "Direction right"],
                    [[label[n], pct(r["accuracy"]), pct(r["balanced_accuracy"]), pct(r["direction_hit"])] for n, r in m.items()], (1, 2, 3))
            + f'<p>The skill is small. The average of the three was right {pct(best["accuracy"])} of the time, and always saying "sideways" was right '
              f'{pct(m["always_sideways"]["accuracy"])}. When it called a direction and the price did move more than {d["threshold"]:.0%}, it was right '
              f'{pct(best["direction_hit"])} of the time, where a coin flip gives about 50%.</p>'
              f'<p class="note">Balanced accuracy of guessing is 33.3%. The hourly rows overlap, so this is closer to {d["days"]} independent days per coin '
              f'than {d["rows"]:,} samples.</p>')


def scenario_section():
    d = load(SCENARIO_FILE)
    if not d:
        return MISSING
    hits = sum(x["match"] for x in d["llm"])
    return (f'<p>The market inputs below are invented for testing. The answers are real answers from {e(d["model"].split(":", 1)[1])}. It matched the expected '
            f'action in {hits} of {len(d["llm"])} cases.</p>'
            + table(["Situation", "Expected", "AI answered", "Confidence", "Result"],
                    [[x["name"], x["expected"], x["action"], f'{x["confidence"]:g}', "Match" if x["match"] else "Mismatch"]
                     for x in d["llm"]], (3,))
            + "<h3>Risk rules</h3>"
            + table(["If this happens", "The code does this", "Result"],
                    [[x["name"], x["result"], "Pass" if x["pass"] else "Fail"] for x in d["rules"]])
            + f'<p class="note">Consistency: the same conflicting input sent 5 times gave '
              f'{e(", ".join(f"{k} {v}" for k, v in d["consistency"].items()))}.</p>')


def dashboard():
    """Balance, charts, positions, signals and history, in that order. Returns (panels, time of the last run)."""
    led = load(LEDGER_FILE)
    if not led or not LOG_FILE.exists():
        return '<p class="empty">No live run yet. The dashboard appears after the first run.</p>', ""
    with LOG_FILE.open() as f:
        log = list(csv.DictReader(f))
    n, equity, last = sum(r["decision"] == "executed" for r in log), led["last_equity"], log[-1]["time"]
    pnl, held = equity - START_CASH, {c: q for c, q in led["qty"].items() if q > 0}
    sign = "gain" if round(pnl, 2) > 0 else "loss" if round(pnl, 2) < 0 else ""
    kpis = (("Portfolio value", f"{equity:,.2f}", "USDT, paper money"),
            ("Profit or loss", f'<span class="{sign}">{pnl:+,.2f}</span>', f"{pnl / START_CASH * 100:+.2f}% since the start"),
            ("Open positions", len(held), f'{led["cash"]:,.2f} USDT in cash'),
            ("Paper trades", n, f"from {len(log)} AI decisions"))
    positions = table(["Coin", "Amount", "Last price", "Value (USDT)", "Return"], [[c, f"{q:.6f}", f'{led["last_prices"][c]:,.2f}', f'{q * led["last_prices"][c]:,.2f}',
        f'{(q * led["last_prices"][c] / led["cost"][c] - 1) * 100:+.2f}%'] for c, q in held.items()], (1, 2, 3, 4)) if held else '<p class="empty">No open positions. The whole balance is in cash.</p>'
    signals = "".join(f'<article><header><b>{e(r["coin"])}</b>{cell(r["action"])}<span class="note">confidence {float(r["confidence"]):g} · {float(r["price"]):,.2f} USDT</span></header><ul>'
                      + "".join(f"<li>{e(x)}</li>" for x in r["reasons"].split(" | ")) + "</ul></article>" for r in log[-3:])
    rows = [[r["time"][:16].replace("T", " "), r["mode"], r["coin"], f'{float(r["price"]):,.2f}', r["sentiment"], r["action"],
             f'{float(r["confidence"]):g}', r["risk_check"], r["decision"]] for r in reversed(log[-30:])]
    charts = "".join(f'<section class="panel"><h2>Backtest, {name} market</h2>{chart("BTC", d["coins"]["BTC"])}</section>'
                     for name, d in (("falling", load(ai_backtest())), ("rising", load(BULL_FILE))) if d)
    return ('<dl class="kpis">' + "".join(f"<div><dt>{k}</dt><dd>{v}<small>{x}</small></dd></div>" for k, v, x in kpis) + f'</dl><div class="grid2">{charts}'
            f'<section class="panel wide"><h2>Open positions</h2>{positions}</section>'
            f'<section class="panel wide"><h2>Latest AI signals</h2><div class="signals">{signals}</div></section>'
            '<section class="panel wide"><h2>Decision history</h2>'
            + table(["Time (UTC)", "Mode", "Coin", "Price", "News or CPI", "AI", "Confidence", "Risk check", "Decision"], rows, (3, 6))
            + '<p class="note">The table shows the live price. The AI analyses the last closed 4-hour candle, so its reasons can quote a slightly different price. '
            '<a href="decision_log.csv">Download the full decision log (CSV)</a></p></section></div>'), last


def demo_section():
    """Replay of the saved rising-market backtest. The browser only reveals saved results, nothing is calculated live."""
    d = load(BULL_FILE)
    if not d:
        return MISSING
    out = []
    for k, (coin, res) in enumerate(d["coins"].items()):
        log = [[x["time"], x["action"], x["confidence"], x["risk_check"], x["reasons"]] for x in res["decisions"]["AI trader"]]
        data = json.dumps(log).replace("<", "\\u003c")
        rows = "".join(f"<tr><td>{e(s)}</td><td class=num></td><td class=num></td></tr>" for s in SERIES if s in res["strategies"])
        out.append(f'<div class="run grid2" data-coin="{e(coin)}"{" hidden" if k else ""}><section class="panel">{chart(coin, res)}</section><section class="panel"><h2>Comparison</h2>'
                   f'<div class="scroll"><table><thead><tr><th>Strategy</th><th class="num">Balance (USDT)</th><th class="num">Return</th></tr></thead><tbody>{rows}</tbody></table></div></section>'
                   f'<section class="panel wide"><h2>What the AI trader decided</h2><div class="say"></div></section><script type="application/json" class="log">{data}</script></div>')
    coins = "".join(f'<button type="button" data-pick="{e(c)}" aria-pressed="{"false" if k else "true"}">{e(c)}</button>' for k, c in enumerate(d["coins"]))
    return (f'<h2>Demo: the AI in a rising market</h2><p>Press Run to replay {d["days"]} days, from {d["coins"]["BTC"]["times"][0][:10]} to {d["coins"]["BTC"]["times"][-1][:10]}. '
            'Every strategy starts with the same paper money.</p><p class="note">This replays a saved backtest with real past prices and real AI answers. It is not live trading. The AI had no CPI report for these dates, and the trend filter was off.</p>'
            f'<div class="controls"><button type="button" id="play" class="primary">Run</button><button type="button" id="again">Restart</button>{coins}<output id="day"></output></div>' + "".join(out))


CSS = r"""
@font-face{font-family:Inter;src:url(inter.woff2) format("woff2");font-weight:400 700;font-display:swap}
/* Tokens. A light theme only needs a second block, for example :root[data-theme="light"]{...} */
:root{color-scheme:dark;
--bg:#0E1116;--surface:#161B22;--raised:#1E252E;--border:#2A323D;--text:#E6EAF0;--muted:#98A2B0;--accent:#E0A84B;--on-accent:#0E1116;--gain:#35B88A;--loss:#E5636A;
--s1:#338ced;--s2:#e76624;--s3:#1a9fb8;--s4:#d28e05;--s5:#e24d8b;--s6:#8f7ff0;
--sp1:4px;--sp2:8px;--sp3:12px;--sp4:16px;--sp6:24px;--sp8:32px;--sp12:48px;--r1:4px;--r2:8px;--bar:56px;
--font:Inter,"IBM Plex Sans",system-ui,sans-serif;--fs-key:28px;--fs-h1:20px;--fs-h2:18px;--fs-h3:15px;--fs-body:15px;--fs-data:13px;--fs-label:12px}
*{box-sizing:border-box}html{scroll-padding-top:calc(var(--bar) + var(--sp4))}
body{margin:0;background:var(--bg);color:var(--text);font:var(--fs-body)/1.6 var(--font)}
a{color:var(--text);text-underline-offset:3px}a:hover{color:var(--accent)}:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.bar{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--border)}
.bar>div{max-width:1280px;min-height:var(--bar);margin:auto;padding:var(--sp2) var(--sp6);display:flex;flex-wrap:wrap;align-items:center;gap:var(--sp2) var(--sp4)}
h1{font-size:var(--fs-h1);line-height:1.2;margin:0}.badge{font-size:var(--fs-label);font-weight:600;border:1px solid var(--border);background:var(--raised);border-radius:var(--r1);padding:var(--sp1) var(--sp2);white-space:nowrap}
.badge.mode{border-color:var(--text)}.badge.stale{border-style:dashed}
.links{display:flex;gap:var(--sp2);margin-left:auto}.links a{display:inline-flex;align-items:center;min-height:36px;padding:0 var(--sp3);border:1px solid var(--border);border-radius:var(--r1);font-size:var(--fs-data);font-weight:600;text-decoration:none}
.links a.primary{background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
main{max-width:1280px;margin:auto;padding:var(--sp6) var(--sp6) var(--sp12)}
h2{margin:var(--sp12) 0 var(--sp2);font-size:var(--fs-h2);line-height:1.3}h3{margin:var(--sp6) 0 var(--sp2);font-size:var(--fs-h3)}
p,li{max-width:76ch}.lead{margin:0 0 var(--sp6);color:var(--muted)}.note{color:var(--muted);font-size:var(--fs-data)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:var(--sp3);margin:0}.kpis div,.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--r2);padding:var(--sp4)}
.kpis dt{color:var(--muted);font-size:var(--fs-label)}.kpis dd{margin:var(--sp1) 0 0;font-size:var(--fs-key);font-weight:600;line-height:1.2;font-variant-numeric:tabular-nums}.kpis small{display:block;margin-top:var(--sp1);font-size:var(--fs-label);font-weight:400;color:var(--muted)}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--sp3);margin-top:var(--sp3)}.panel{min-width:0}.panel.wide{grid-column:1/-1}.panel h2{margin:0 0 var(--sp3);font-size:var(--fs-h3)}.panel figure{margin:0}.panel>:last-child{margin-bottom:0}
.empty{border:1px dashed var(--border);border-radius:var(--r1);padding:var(--sp4);color:var(--muted);font-size:var(--fs-data)}
.scroll{overflow:auto}.panel .scroll{max-height:420px}table{border-collapse:separate;border-spacing:0;width:100%;font-size:var(--fs-data);line-height:1.4}
th,td{text-align:left;padding:var(--sp2) var(--sp3);border-bottom:1px solid var(--border);vertical-align:top}th{position:sticky;top:0;background:var(--raised);color:var(--muted);font-size:var(--fs-label);font-weight:500;white-space:nowrap}
tbody tr:hover td{background:var(--raised)}.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.gain{color:var(--gain)}.loss{color:var(--loss)}.gain::before{content:"\25B2\00A0";font-size:.7em}.loss::before{content:"\25BC\00A0";font-size:.7em}
.tag{display:inline-block;min-width:60px;padding:0 var(--sp2);border:1px solid var(--muted);border-radius:var(--r1);font-size:var(--fs-label);font-weight:600;line-height:20px;text-align:center}
.tag.BUY{background:var(--gain);border-color:var(--gain);color:var(--on-accent)}.tag.BUY::before{content:"\25B2\00A0"}.tag.SELL{border-color:var(--loss);color:var(--loss)}.tag.SELL::before{content:"\25BC\00A0"}
.signals{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:var(--sp4)}.signals header{display:flex;flex-wrap:wrap;align-items:center;gap:var(--sp2)}.signals ul{margin:var(--sp2) 0 0;padding-left:var(--sp4);font-size:var(--fs-data)}.signals b{font-size:var(--fs-h3)}
figcaption{font-weight:600}.legend{display:flex;flex-wrap:wrap;gap:var(--sp1) var(--sp4);font-size:var(--fs-label);color:var(--muted);margin:var(--sp2) 0}
.legend i,.tip i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}
.b1{background:var(--s1)}.b2{background:var(--s2)}.b3{background:var(--s3)}.b4{background:var(--s4)}.b5{background:var(--s5)}.b6{background:var(--s6)}
.chart{max-width:860px}.plot{position:relative}svg{width:100%;height:auto;display:block}svg text{fill:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}.grid{stroke:var(--border)}
path{fill:none;stroke-width:2;stroke-linejoin:round}.s1{stroke:var(--s1);stroke-width:3}.s2{stroke:var(--s2)}.s3{stroke:var(--s3)}.s4{stroke:var(--s4);stroke-dasharray:5 3}.s5{stroke:var(--s5)}.s6{stroke:var(--s6)}
.cross{stroke:var(--muted)}.tip{position:absolute;top:var(--sp2);background:var(--raised);border:1px solid var(--border);border-radius:var(--r1);padding:var(--sp2) var(--sp3);font-size:var(--fs-label);font-variant-numeric:tabular-nums;pointer-events:none;white-space:nowrap}
.tabs{display:flex;gap:var(--sp2)}.tabs button,.controls button{min-height:36px;padding:0 var(--sp4);border:1px solid var(--border);border-radius:var(--r1);background:var(--raised);color:var(--text);font:600 var(--fs-data) var(--font);cursor:pointer}
.tabs button[aria-pressed=true],.controls button[aria-pressed=true]{border-color:var(--accent);color:var(--accent)}.controls button.primary{min-width:88px;background:var(--accent);border-color:var(--accent);color:var(--on-accent)}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:var(--sp2)}.controls output{margin-left:var(--sp2);font-weight:600;font-variant-numeric:tabular-nums}.say{min-height:120px}.say ul{margin:var(--sp2) 0 0;padding-left:var(--sp4);font-size:var(--fs-data)}.run.busy .plot{pointer-events:none}
[hidden]{display:none!important}
@media(max-width:1000px){.kpis{grid-template-columns:repeat(2,1fr)}.grid2,.signals{grid-template-columns:minmax(0,1fr)}}
@media(max-width:600px){:root{--fs-key:20px}main{padding:var(--sp4) var(--sp3) var(--sp8)}.bar>div{padding:var(--sp2) var(--sp3)}.links{width:100%;margin:0}.links a{flex:1;justify-content:center;min-height:44px}.kpis{gap:var(--sp2)}.kpis div,.panel{padding:var(--sp3)}svg text{font-size:16px}.tabs{width:100%}.tabs button,.controls button{flex:1;min-height:44px}.controls output{flex-basis:100%;margin:0}#age{display:none}html{scroll-padding-top:120px}}
@media(prefers-reduced-motion:no-preference){tbody td{transition:background-color .12s}}
"""
JS = """
document.querySelectorAll('.chart').forEach(f=>{
 const d=JSON.parse(f.querySelector('script').textContent),svg=f.querySelector('svg'),c=f.querySelector('.cross'),t=f.querySelector('.tip'),p=f.querySelector('.plot');
 p.onpointermove=ev=>{const b=svg.getBoundingClientRect(),n=d.times.length-1;
  const i=Math.max(0,Math.min(n,Math.round(((ev.clientX-b.left)/b.width*%d-%d)/%d*n))),x=%d+i*%d/n;
  c.setAttribute('x1',x);c.setAttribute('x2',x);c.toggleAttribute('hidden',false);t.hidden=false;
  t.innerHTML='<b>'+d.times[i].slice(0,16).replace('T',' ')+' UTC</b>'+d.names.map((s,k)=>'<div><i class="b'+d.slots[k]+'"></i>'+s+': '+d.curves[k][i].toLocaleString()+'</div>').join('');
  const px=x/%d*b.width;t.style.left=(px>b.width/2?Math.max(0,px-t.offsetWidth-12):px+12)+'px'};
 p.onpointerleave=()=>{c.toggleAttribute('hidden',true);t.hidden=true}});
const a=document.getElementById('age');if(a&&a.dateTime){const h=(Date.now()-new Date(a.dateTime))/36e5,old=h>=24;
 a.textContent=(old?'Stale data: ':'Updated ')+(h<1?'less than 1 hour':h<48?Math.floor(h)+' h':Math.floor(h/24)+' days')+' ago';a.classList.toggle('stale',old)}
""" % (W, L, W - L - R, L, W - L - R, W)


DEMO_JS = r"""
(()=>{const $=q=>document.querySelector(q),all=q=>[...document.querySelectorAll(q)],esc=x=>{const n=document.createElement('i');n.textContent=x;return n.innerHTML};
const tab=n=>{$('#dash').hidden=n!='demo'?false:true;$('#demo-view').hidden=n!='demo';all('.tabs button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.tab==n))};
all('.tabs button').forEach(b=>b.onclick=()=>{history.replaceState(null,'',b.dataset.tab=='demo'?'#demo':location.pathname);tab(b.dataset.tab);scrollTo(0,0)});tab(location.hash=='#demo'?'demo':'dash');
if(!$('#play'))return;
const SECONDS=30,runs=all('.run').map(el=>{const d=JSON.parse(el.querySelector('.chart script').textContent),paths=[...el.querySelectorAll('.chart path')];
 return{el,d,paths,pts:paths.map(p=>p.getAttribute('d').slice(1).split('L')),log:JSON.parse(el.querySelector('.log').textContent),rows:[...el.querySelectorAll('tbody tr')],shown:-2}});
let cur=runs[0],pos=0,on=false,then=0;const n=()=>cur.d.times.length-1;
function draw(){const i=Math.floor(pos),t=cur.d.times[i];cur.el.classList.toggle('busy',i<n());
 cur.paths.forEach((p,k)=>p.setAttribute('d','M'+cur.pts[k].slice(0,i+1).join('L')));
 cur.rows.forEach((r,k)=>{const v=cur.d.curves[k][i],x=(v/cur.d.curves[k][0]-1)*100,c=x.toFixed(2);r.cells[1].textContent=v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
  r.cells[2].innerHTML='<span class="'+(+c>0?'gain':+c<0?'loss':'')+'">'+(+c<0?'':'+')+(+c==0?'0.00':c)+'%</span>'});
 let j=-1;while(j+1<cur.log.length&&Date.parse(cur.log[j+1][0])+144e5<=Date.parse(t))j++;
 let b=j;while(b>=0&&cur.log[b][1]=='HOLD')b--;
 if(j!=cur.shown){cur.shown=j;const f=(x,h)=>'<p><b>'+h+'</b> '+x[0].slice(0,10)+' <span class="tag '+x[1]+'">'+x[1]+'</span> <span class="note">confidence '+x[2]+' · '+esc(x[3])+'</span></p><ul>'+x[4].map(y=>'<li>'+esc(y)+'</li>').join('')+'</ul>';
  cur.el.querySelector('.say').innerHTML=j<0?'<p class="empty">Waiting for the first decision.</p>':f(cur.log[j],'Today')+(b>=0&&b<j?f(cur.log[b],'Last buy or sell answer'):'')}
 $('#day').textContent='Day '+Math.round(i/6)+' of '+Math.round(n()/6)+' · '+t.slice(0,10);$('#play').textContent=on?'Pause':i>=n()?'Run again':pos?'Continue':'Run'}
function step(){if(!on)return;const now=performance.now();pos=Math.min(n(),pos+(now-then)/1000*n()/SECONDS);then=now;if(pos>=n())on=false;draw();if(on)requestAnimationFrame(step)}
$('#play').onclick=()=>{if(!on&&pos>=n())pos=0;on=!on;then=performance.now();draw();if(on)requestAnimationFrame(step)};
$('#again').onclick=()=>{pos=0;on=false;draw()};
all('[data-pick]').forEach(b=>b.onclick=()=>{cur=runs.find(r=>r.el.dataset.coin==b.dataset.pick);runs.forEach(r=>r.el.hidden=r!=cur);all('[data-pick]').forEach(x=>x.setAttribute('aria-pressed',x==b));pos=0;on=false;draw()});
draw()})();
"""


def main():
    DOCS.mkdir(exist_ok=True)
    (DOCS / ".nojekyll").touch()
    if LOG_FILE.exists():
        shutil.copy(LOG_FILE, DOCS / "decision_log.csv")
    links = load(ROOT / "site_links.json") or {}
    names = {"video": "Watch the demo", "slides": "Presentation (PDF)", "repo": "Source code"}
    panels, last = dashboard()
    nav = "".join(f'<a href="{e(links[k])}"{" class=primary" if k == "video" else ""}>{n}</a>' for k, n in names.items() if links.get(k))
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Crypto Trading Assistant</title><style>{CSS}</style></head><body>
<header class="bar"><div><h1>AI Crypto Trading Assistant</h1><span class="badge mode">PAPER TRADING · no real money</span>
<time class="badge" id="age" datetime="{e(last)}">Last run {e(last[:16].replace("T", " "))} UTC</time><nav class="tabs"><button type="button" data-tab="dash" aria-pressed="true">Dashboard</button><button type="button" data-tab="demo" aria-pressed="false">Demo</button></nav><nav class="links">{nav}</nav></div></header><main><div id="dash">
<p class="lead">An LLM reads prices, machine-learning predictions and US inflation (CPI) reports, and suggests a trade. Fixed rules in code decide whether it is allowed. It is made for small investors who cannot watch the market all day. They get a suggestion with reasons, and they can say yes or no.</p>
{panels}
<h2>Main results</h2>{summary_section()}
<h2>How it works</h2>
<ol><li>Python fetches BTC, ETH and SOL prices from Binance's public data. The latest US CPI report comes from a small table, checked against the official figures.</li>
<li>Python calculates the indicators: moving averages, RSI and % change.</li>
<li>For BTC and ETH, three machine-learning models estimate the chance of a move up or down in the next 24 hours.</li>
<li>The LLM ({e(MODEL.split(":", 1)[1])}) reads all of this, then returns BUY, SELL or HOLD as JSON with its reasons.</li>
<li>The code checks the answer: at most {MAX_PCT_PER_TRADE}% of the balance per buy and {MAX_COIN_PCT}% per coin, {MAX_TRADES_PER_DAY} buys per day, no new buy for {COOLDOWN_HOURS} hours after a stop-loss, and at least {MIN_CONFIDENCE} confidence. An invalid answer becomes HOLD. A position that falls {STOP_LOSS_PCT}% below its buy price is sold. A trend filter also blocks a buy unless the ML models lean up and the price is above a rising 50-day average.</li>
<li>In approval mode a person answers y or n in the terminal. In auto mode the paper trade goes through by itself. Every decision is logged.</li></ol>
<h2>Machine-learning models</h2>{ml_section()}
<h2>Test scenarios</h2>{scenario_section()}
<h2>Backtest in a falling market</h2>{backtest_section(ai_backtest())}
<h2>Backtest in a rising market</h2>{backtest_section(BULL_FILE)}
<h2>Longer backtest without the AI</h2>{backtest_section(LONG_BACKTEST_FILE)}
<h2>Limitations</h2><ul>
<li>The backtests cover short periods, so they cannot show that a strategy will work in the future.</li>
<li>The first version read news headlines. It was replaced by CPI reports, because old headlines were not available for testing. The first nine live decisions and the test scenarios on this page are from the news version. Later live decisions use CPI reports.</li>
<li>The CPI table starts with the report of 14 October 2026, so the AI had no CPI report in the rising-market test. The backtest charts do not include the trend filter, which was added later. In a separate check with the same AI answers, the filter blocked every buy the AI trader made, in both markets.</li>
<li>In the rising market the AI trader made a small profit but earned less than holding 10%. Its result was well inside the range of random trading, so it does not show skill.</li>
<li>The live run was a short demo, not the week planned in the proposal, so approval and auto mode were not compared over time.</li>
<li>CoinDesk's feed was rate limited during the live runs, so they used Cointelegraph headlines only.</li>
<li>In live use the stop-loss is checked every 5 minutes, but only while the monitor is running on my computer. It is a trigger, not a guaranteed maximum loss. The AI's own stop-loss suggestion is logged but not used.</li>
<li>SELL always closes the whole position. SOL has no machine-learning prediction, because the models only learned from BTC and ETH.</li>
<li>The first six live decisions used gpt-oss-120b on Groq, before the machine-learning models and the newer risk rules were added. Groq's free limit of 100 calls per day was too low for the backtest, so later runs use {e(MODEL.split(":", 1)[1])} from OpenAI.</li>
<li>Slippage is a fixed estimate. The confidence number is the model's own estimate, not a measured probability.</li></ul>
<h2>AI use</h2><p>Claude (an AI assistant) helped with the proposal and the prototype notebook, and wrote most of the final code and this page. The numbers above come from real runs of the code.</p>
<p class="note">A student project. Not financial advice.</p>
</div><div id="demo-view" hidden>{demo_section()}</div></main><script>{JS}{DEMO_JS}</script></body></html>"""
    (DOCS / "index.html").write_text(page)
    print(f"Built {DOCS / 'index.html'} ({len(page) // 1024} KB)")
    for name, f in (("live log", LOG_FILE), ("scenarios", SCENARIO_FILE), ("backtest", ai_backtest()), ("longer backtest", LONG_BACKTEST_FILE), ("rising market", BULL_FILE)):
        print(f"  {name}: {'included' if f.exists() else 'MISSING, shown as not run yet'}")


if __name__ == "__main__":
    main()
