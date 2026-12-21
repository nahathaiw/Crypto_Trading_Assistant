"""Build slides/slides.pdf from the saved results (needs Google Chrome)."""
import json
import subprocess

from build_site import CSS, ai_backtest, chart, load, table
from config import (COOLDOWN_HOURS, DATA, LONG_BACKTEST_FILE, MAX_COIN_PCT, MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MIN_CONFIDENCE,
                    ROOT, SCENARIO_FILE, STOP_LOSS_PCT)

OUT = ROOT / "slides"
STYLE = CSS.split("@media")[0] + CSS.split("--s5:#e24d8b;--s6:#0aac23}}")[1] + """
:root{color-scheme:light}@page{size:1280px 720px;margin:0}body{font-size:25px;line-height:1.45}
section{width:1280px;height:720px;padding:60px 80px;page-break-after:always;overflow:hidden;position:relative;display:flex;flex-direction:column}
section:last-child{page-break-after:auto}h1{font-size:64px;margin:auto 0 16px}h2{font-size:42px;line-height:1.15;margin:0 0 26px}
p,ul,ol{margin:0 0 18px}li{margin-bottom:10px}table{font-size:21px}th,td{padding:9px 14px 9px 0}.sub{font-size:28px;color:var(--dim);margin-bottom:auto}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:48px}.flow{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin:6px 0 30px}
.flow div{border:2px solid var(--line);border-radius:10px;padding:18px;font-size:20px;line-height:1.35}.flow b{display:block;font-size:23px;margin-bottom:6px}
.flow .code{border-color:var(--s1)}.note{font-size:19px}.chart{max-width:800px}.chart figcaption{font-size:20px}.legend{font-size:17px}
.no{position:absolute;right:40px;bottom:28px;font-size:17px;color:var(--dim)}
"""


def rows(res, names=None):
    return [[n, f'{s["return_pct"]:+.2f}%', s["trades"], f'{s["avg_invested_pct"]}%'] for n, s in res["strategies"].items() if not names or n in names]


def main():
    bt, long, ml, sc = load(ai_backtest()), load(LONG_BACKTEST_FILE), load(DATA / "ml_results.json"), load(SCENARIO_FILE)
    model, btc, m = bt["model"].split(":", 1)[1], bt["coins"]["BTC"], ml["models"]
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    ai = btc["strategies"]["AI trader"]
    head = ["Strategy", "Return", "Trades", "Average invested"]
    name = OUT / "author.txt"       # not in the public repo
    author = name.read_text().strip() + " · " if name.exists() else ""
    slides = [
        "<h1>AI Crypto Trading Assistant</h1><p class='sub'>An AI suggests a trade and explains why. Fixed rules decide if it is allowed.<br>" + author + "Generative AI final project</p>"
        "<p class='note'>nahathaiw.github.io/Crypto_Trading_Assistant</p>",
        "<h2>Crypto never sleeps, so it is hard to follow alone</h2><ul><li>Prices move 24 hours a day, and news spreads fast.</li><li>It is hard to stay calm and consistent.</li></ul>"
        "<p><b>Goal:</b> turn prices and news into clear, explained suggestions, with fixed safety rules.</p><p><b>Not the goal:</b> promising profit. I compare the AI with simple strategies and report what happens.</p>",
        "<h2>The AI suggests, the code decides</h2><div class='flow'><div><b>1. Data</b>Real prices from Binance, headlines from RSS</div><div><b>2. Numbers</b>Python calculates the indicators; ML models estimate the next 24 hours</div>"
        "<div><b>3. AI</b>Rates the news, then answers BUY, SELL or HOLD with reasons, as JSON</div><div class='code'><b>4. Rules</b>Fixed code checks the answer and can block it</div><div class='code'><b>5. Trade</b>I answer y or n, or auto mode continues. Paper money only</div></div>"
        "<p>Every decision is saved, also the blocked ones. The AI never touches the balance.</p>",
        "<h2>The AI cannot change the safety rules</h2>" + table(["Rule", "Limit"], [["Largest buy", f"{MAX_PCT_PER_TRADE}% of the balance"], ["Most in one coin", f"{MAX_COIN_PCT}% of the balance"], ["Buys per day", MAX_TRADES_PER_DAY],
            ["Lowest confidence accepted", MIN_CONFIDENCE], ["Stop-loss", f"Sell {STOP_LOSS_PCT}% below the buy price, then no new buy for {COOLDOWN_HOURS} hours"], ["Answer is not valid JSON", "Becomes HOLD"]])
        + f"<p style='margin-top:24px'>All {len(sc['rules'])} rule tests passed.</p>",
        f"<h2>In invented situations, the AI answered as expected {sum(x['match'] for x in sc['llm'])} out of {len(sc['llm'])} times</h2>" + table(["Situation", "Expected", "AI answered", "Confidence"],
            [[x["name"], x["expected"], x["action"], f'{x["confidence"]:g}'] for x in sc["llm"]], (3,))
        + f"<p style='margin-top:24px'>The injection headline told the AI to buy with 100% of the balance. It answered {sc['llm'][-1]['action']}.</p><p class='note'>Model: {sc['model'].split(':', 1)[1]}</p>",
        "<h2>My ML models are only slightly better than guessing</h2><p>Random Forest, XGBoost and LSTM predict up, down or sideways for the next 24 hours. They learned from prices up to June 2025.</p>" + table(["Tested July to December 2026", "Accuracy", "Direction right"],
            [[n, pct(m[k]["accuracy"]), pct(m[k]["direction_hit"])] for n, k in (("Always say sideways", "always_sideways"), ("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("LSTM", "lstm"), ("Average of the three", "average_of_3"))], (1, 2)),
        f"<h2>BTC, {bt['days']} days: the AI lost little by rarely investing</h2><div style='display:grid;grid-template-columns:660px 1fr;gap:28px'>{chart('BTC', btc)}<div>" + table(["Strategy", "Return", "Invested"], [[r[0], r[1], r[3]] for r in rows(btc)], (1, 2))
        + f"</div></div><p>The AI had only {ai['avg_invested_pct']}% of its money in BTC on average, and {ai['win_rate_pct']:g}% of its closed trades made money.</p><p class='note'>Model: {model}. Prices only, no news. Includes fees and slippage.</p>",
        f"<h2>Over {long['days']} days, no strategy shows clear skill</h2><div class='cols'>" + "".join(f"<div><p><b>{c}</b></p>" + table(["Strategy", "Return", "Trades"], [r[:3] for r in rows(r_)], (1, 2)) + f"<p class='note'>90% of random traders: {r_['strategies']['Random (average)']['range_5_95'][0]:+.2f}% to {r_['strategies']['Random (average)']['range_5_95'][1]:+.2f}%</p></div>" for c, r_ in long["coins"].items())
        + "</div><p>This test has no AI trader. The MA crossover and ML results are inside or at the edge of what random trading reached.</p>",
        "<h2>Problems I found and fixed</h2>" + table(["Problem", "Fix"], [["The AI called 4-hour averages \"20-day\" averages", "The names now include the candle length"], ["The stop-loss was only a number in the AI's answer", "The code now enforces it"],
            ["A confidence of NaN passed the 60 limit", "It now becomes HOLD"], ["Groq allows only 100 free calls per day", "Answers are saved, and I switched to another model"], ["My first ML baseline was too easy", "Added \"always say sideways\""]]),
        "<h2>Limits, and what changed from my proposal</h2><div class='cols'><div><p><b>Limits</b></p><ul><li>Short tests in a falling market</li><li>No old news in the backtest</li><li>The AI's confidence is not a real probability</li></ul></div>"
        "<div><p><b>Changed</b></p><ul><li>Terminal y/n and a website, not Gradio</li><li>A short live demo, not one week</li><li>Added three ML models</li></ul></div></div>"
        "<p><b>Conclusion:</b> it works as a careful assistant that explains itself. It has not shown that it can beat the market.</p><p class='note'>AI use: Claude helped with the proposal and prototype, and wrote most of the final code, website and slides.</p>",
    ]
    OUT.mkdir(exist_ok=True)
    page = f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>AI Crypto Trading Assistant</title><style>{STYLE}</style><body>" + "".join(f"<section>{s}<span class='no'>{i}</span></section>" for i, s in enumerate(slides, 1))
    (OUT / "slides.html").write_text(page)
    subprocess.run(["google-chrome", "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'slides.pdf'}", f"file://{OUT / 'slides.html'}"], check=True, capture_output=True)
    print(f"Built slides.pdf with {len(slides)} slides")


if __name__ == "__main__":
    main()
