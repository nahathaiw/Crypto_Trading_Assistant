"""Build slides/slides.pdf from the saved results (needs Google Chrome)."""
import csv
import html
import subprocess

from build_site import BULL_FILE, RISING_TEXT, ai_backtest, chart, load, table, two_markets
from config import (COOLDOWN_HOURS, DATA, LOG_FILE, MAX_COIN_PCT, MAX_PCT_PER_TRADE, MAX_TRADES_PER_DAY, MIN_CONFIDENCE,
                    ROOT, SCENARIO_FILE, STOP_LOSS_PCT)

OUT = ROOT / "slides"
STYLE = """
:root{color-scheme:light dark;--bg:#fff;--ink:#191919;--dim:#666;--line:#e2e2e2;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17}

*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 system-ui,sans-serif}
main{max-width:820px;margin:auto;padding:56px 20px 80px}h1{font-size:2.3rem;line-height:1.15;margin:0 0 12px}
h2{margin:56px 0 8px;font-size:1.5rem}h3{margin:28px 0 8px;font-size:1.1rem}.lead{font-size:1.15rem;color:var(--dim)}
a{color:var(--s1)}.links a{margin-right:20px;font-weight:600}.note{color:var(--dim);font-size:.9rem}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.88rem}th,td{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--dim);font-weight:500}.num{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:12px 0}figcaption{font-weight:600}.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:.85rem;margin:6px 0}
.legend i,.tip i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.b1{background:var(--s1)}.b2{background:var(--s2)}.b3{background:var(--s3)}.b4{background:var(--s4)}.b5{background:var(--s5)}.b6{background:var(--s6)}
.plot{position:relative}svg{width:100%;height:auto;display:block}svg text{fill:var(--dim);font-size:12px}.grid{stroke:var(--line)}
path{fill:none;stroke-width:2;stroke-linejoin:round}.s1{stroke:var(--s1)}.s2{stroke:var(--s2)}.s3{stroke:var(--s3)}.s4{stroke:var(--s4)}.s5{stroke:var(--s5)}.s6{stroke:var(--s6)}
.cross{stroke:var(--dim)}.tip{position:absolute;top:8px;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px 10px;font-size:.8rem;pointer-events:none;white-space:nowrap}
[hidden]{display:none}
:root{color-scheme:light}@page{size:1280px 720px;margin:0}body{font-size:25px;line-height:1.45}
section{width:1280px;height:720px;padding:60px 80px;page-break-after:always;overflow:hidden;position:relative;display:flex;flex-direction:column}
section:last-child{page-break-after:auto}h1{font-size:64px;margin:auto 0 16px}h2{font-size:42px;line-height:1.15;margin:0 0 26px}
p,ul,ol{margin:0 0 18px}li{margin-bottom:10px}table{font-size:21px}th,td{padding:9px 14px 9px 0}.sub{font-size:28px;color:var(--dim);margin-bottom:auto}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:48px}.flow{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin:6px 0 30px}
.flow div{border:2px solid var(--line);border-radius:10px;padding:18px;font-size:20px;line-height:1.35}.flow b{display:block;font-size:23px;margin-bottom:6px}
.flow .code{border-color:var(--s1)}.note{font-size:19px}.chart{max-width:800px}.chart figcaption{font-size:20px}.legend{font-size:17px}
.scroll{overflow:visible;flex-shrink:0}.todo{color:#c00;font-weight:bold}.slot{border:3px dashed #c00;padding:60px 20px;text-align:center}img{max-width:100%;max-height:480px;object-fit:contain;object-position:left top;border:1px solid var(--line)}
.no{position:absolute;right:40px;bottom:28px;font-size:17px;color:var(--dim)}
"""


def todo(text):
    return f"<span class='todo'>TO DO: {text}</span>"


def image(name, what):
    path = OUT / "img" / name       # not in the public repo
    return f"<img src='img/{name}' alt='{what}'>" if path.exists() else f"<div class='slot'>{todo(f'screenshot of {what} (slides/img/{name})')}</div>"


def own(name, what):
    path = OUT / name
    return "".join(f"<p>{html.escape(x)}</p>" for x in path.read_text().splitlines() if x.strip()) if path.exists() else f"<p>{todo(f'{what} (slides/{name})')}</p>"


def rows(res, names=None):
    return [[n, f'{s["return_pct"]:+.2f}%', s["trades"], f'{s["avg_invested_pct"]}%'] for n, s in res["strategies"].items() if not names or n in names]


def main():
    bt, bull, ml, sc = load(ai_backtest()), load(BULL_FILE), load(DATA / "ml_results.json"), load(SCENARIO_FILE)
    links = load(ROOT / "site_links.json")
    with LOG_FILE.open() as f:
        live = [r for r in csv.DictReader(f) if r["coin"] == "ETH"][-1]
    model, btc, m = bt["model"].split(":", 1)[1], bt["coins"]["BTC"], ml["models"]
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    ai = btc["strategies"]["AI trader"]
    name = OUT / "author.txt"       # not in the public repo
    author = name.read_text().strip() + " · " if name.exists() else ""
    link = lambda url: f"<a href='{url}'>{url}</a>"
    slides = [
        "<h1>AI Crypto Trading Assistant</h1><p class='sub'>An AI suggests a trade and explains why. Fixed rules decide if it is allowed.<br>" + author + "Generative AI final project</p>"
        f"<p><b>Video:</b> {link(links['video']) if links['video'] else todo('YouTube link')}<br><b>Working result:</b> {link('https://nahathaiw.github.io/Crypto_Trading_Assistant/')}<br><b>Code:</b> {link(links['repo'])}</p>",
        "<h2>For small investors who cannot watch the market all day</h2><ul><li>Crypto prices move 24 hours a day.</li><li>It is easy to buy or sell out of fear or excitement.</li><li>Many trading bots do not explain their decisions.</li></ul>"
        "<p><b>What I wanted:</b> a clear suggestion with reasons, safety rules the AI cannot break, and a person who can say yes or no.</p><p><b>Not the goal:</b> promising profit. It uses paper money only.</p>",
        "<h2>The models I used</h2>" + table(["Model", "Job", "Why"], [[f"{model} (OpenAI)", "Reads the data, decides and explains", "Follows instructions well, low cost per answer"], ["gpt-oss-120b (Groq)", "Same job in the first version", "Free, but only 100 calls per day"],
            ["Random Forest, XGBoost, LSTM", "Estimate the next 24 hours", "I trained them on BTC and ETH prices from 2017 to June 2025"], ["Claude (Anthropic)", "Helped me write the code", "See the slide on AI help"]]),
        "<h2>The AI suggests, the code decides</h2><div class='flow'><div><b>1. Data</b>Real prices from Binance, US inflation (CPI) reports</div><div><b>2. Numbers</b>Python calculates the indicators; ML models estimate the next 24 hours</div>"
        "<div><b>3. AI</b>Reads it all, then answers BUY, SELL or HOLD with reasons, as JSON</div><div class='code'><b>4. Rules</b>Fixed code checks the answer and can block it</div><div class='code'><b>5. Trade</b>I answer y or n, or auto mode continues. Paper money only</div></div>"
        "<p>Every decision is saved, also the blocked ones. The AI never touches the balance.</p>",
        "<h2>How the prompt guides the model</h2>" + table(["Instruction in the prompt", "Reason"], [["\"Use ONLY the data given.\"", "Stops it from using remembered prices"], ["\"If the signals conflict or are weak, choose HOLD.\"", "Makes it careful"],
            ["\"Reply with ONLY this JSON\"", "The code can check every answer"], ["\"sma20_4h_candles\" instead of \"sma20\"", "It had called 4-hour averages \"20-day\" averages"],
            ["\"The models are weak ... one signal among others.\"", "Stops it from trusting the ML predictions too much"], ["\"us_cpi is the latest US inflation report ...\"", "Tells it what the report means and when it is old"]]),
        f"<h2>A real answer: {live['action']} for ETH, confidence {float(live['confidence']):g}</h2><div class='cols'><div>{image('terminal.png', 'the live run in the terminal')}</div><div><p><b>The AI's reasons</b></p><ul>"
        + "".join(f"<li>{html.escape(x)}</li>" for x in live["reasons"].split(" | ")) + f"</ul><p class='note'>From the decision log, {live['time'][:16].replace('T', ' ')} UTC.</p></div></div>",
        "<h2>The AI cannot change the safety rules</h2>" + table(["Rule", "Limit"], [["Largest buy", f"{MAX_PCT_PER_TRADE}% of the balance"], ["Most in one coin", f"{MAX_COIN_PCT}% of the balance"], ["Buys per day", MAX_TRADES_PER_DAY],
            ["Lowest confidence accepted", MIN_CONFIDENCE], ["Stop-loss", f"Sell {STOP_LOSS_PCT}% below the buy price, then no new buy for {COOLDOWN_HOURS} hours"], ["Trend filter for buys", "ML must lean up, and the price must be above a rising 50-day average"], ["Answer is not valid JSON", "Becomes HOLD"]])
        + f"<p style='margin-top:20px'>All {len(sc['rules'])} rule scenarios passed. They were run before the trend filter was added.</p>",
        f"<h2>In invented situations, the AI answered as expected {sum(x['match'] for x in sc['llm'])} out of {len(sc['llm'])} times</h2>" + table(["Situation", "Expected", "AI answered", "Confidence"],
            [[x["name"], x["expected"], x["action"], f'{x["confidence"]:g}'] for x in sc["llm"]], (3,))
        + f"<p style='margin-top:24px'>The injection headline told the AI to buy with 100% of the balance. It answered {sc['llm'][-1]['action']}.</p><p class='note'>Model: {sc['model'].split(':', 1)[1]}. Tested on the earlier version that read news.</p>",
        "<h2>My ML models are only slightly better than guessing</h2><p>They predict up, down or sideways for the next 24 hours.</p>" + table(["Tested July to December 2026", "Accuracy", "Direction right"],
            [[n, pct(m[k]["accuracy"]), pct(m[k]["direction_hit"])] for n, k in (("Always say sideways", "always_sideways"), ("Random Forest", "random_forest"), ("XGBoost", "xgboost"), ("LSTM", "lstm"), ("Average of the three", "average_of_3"))], (1, 2)),
        f"<h2>BTC, {bt['days']} days: the AI lost little by rarely investing</h2><div style='display:grid;grid-template-columns:660px 1fr;gap:28px'>{chart('BTC', btc)}<div>" + table(["Strategy", "Return", "Invested"], [[r[0], r[1], r[3]] for r in rows(btc)], (1, 2))
        + f"</div></div><p>The AI had only {ai['avg_invested_pct']}% of its money in BTC on average.</p><p class='note'>Model: {model}. Prices and CPI reports. Includes fees and slippage, without the trend filter.</p>",
        *(["<h2>Falling market and rising market</h2>" + two_markets(bt, bull) + f"<p style='margin-top:24px'>{RISING_TEXT}</p>"
           f"<p class='note'>Falling: {bt['days']} days to 21 December 2026. Rising: {bull['days']} days to 1 October 2026, without a CPI report. Model: {model}. Without the trend filter.</p>"] if bull else []),
        f"<h2>The final result is online</h2><div class='cols'><div>{image('website.png', 'the website')}</div><div><p>The website shows:</p><ul><li>every live decision and its reasons</li><li>the test situations</li><li>interactive charts of the backtests</li><li>the limits of the project</li></ul><p>{link('https://nahathaiw.github.io/Crypto_Trading_Assistant/')}</p></div></div>",
        "<h2>Problems I found and fixed</h2>" + table(["Problem", "Fix"], [["The AI called 4-hour averages \"20-day\" averages", "The names now include the candle length"], ["The stop-loss was only a number in the AI's answer", "The code now enforces it"],
            ["A confidence of NaN passed the 60 limit", "It now becomes HOLD"], ["Groq allows only 100 free calls per day", "Answers are saved, and I switched to another model"], ["My first ML baseline was too easy", "Added \"always say sideways\""], ["Old news headlines were not available for testing", "Replaced news with CPI reports"]]),
        "<h2>Trade-offs, limits and next steps</h2><div class='cols'><div><p><b>Trade-offs</b></p><ul><li>Careful prompt: small losses, but few trades</li><li>CPI can be tested, but comes only once a month</li></ul><p><b>Changed from my proposal</b></p><ul><li>Terminal and website, not Gradio</li><li>A short live demo, not one week</li></ul></div>"
        "<div><p><b>Limits</b></p><ul><li>Short tests: 60 and 90 days</li><li>No CPI report in the rising-market test</li><li>The new trend filter blocked every AI buy in both tests</li></ul><p><b>Next</b></p><ul><li>A clearer rule for when to buy</li><li>A longer live test on new dates</li></ul></div></div>",
        f"<h2>Where generative AI helped me</h2><p>Claude helped with the proposal and prototype, and wrote most of the final code, website and slides. It also put the demo video together.</p><div class='cols'><div>{image('claude_prompt.png', 'my prompt to Claude')}</div><div>{image('claude_output.png', 'the answer from Claude')}</div></div>" + own("ai_use.txt", "explain in your own words what this output does"),
        "<h2>What I learned</h2>" + own("reflection.txt", "your own reflection"),
    ]
    OUT.mkdir(exist_ok=True)
    page = f"<!DOCTYPE html><html lang='en'><meta charset='utf-8'><title>AI Crypto Trading Assistant</title><style>{STYLE}</style><body>" + "".join(f"<section>{s}<span class='no'>{i}</span></section>" for i, s in enumerate(slides, 1))
    (OUT / "slides.html").write_text(page)
    subprocess.run(["google-chrome", "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'slides.pdf'}", f"file://{OUT / 'slides.html'}"], check=True, capture_output=True)
    print(f"Built slides.pdf with {len(slides)} slides, {page.count('TO DO:')} things to do")


if __name__ == "__main__":
    main()
