# Entry and exit study

## Protocol recorded before running the comparisons

Use hourly BTC and ETH spot bars from the local cache. Form complete UTC four-hour candles. At 04:00 UTC the candidate is long if the mean of the last 20 closes exceeds the 50-close mean. Buy only when flat and exit at the next open when the condition fails. Keep the existing 10% entry size, stop, cooldown, transaction fees and slippage. Carry positions between months within each replay. Mark to market at the end.

Test the following switches alone and together. No threshold grid or retrospective rule selection.

- **Meta** admits an entry if a regularized logistic classifier estimates at least 50% probability that the candidate trade makes money after both fills. Fit separately per coin at each month start on completed hypothetical baseline trades since 2018. Include each daily long opportunity, even when another example would have been held. Exclude missing bars and unfinished labels. Overlapping outcomes are dependent.
- **Trend** admits entries only when price exceeds its 50-day average and that average has risen over the last week.
- **Trail** adds a ratcheting exit three 14-bar average true ranges below the highest completed close since entry. Apply the new stop only on the following bar. Never loosen the standard 5% stop.

Use the previously inspected January 2025 through November 2026 for comparison with earlier work. Check January–December 2024 separately and reserve December 1–20, 2026 as a small recent check. Each period starts flat. Repeat the main period with double fees and slippage. Compare net return and maximum drawdown against the unfiltered rule and cash. Report exposure, entries, exits and paired block intervals. Require positive main returns, improvement over the rule without worse drawdown, and robustness to costs and the earlier year before considering any paper pilot. No automatic deployment. No live orders, LLM calls or new data required.

## Exploratory follow-up recorded after first results

The 50% rule rejected almost everything. In pre-2024 completed BTC opportunities, only 37% were profitable but the average positive trade was much larger than the average loss. Test one alternative, **payoff**. Each month use that coin's historical mean winning and losing returns to derive a break-even probability. Allow the trade when predicted probability exceeds that cutoff. This assumes outcome sizes remain similar, which may fail. Retain the original 50% gate as a negative result.

Add a 5%-size baseline to distinguish lower exposure from better timing. Check 2022 and May–December 2023 separately. The earlier months of 2023 include an incomplete four-hour candle and are excluded to avoid imputation. All comparisons are exploratory. Inspect sensitivity to the daily decision hour by replaying the baseline and simple trend rule at every four-hour boundary. Do not choose the best phase.

The first timing audit found a March data gap still affecting 117 four-hour trend inputs in May. Start the 2023 replay June 1 to allow the entire 57-day warmup. Require complete trend inputs even for the baseline.
