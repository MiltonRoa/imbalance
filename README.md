# Imbalance Bot

This project requires the following environment variables to run:

- `API_KEY` – Binance API key.
- `API_SECRET` – Binance API secret.
- `TELEGRAM_BOT_TOKEN` – Token for the Telegram bot used to send notifications.
- `TELEGRAM_CHAT_ID` – ID of the Telegram chat where messages will be sent.

Set these variables in your environment before running `imbalance.py`.

## Setup

Install the required packages using pip:

```bash
pip install -r requirements.txt
```

Then run the bot with:

```bash
python imbalance.py
```

The 24-hour futures volume used to rank pairs is obtained via
`client.futures_ticker()`, which provides a `quoteVolume` field for each
symbol.

Signals are generated in real time when the 9-period EMA crosses the
26-period EMA on the 1-minute timeframe. A trade is sent only if this
cross aligns with the trend indicated by the 9 and 26 EMAs calculated on
the 5-minute candles (long when EMA₉ > EMA₂₆, short when EMA₉ <
EMA₂₆). Signals are generated only when the 1‑minute candle closes above
or below both EMAs.

To filter out weak trends, the bot also checks the slope of the 5-minute
EMA9. The slope, measured over the last few values, must exceed
`K_SLOPE` times the 5-minute ATR in the direction of the trade. The
`K_SLOPE` parameter (default `0.10`) can be tuned between `0.05` and
`0.15` in `imbalance.py`.

The bot also compares the last `SLOPE_N` EMA₉ values with the previous
`SLOPE_N` values. For a long signal the recent increase must be greater
than the prior one (and vice versa for shorts), enforcing that the
trend is accelerating.

The bot also requires the distance between the 5‑minute EMA₉ and EMA₂₆ to
be within a configurable range. The minimum difference is controlled by
`DIFF_FACTOR` (default `0.6`) and the maximum by `DIFF_FACTOR_MAX` (default
`1.0`). If the separation exceeds the upper limit, the signal is ignored.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
