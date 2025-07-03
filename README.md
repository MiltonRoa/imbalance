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


The bot also requires the distance between the 5‑minute EMA₉ and EMA₂₆ to
exceed a configurable minimum. This threshold is controlled by
`DIFF_FACTOR` (default `0.6`).

The Keltner Channel used for confirmation multiplies the 5‑minute ATR by
`KC_ATR_MULT` (default `1.0`) to determine its upper and lower bands.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
