# Imbalance Bot

This project requires the following environment variables to run:

- `API_KEY` – Binance API key.
- `API_SECRET` – Binance API secret.
- `TELEGRAM_BOT_TOKEN` – Token for the Telegram bot used to send notifications.
- `TELEGRAM_CHAT_ID` – ID of the Telegram chat where messages will be sent.

Set these variables in your environment before running `imbalance.py`.

The 24-hour futures volume used to rank pairs is obtained via
`client.futures_ticker()`, which provides a `quoteVolume` field for each
symbol.

## Weight configuration

Order book imbalances use exponentially decaying weights.  The
decay factors can be tuned by editing `BASE_NARROW` and `BASE_WIDE` at
the top of `imbalance.py`.  By default these are `math.exp(-0.5)` and
`math.exp(-0.3)` (≈0.6065 and ≈0.7408), respectively, so deeper levels
contribute less to the final imbalance calculation.
