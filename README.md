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
the top of `imbalance.py`.  Smaller values make deeper levels contribute
less to the final imbalance calculation.
