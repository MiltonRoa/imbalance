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

El bot utiliza un trailing stop interno de Binance. Al abrir una
operación se coloca un `STOP_MARKET` fijo y una orden
`TRAILING_STOP_MARKET` cuyo `activationPrice` se calcula a
`entry_price ± 0.5 × ATR` (según la dirección). Cuando el precio toca esa
zona se cancela el SL fijo y el trailing queda activo con un
`callbackRate` del 0.3 %. La activación ahora se verifica consultando el
estado de la orden `TRAILING_STOP_MARKET` vía API (campo `activateTime`),
garantizando que la orden de stop inicial se cancele únicamente cuando el
trailing esté confirmado por Binance.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
