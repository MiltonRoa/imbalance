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

Signals are generated in real time when the 1‑minute PAE indicator shows
a valid pattern – `NUM_VELAS` consecutive values trending up above zero
(long) or trending down below zero (short). Once this trigger fires, the
bot checks that the 5‑minute EMAs confirm the direction (long when
EMA₉ > EMA₂₆, short when EMA₉ < EMA₂₆).


The bot also requires the distance between the 5‑minute EMA₉ and EMA₂₆ to
exceed a configurable minimum. This threshold is controlled by
`DIFF_FACTOR` (default `0.6`).

El bot utiliza un trailing stop interno de Binance. Al abrir una
operación se coloca un `STOP_MARKET` fijo y una orden
`TRAILING_STOP_MARKET` cuyo `activationPrice` se calcula a
`entry_price ± 0.5 × ATR` (según la dirección). Cuando el precio toca esa
zona se cancela el SL fijo y el trailing queda activo con un
`callbackRate` del 0.3 %. La activación se comprueba consultando la orden
`TRAILING_STOP_MARKET` mediante la API: si `activateTime` es mayor a cero,
si `activatePrice` es distinto de cero o si el `status` dejado por Binance
no es `"NEW"`, el trailing se considera habilitado y se cancela la orden de
stop inicial.

## Debug Dashboard

You can display a live dashboard that lists all entries in `active_trades`.
Enable it by setting `DASHBOARD=1` in the environment or by launching the
bot with the `--dashboard` flag:

```bash
DASHBOARD=1 python imbalance.py
# or
python imbalance.py --dashboard
```

The dashboard clears the console every second showing symbol, trailing order
ID, stop order ID, activation price and whether the trailing stop is active.
Regular log messages appear normally when the dashboard is not enabled.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
