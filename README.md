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

Signals are generated in real time when the 1‑minute first derivative
shows a valid pattern – `FIRST_DERIV_COUNT_1M` consecutive values trending
up above zero (long) or trending down below zero (short). Once this trigger
fires, the bot requires that on the 1‑minute chart EMA₉ sits above EMA₂₆ for
longs (below for shorts) and that the 5‑minute EMAs confirm the direction.


The bot also requires the distance between the 5‑minute EMA₉ and EMA₂₆ to
exceed a configurable minimum. This threshold is controlled by
`DIFF_FACTOR` (default `0.6`).

The previous 1‑minute PAE filters have been removed. The strategy now relies
solely on the 5‑minute PAE slope and its trend counter. A trade signal remains
valid only when the 5‑minute PAE slope stays above `SLOPE_THRESHOLD` for
`EMA_TREND_COUNT_5M` consecutive periods (or below for shorts), ensuring that
only sustained momentum passes the filter.

Al abrir una operación se programa un `STOP_MARKET` por debajo (o por
encima) del mínimo o máximo de la vela de entrada ajustado con un 5 % del
ATR. El riesgo se define como la distancia entre el precio de entrada y el
SL, y el `TAKE_PROFIT_MARKET` se coloca automáticamente usando una relación
riesgo/recompensa fija (por defecto `1.5`). No se utilizan trailing stops;
el SL y el TP se fijan al entrar. Cuando la posición se cierra por
cualquier motivo se cancelan las órdenes restantes para liberar margen.

## Debug Dashboard

The debug log now prints the 1‑minute EMA₉ and EMA₂₆ values on every tick.

You can display a live dashboard that lists all entries in `active_trades`.
Enable it by setting `DASHBOARD=1` in the environment or by launching the
bot with the `--dashboard` flag:

```bash
DASHBOARD=1 python imbalance.py
# or
python imbalance.py --dashboard
```

The dashboard clears the console every second showing symbol, stop order ID
and TP order ID for each active trade.
Regular log messages appear normally when the dashboard is not enabled.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
