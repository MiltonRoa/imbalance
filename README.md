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


Al abrir una operación se calculan el `STOP_MARKET` y los objetivos de
beneficio en función de la fortaleza de la tendencia:

```
trend_strength = abs(EMA9_5m - EMA26_5m) / ATR14_5m
```

 - Si `trend_strength ≥ 0.8` (mercado fuerte) se fija `SL = 1.2 × ATR5m` y se
   programan dos `TAKE_PROFIT_MARKET`: `TP1 = 1.0 × ATR5m` y `TP2 = 1.4 × ATR5m`,
   dividiendo la posición en un 60 % y 40 % respectivamente.
 - Si `trend_strength < 0.8` (mercado débil/rango) se utiliza `SL = 1.0 × ATR5m`
   con un único `TP = 1.0 × ATR5m` para el 100 % de la posición.

No se utilizan trailing stops; el SL y los TP se fijan al entrar. Cuando la
posición se cierra por cualquier motivo se cancelan las órdenes restantes
para liberar margen.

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
