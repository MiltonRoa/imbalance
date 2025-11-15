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

Signals are generated in real time from the 1‑minute candles. When a candle
closes with enough body (`BODY_RATIO_MIN`), the bot verifies that the EMA₉
 slope (normalized by ATR) points in the direction of the move and that the
close remains near EMA₂₆ (the “anti‑tarde” filter). If those filters pass and
the symbol is not on cooldown, the bot executes the trade.

Upon entry the bot submits a `STOP_MARKET` order and a single take-profit
based on the 5‑minute ATR: both stop and target sit `2.3 × ATR5m` away from
the entry price in opposite directions. There is no scaling out—every trade
closes entirely at that target unless the stop is hit first.


Al abrir una operación se calculan el `STOP_MARKET` y un único objetivo de
beneficio utilizando el ATR de 5 minutos:

- `SL = 2.3 × ATR5m` en contra de la posición.
- `TP = 2.3 × ATR5m` a favor de la posición para el 100 % del tamaño abierto.

No se utilizan trailing stops; el SL y el TP se fijan al entrar. Cuando la
posición se cierra por cualquier motivo se cancelan las órdenes restantes
para liberar margen.

## Debug Dashboard

The debug log now focuses on ATR(5m), the EMA₉ slope and the anti‑tarde
distance so you can see at a glance why a signal passes or fails.

You can display a live dashboard that lists all entries in `active_trades`.
Enable it by setting `DASHBOARD=1` in the environment or by launching the
bot with the `--dashboard` flag:

```bash
DASHBOARD=1 python imbalance.py
# or
python imbalance.py --dashboard
```

The dashboard clears the console every second showing symbol, stop order ID
and the single TP order ID for each active trade.
Regular log messages appear normally when the dashboard is not enabled.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
