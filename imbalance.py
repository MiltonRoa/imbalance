import asyncio
import json
import time
import math
from decimal import Decimal
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import deque
import os
import sys
import aiohttp
import websockets
from binance import AsyncClient, BinanceAPIException, Client
import logging

# ---- Credenciales ----
# Las credenciales se obtienen de las variables de entorno:
#   API_KEY, API_SECRET, TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID
API_KEY = os.getenv("API_KEY")
API_SECRET = os.getenv("API_SECRET")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

logger = logging.getLogger(__name__)

# ---- Parámetros Permanentes ----
LEVERAGE = 30
RISK_PER_TRADE = Decimal("2")
ANTI_TARDE_THRESHOLD = Decimal("1.3")

FIXED_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "SOLUSDT",
    "MATICUSDT",
    "TRXUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "SHIBUSDT",
    "AVAXUSDT",
    "UNIUSDT",
    "ATOMUSDT",
    "LINKUSDT",
    "XLMUSDT",
    "ETCUSDT",
    "XMRUSDT",
    "BCHUSDT",
    "ALGOUSDT",
    "VETUSDT",
    "ICPUSDT",
    "FILUSDT",
]

# Cada cuánto enviamos ping al WebSocket
WS_PING_INTERVAL = 10
WS_PING_TIMEOUT = 60

# Cada cuánto re-filtramos símbolos (en segundos)
REFILTER_INTERVAL = 3600  # 1 hora

# Después de una señal, esperamos para no volver a entrar en el mismo par
COOLDOWN = 30 * 60  # 30 minutos

# Zona horaria local
LOCAL_TZ = ZoneInfo("America/Asuncion")

# Número de velas iniciales para precargar datos
INIT_CANDLES = 30

# Factor para la distancia mínima entre EMA9 y EMA26 en 5 minutos
# antes de permitir una entrada (Diff5 >= ATR5 × DIFF_FACTOR)
DIFF_FACTOR = Decimal("0.6")

# Periodo de la EMA de 1 minuto usada en el filtro de proximidad al precio
EMA_PERIOD = 9

# Número de períodos para el cálculo del ATR en 5 minutos
ATR_PERIOD = 14

# Tamaño máximo del historial de TR en 1m
TR_HISTORY_1M_MAXLEN = ATR_PERIOD

# Número de velas usadas para calcular la inclinación normalizada de la EMA9
EMA_SLOPE_LOOKBACK = 4

# Umbral mínimo para la inclinación normalizada de la EMA9
EMA_SLOPE_THRESHOLD = Decimal("0.12")


# Número de velas consecutivas para el filtro direccional
# (se usaba para el filtro direccional, pero se eliminó)

BODY_RATIO_MIN = Decimal("0.40")

# Umbral de fortaleza de tendencia utilizado para seleccionar el modo de
# gestión de SL/TP basado en la diferencia de EMAs en 5 minutos.
TREND_STRENGTH_THRESHOLD = Decimal("0.8")

# Intervalo de chequeo para monitorear las órdenes de cierre
ORDER_CHECK_INTERVAL = 1  # Segundos


def count_decimal_places(value: str) -> int:
    """Return the number of decimal places for a numeric string.

    Trailing zeros are ignored so that values like ``"0.0500"`` yield ``2``.
    Using :class:`~decimal.Decimal` ensures the precision is computed
    directly from the original string without floating point artifacts.
    """

    d = Decimal(value)
    return max(0, -d.normalize().as_tuple().exponent)


def wick_filter(open_, high, low, close):
    """Return ``True`` if the candle's body is large enough.

    This helper delegates the actual body ratio calculation to
    :func:`calculate_body_ratio` to keep the logic centralised.  All values
    are treated as :class:`float` so that the behaviour matches that of
    :func:`calculate_body_ratio`.
    """

    body_ratio = calculate_body_ratio(open_, close, high, low)
    return body_ratio >= float(BODY_RATIO_MIN)


def calculate_body_ratio(open_price, close_price, high_price, low_price):
    """Return the body-to-range ratio for a candle.

    All parameters are coerced to :class:`float` so that both this function
    and :func:`wick_filter` operate with consistent types.  The ratio is the
    absolute body size divided by the absolute range; a zero range yields
    ``0.0``.
    """

    open_f = float(open_price)
    close_f = float(close_price)
    high_f = float(high_price)
    low_f = float(low_price)
    rng = abs(high_f - low_f)
    return abs(close_f - open_f) / rng if rng else 0.0


async def place_futures_order_async(
    client,
    bot,
    sym,
    signal,
    entry,
    sl,
    tp1,
    tp2=None,
    trend_strength=None,
    body=None,
    body_ratio=None,
    atr1m=None,
):
    """
    Envía una orden de mercado y programa el `STOP_MARKET` y dos órdenes
    `TAKE_PROFIT_MARKET` utilizando niveles basados en el ATR.
    No se utiliza trailing stop. Cuando la posición se cierra, las órdenes
    pendientes se cancelan. Cumple además
    con:
      • stepSize y minQty  (LOT_SIZE)
      • tickSize           (PRICE_FILTER)
      • minNotional (si existe; en caso contrario se omite)
    """
    now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")

    ts_str = (
        f"{trend_strength:.6f}" if trend_strength is not None else "None"
    )
    print(now_str, "– trend_strength:", ts_str)

    # 1) Notificar a Telegram (si falla, se ignora)
    try:
        async with aiohttp.ClientSession() as session:
            trend_strength_str = (
                f"{trend_strength:.6f}" if trend_strength is not None else "None"
            )
            atr_5m = bot.atr_values.get(sym) if hasattr(bot, "atr_values") else None
            atr_5m_str = (
                f"{atr_5m:.6f}"
                if atr_5m is not None
                else "None"
            )
            body_ratio_str = (
                f"{body_ratio:.6f}" if body_ratio is not None else "None"
            )
            body_ratio_min_str = f"{BODY_RATIO_MIN:.6f}"
            atr1m_str = f"{atr1m:.6f}" if atr1m is not None else "None"
            # Entry se usa como precio de cierre de la vela de 1m
            entry_str = f"{entry:.6f}"
            close1m_str = entry_str

            def _resolve_ema(container_attr, debug_key):
                value = None
                container = getattr(bot, container_attr, None)
                if container is not None and hasattr(container, "get"):
                    value = container.get(sym)
                if value is None:
                    last_debug = getattr(bot, "_last_debug", None)
                    if last_debug and hasattr(last_debug, "get"):
                        symbol_debug = last_debug.get(sym, {})
                        if isinstance(symbol_debug, dict):
                            value = symbol_debug.get(debug_key)
                return value

            ema9_1m_value = _resolve_ema("ema9", "ema9_1m")
            ema26_1m_value = _resolve_ema("ema26", "ema26_1m")

            def _format_ema(value):
                return f"{value:.6f}" if value is not None else "None (missing)"

            ema9_1m_str = _format_ema(ema9_1m_value)
            ema26_1m_str = _format_ema(ema26_1m_value)

            slope_value = None
            slope_limit_value = None
            symbol_debug = None
            last_debug = getattr(bot, "_last_debug", None)
            if last_debug and hasattr(last_debug, "get"):
                candidate_debug = last_debug.get(sym, {})
                if isinstance(candidate_debug, dict):
                    symbol_debug = candidate_debug
                    slope_value = symbol_debug.get("ema9_slope")
                    slope_limit_value = symbol_debug.get("ema9_slope_limit")
            if slope_limit_value is None:
                slope_limit_value = float(EMA_SLOPE_THRESHOLD)
            slope_value_str = (
                f"{slope_value:.6f}" if slope_value is not None else "None"
            )
            slope_limit_str = f"{slope_limit_value:.6f}"

            anti_tarde_distance_value = None
            anti_tarde_threshold_value = float(ANTI_TARDE_THRESHOLD)
            if symbol_debug is not None:
                anti_tarde_distance_value = symbol_debug.get("anti_tarde_distance")
                anti_tarde_threshold_value = symbol_debug.get(
                    "anti_tarde_threshold", anti_tarde_threshold_value
                )
            anti_tarde_dist_str = (
                f"{anti_tarde_distance_value:.6f}"
                if anti_tarde_distance_value is not None
                else "None"
            )
            anti_tarde_threshold_str = f"{anti_tarde_threshold_value:.6f}"

            price_line = (
                f"Entry: {entry_str}  SL: {sl:.6f}  TP1: {tp1:.6f}  TP2: {tp2:.6f}\n"
                if tp2 is not None
                else f"Entry: {entry_str}  SL: {sl:.6f}  TP: {tp1:.6f}\n"
            )

            metrics_line = " | ".join(
                [
                    f"Close1m: {close1m_str}",
                    f"Trend: {trend_strength_str}",
                    f"ATR5m: {atr_5m_str}",
                    f"BodyRatio: {body_ratio_str}/{body_ratio_min_str}",
                    f"ATR1m: {atr1m_str}",
                    f"EMA9_1m: {ema9_1m_str}",
                    f"EMA26_1m: {ema26_1m_str}",
                    f"EMA9Slope: {slope_value_str}/{slope_limit_str}",
                    f"AntiTardeDist: {anti_tarde_dist_str} <= {anti_tarde_threshold_str}",
                ]
            )

            max_retries = 3
            delay = 1
            for attempt in range(max_retries):
                try:
                    response = await session.post(
                        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                        data={
                            "chat_id": TELEGRAM_CHAT_ID,
                            "text": (
                                f"🔔 {signal.upper()} {sym}\n"
                                + price_line
                                + metrics_line
                            ),
                        },
                    )
                    if 200 <= response.status < 300:
                        break
                    else:
                        body = await response.text()
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[ERROR Telegram] Status {response.status}: {body}",
                        )
                except Exception as e:
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        "[ERROR Telegram] No se pudo enviar mensaje, error:",
                        e,
                    )
                if attempt < max_retries - 1:
                    await asyncio.sleep(delay)
                    delay *= 2
            else:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    "[ERROR Telegram] Se agotaron los reintentos",
                )
    except Exception as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "[ERROR Telegram] No se pudo enviar mensaje, error:",
            e,
        )

    # 2) Intentar margen aislado (si falla, seguimos en cross)
    try:
        await client.futures_change_margin_type(symbol=sym, marginType="ISOLATED")
    except BinanceAPIException as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "[INFO] No se pudo cambiar a margen aislado para",
            sym,
            "error:",
            e,
        )

    # 3) Ajustar apalancamiento; si falla, intentamos con el máximo disponible
    leverage_to_use = LEVERAGE
    try:
        await client.futures_change_leverage(symbol=sym, leverage=LEVERAGE)
    except BinanceAPIException as e:
        print(now_str, "– ERROR AL AJUSTAR APALANCAMIENTO (", sym, "):", e)
        # Intentar obtener el apalancamiento máximo permitido para el símbolo
        try:
            brackets = await client.futures_leverage_bracket(symbol=sym)
            max_leverage = brackets[0]["brackets"][0]["initialLeverage"]
            if LEVERAGE > max_leverage:
                print(
                    now_str,
                    f"– Ajustando al apalancamiento máximo {max_leverage} para {sym}",
                )
                await client.futures_change_leverage(symbol=sym, leverage=max_leverage)
                leverage_to_use = max_leverage
            else:
                # Si el error no es por apalancamiento, abortamos
                return False
        except Exception as e2:
            print(
                now_str,
                "– ERROR al obtener o ajustar apalancamiento máximo (",
                sym,
                "):",
                e2,
            )
            return False

    # 4) Calcular notional y raw_qty
    notional = float(
        RISK_PER_TRADE * leverage_to_use
    )  # p.ej. 5 USDT × 40 = 200 USDT nominal
    raw_qty = notional / float(entry)
    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "– Cálculo notional:",
        notional,
        "raw_qty:",
        raw_qty,
    )

    # 5) Obtener filtros del símbolo desde la caché precargada
    filter_info = getattr(bot, "symbol_filters", {}).get(sym)
    if filter_info is None:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"[ERROR] Filtros no encontrados para {sym}",
        )
        return False

    step_size = filter_info["step_size"]
    min_qty = filter_info["min_qty"]
    precision_qty = filter_info["precision_qty"]
    tick_size = filter_info["tick_size"]
    precision_price = filter_info["precision_price"]
    min_notional = filter_info["min_notional"]

    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "– step_size:",
        step_size,
        "min_qty:",
        min_qty,
        "precision_qty:",
        precision_qty,
    )
    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "– tick_size:",
        tick_size,
        "precision_price:",
        precision_price,
    )
    print(datetime.now(LOCAL_TZ).strftime("%H:%M:%S"), "– min_notional:", min_notional)

    # 8) Calcular quantity base y ajustarla a stepSize
    qty = math.floor(raw_qty / step_size) * step_size
    quantity_num = qty
    quantity = f"{quantity_num:.{precision_qty}f}"
    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "– Cantidad inicial formateada (quantity):",
        quantity,
    )

    # 9) Asegurar que quantity >= minQty
    if quantity_num < min_qty:
        quantity_num = min_qty
        quantity = f"{quantity_num:.{precision_qty}f}"
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– Ajuste quantity a min_qty:",
            quantity,
        )

    # 10) Asegurar que (quantity × entry) >= minNotional
    if min_notional > 0:
        nominal = quantity_num * float(entry)
        if nominal < min_notional:
            needed_qty = min_notional / float(entry)
            qty2 = math.floor(needed_qty / step_size) * step_size
            if qty2 < min_qty:
                qty2 = min_qty
            quantity_num = qty2
            quantity = f"{quantity_num:.{precision_qty}f}"
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "– Ajuste quantity por minNotional:",
                quantity,
            )

    # 11) Calcular cantidades parciales para TP1 (30 %) y TP2 (70 %)
    if tp2 is not None:
        if quantity_num < 2 * step_size:
            tp2 = None
            qty_tp1_num = math.floor(quantity_num / step_size) * step_size
            qty_tp2_num = 0.0
        else:
            qty_tp1_num = math.floor((quantity_num * 0.3) / step_size) * step_size
            qty_tp2_num = quantity_num - qty_tp1_num
            qty_tp2_num = math.floor(qty_tp2_num / step_size) * step_size

            if qty_tp1_num < step_size:
                potential_tp1 = step_size
                potential_tp2 = quantity_num - potential_tp1
                if potential_tp2 >= step_size:
                    qty_tp1_num = potential_tp1
                    qty_tp2_num = potential_tp2
                else:
                    tp2 = None
                    qty_tp1_num = quantity_num
                    qty_tp2_num = 0.0
            elif qty_tp2_num < step_size:
                potential_tp2 = step_size
                potential_tp1 = quantity_num - potential_tp2
                if potential_tp1 >= step_size:
                    qty_tp1_num = potential_tp1
                    qty_tp2_num = potential_tp2
                else:
                    tp2 = None
                    qty_tp1_num = quantity_num
                    qty_tp2_num = 0.0
            else:
                remainder = quantity_num - (qty_tp1_num + qty_tp2_num)
                if remainder > 0:
                    qty_tp2_num += remainder
    else:
        qty_tp1_num = math.floor(quantity_num / step_size) * step_size
        qty_tp2_num = 0.0
    qty_tp1 = f"{qty_tp1_num:.{precision_qty}f}"
    qty_tp2 = f"{qty_tp2_num:.{precision_qty}f}"

    if tp2 is not None:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– Reparto 30%/70% (qty TP1/TP2):",
            qty_tp1,
            qty_tp2,
        )

    # 12) Formatear SL y TPs al tickSize correspondiente
    sl_price = f"{sl:.{precision_price}f}"
    tp1_price = f"{tp1:.{precision_price}f}"
    tp2_price = f"{tp2:.{precision_price}f}" if tp2 is not None else None
    if tp2 is not None:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– SL formateado:",
            sl_price,
            "TP1:",
            tp1_price,
            "TP2:",
            tp2_price,
        )
    else:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– SL formateado:",
            sl_price,
            "TP:",
            tp1_price,
        )

    # 13) Enviar orden de mercado (MARKET)
    side_order = Client.SIDE_BUY if signal == "long" else Client.SIDE_SELL
    try:
        await client.futures_create_order(
            symbol=sym, side=side_order, type="MARKET", quantity=quantity
        )
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– MERCADO:",
            signal.upper(),
            sym,
            ", qty=",
            quantity,
        )
    except BinanceAPIException as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– ERROR ORDEN MARKET (",
            sym,
            "):",
            e,
        )
        return False
    except Exception as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– ERROR GENÉRICO MARKET (",
            sym,
            "):",
            e,
        )
        return False

    opposite = Client.SIDE_SELL if signal == "long" else Client.SIDE_BUY

    async def _close_position():
        """Cierra inmediatamente la posición abierta y espera confirmación."""
        try:
            await client.futures_create_order(
                symbol=sym,
                side=opposite,
                type="MARKET",
                quantity=quantity,
                reduceOnly=True,
            )
            for _ in range(5):
                pos = await client.futures_position_information(symbol=sym)
                if not pos:
                    break
                amt = abs(float(pos[0].get("positionAmt", "0")))
                if amt < 1e-8:
                    break
                await asyncio.sleep(ORDER_CHECK_INTERVAL)
        except Exception as err:
            logger.exception("Error al cerrar posición para %s", sym, exc_info=err)

    # 14) Programar SL y TP dentro de una transacción lógica
    trade_info = None
    try:
        sl_order = await client.futures_create_order(
            symbol=sym,
            side=opposite,
            type="STOP_MARKET",
            stopPrice=sl_price,
            closePosition=True,
        )
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"), "– SL programado a", sl_price
        )

        tp_order1 = await client.futures_create_order(
            symbol=sym,
            side=opposite,
            type="TAKE_PROFIT_MARKET",
            stopPrice=tp1_price,
            quantity=qty_tp1,
            reduceOnly=True,
        )
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"– TP1 programado a {tp1_price} qty={qty_tp1}"
        )
        tp_ids = [tp_order1["orderId"]]
        tp1_id = tp_order1["orderId"]
        if tp2 is not None:
            tp_order2 = await client.futures_create_order(
                symbol=sym,
                side=opposite,
                type="TAKE_PROFIT_MARKET",
                stopPrice=tp2_price,
                quantity=qty_tp2,
                reduceOnly=True,
            )
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                f"– TP2 programado a {tp2_price} qty={qty_tp2}"
            )
            tp_ids.append(tp_order2["orderId"])
        if hasattr(bot, "active_trades"):
            trade_info = {
                "close_side": opposite,
                "stop_order_id": sl_order["orderId"],
                "tp_order_ids": tp_ids,
                "tp1_order_id": tp1_id,
                "entry_price": float(f"{entry:.{precision_price}f}"),
                "precision_price": precision_price,
                "moved_be": False,
            }
            bot.active_trades[sym] = trade_info
    except Exception as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– ERROR al programar SL/TP (",
            sym,
            "):",
            e,
        )
        logger.error("Fallo al programar SL/TP para %s", sym, exc_info=e)
        await _close_position()
        return False

    if trade_info is not None:
        asyncio.create_task(bot._monitor_trade(sym))

    return True


class ImbalanceBot:
    def __init__(self, api_key, api_secret, enable_dashboard=False):
        self.api_key = api_key
        self.api_secret = api_secret
        self.symbols = []

        # Bandera para mostrar dashboard
        self.enable_dashboard = enable_dashboard
        self.dashboard_task = None

        # Registro de trades activos por símbolo
        self.active_trades = {}

        # Tareas de órdenes pendientes
        self.pending_orders = set()

        # Timestamp de última señal por símbolo
        self.last_signal_time = {}

        # Entradas activas por timestamp
        self.entradas_activas_por_timestamp = {}

        # Valores de ATR por símbolo
        self.atr_values = {}

        # Volatilidad relativa (ATR % del precio)
        self.atr_pct_values = {}

        # ATR(1m) por símbolo
        self.atr_values_1m = {}

        # Historial de cierres de velas 1m por símbolo
        self.closes_history = {}
        self.high_history = {}
        self.low_history = {}
        # Últimos valores OHLC de vela 5m cerrada
        self.last_oc_5m = {}

        # EMAs para las señales por cruce
        self.ema9 = {}
        self.ema26 = {}
        self.ema50 = {}
        # Historial de EMA9 en 1 minuto para calcular pendientes
        self.ema9_history_1m = {}
        # EMAs en marco temporal de 5 minutos
        self.ema9_5m = {}
        self.ema26_5m = {}
        self.ema50_5m = {}
        self.ema9_5m_hist = {}

        # Historial de True Range para el ATR de 5 minutos
        self.tr_history_5m = {}
        self.prev_close_5m = {}

        # Historial de True Range para ATR de 1 minuto
        self.tr_history_1m = {}
        self.prev_close_1m = {}

        # Filtros de tamaño y precio por símbolo
        self.symbol_filters = {}

        # Referencia al WebSocket para cerrar en el refilter
        self.ws = None

        # Contadores de condiciones para depurar señales
        self.contadores = {
            "ema_alignment": 0,
            "ema_alignment_1m": 0,
            "strong": 0,
            "ema_slope": 0,
            "anti_tarde": 0,
            "all_ok": 0,
            "timestamp": 0,
        }

        # Modo depuración para imprimir detalles de órdenes
        self.debug_order_info = False

        # Últimos valores mostrados en _debug_state por símbolo
        self._last_debug = {}

    def _track_order_task(self, task, sym, now_ts=None):
        """Registra una tarea de orden y limpia al completarse.

        Si la tarea finaliza correctamente y retorna ``True``, se actualiza
        ``last_signal_time[sym]`` con el timestamp proporcionado.
        """
        if task is None:
            return

        self.pending_orders.add(task)

        def _done(t):
            self.pending_orders.discard(t)
            exc = t.exception()
            if exc:
                logger.exception("Error en tarea de orden para %s", sym, exc_info=exc)
            else:
                if now_ts is not None:
                    try:
                        if t.result():
                            self.last_signal_time[sym] = now_ts
                    except Exception as e:
                        logger.exception(
                            "Error al obtener resultado de tarea para %s", sym, exc_info=e
                        )

        task.add_done_callback(_done)

    def reset_counters(self, keys=None):
        """Pone en cero los contadores indicados.

        Si no se especifican claves, solo se reinicia el contador de
        "timestamp" para mantener el total acumulado de los demás
        contadores.
        """
        if keys is None:
            keys = ["timestamp"]

        for k in keys:
            if k in self.contadores:
                self.contadores[k] = 0

    def _log_counters(self, sym):
        """Imprime y reinicia los contadores actuales."""
        c = self.contadores
        print("-" * 40)
        print(
            f"{sym} – Contadores (ts: {c['timestamp']}) | EMAAlign: {c['ema_alignment']} | "
            f"EMAAlign1m: {c['ema_alignment_1m']} | "
            f"Strong: {c['strong']} | "
            f"Slope: {c['ema_slope']} | "
            f"AntiTarde: {c['anti_tarde']} | "
            f"AllOk: {c['all_ok']}"
        )
        print("-" * 40)
        self.reset_counters(["timestamp"])

    def limpiar_entradas_antiguas(self, timestamp_actual, ventana=180000):
        limite = timestamp_actual - ventana
        self.entradas_activas_por_timestamp = {
            ts: syms
            for ts, syms in self.entradas_activas_por_timestamp.items()
            if ts >= limite
        }

    def puede_entrar(self, sym, timestamp_actual, max_entradas=2):
        self.limpiar_entradas_antiguas(timestamp_actual)
        lista = self.entradas_activas_por_timestamp.setdefault(timestamp_actual, [])
        # Evita duplicar símbolos en el mismo timestamp. Si ya existe, no se
        # incrementa el conteo ni se permite otra entrada.
        if sym in lista:
            return False
        if len(lista) < max_entradas:
            lista.append(sym)
            return True
        return False


    def _debug_state(
        self,
        sym,
        close_price=None,
        open_price=None,
        high_val=None,
        low_val=None,
        ema9_1m=None,
        ema26_1m=None,
        ema9_slope=None,
        ema9_slope_limit=None,
    ):
        """Imprime los valores actuales de los indicadores principales."""
        previous_values = self._last_debug.get(sym, {})
        if close_price is None:
            close_price = previous_values.get("close_price")
        if open_price is None:
            open_price = previous_values.get("open_price")
        if high_val is None:
            high_val = previous_values.get("high_val")
        if low_val is None:
            low_val = previous_values.get("low_val")
        if ema9_1m is None:
            ema9_1m = previous_values.get("ema9_1m")
        if ema26_1m is None:
            ema26_1m = previous_values.get("ema26_1m")
        if ema9_slope is None:
            ema9_slope = previous_values.get("ema9_slope")
        if ema9_slope_limit is None:
            ema9_slope_limit = previous_values.get("ema9_slope_limit")
        if ema9_slope_limit is None:
            ema9_slope_limit = float(EMA_SLOPE_THRESHOLD)

        open_5m = previous_values.get("open_5m")
        close_5m = previous_values.get("close_5m")
        high_5m = previous_values.get("high_5m")
        low_5m = previous_values.get("low_5m")

        ema9_5 = self.ema9_5m.get(sym)
        ema26_5 = self.ema26_5m.get(sym)
        atr_5m = self.atr_values.get(sym, 0)
        ema_gap = (
            abs(ema9_5 - ema26_5)
            if ema9_5 is not None and ema26_5 is not None
            else None
        )
        trend_strength = (
            ema_gap / atr_5m if ema_gap is not None and atr_5m > 0 else None
        )
        trend_strength_str = (
            f"{trend_strength:.6f}" if trend_strength is not None else "None"
        )

        ema_alignment_state = None
        if ema9_5 is not None and ema26_5 is not None:
            if ema9_5 > ema26_5:
                ema_alignment_state = "bullish"
            elif ema9_5 < ema26_5:
                ema_alignment_state = "bearish"
            else:
                ema_alignment_state = "flat"

        updated_values = {
            "trend_strength": trend_strength,
            "atr_5m": atr_5m,
        }
        if ema_alignment_state is not None:
            updated_values["ema_alignment_state"] = ema_alignment_state
        if ema9_1m is not None:
            updated_values["ema9_1m"] = ema9_1m
        if ema26_1m is not None:
            updated_values["ema26_1m"] = ema26_1m
        if ema9_slope is not None:
            updated_values["ema9_slope"] = ema9_slope
        if ema9_slope_limit is not None:
            updated_values["ema9_slope_limit"] = ema9_slope_limit

        last = {**previous_values, **updated_values}

        body = last.get("body")
        body_ratio = last.get("body_ratio")
        if (
            close_price is not None
            and open_price is not None
            and high_val is not None
            and low_val is not None
        ):
            body = close_price - open_price
            rng = abs(high_val - low_val)
            body_ratio = (
                Decimal(abs(close_price - open_price) / rng)
                if rng
                else Decimal("0")
            )
            updates = {
                "close_price": close_price,
                "open_price": open_price,
                "high_val": high_val,
                "low_val": low_val,
                "body": body,
                "body_ratio": body_ratio,
            }
            if ema9_1m is not None:
                updates["ema9_1m"] = ema9_1m
            if ema26_1m is not None:
                updates["ema26_1m"] = ema26_1m
            if ema9_slope is not None:
                updates["ema9_slope"] = ema9_slope
            if ema9_slope_limit is not None:
                updates["ema9_slope_limit"] = ema9_slope_limit
            last.update(updates)

        self._last_debug[sym] = last

        body_ratio_str = (
            f"{body_ratio:.6f}" if body_ratio is not None else "None"
        )
        close_str = f"{close_price:.6f}" if close_price is not None else "None"

        ema9_1m_str = f"{ema9_1m:.6f}" if ema9_1m is not None else "None"
        ema26_1m_str = f"{ema26_1m:.6f}" if ema26_1m is not None else "None"
        ema9_slope_str = (
            f"{ema9_slope:.6f}" if ema9_slope is not None else "None"
        )
        ema9_slope_limit_str = (
            f"{ema9_slope_limit:.6f}" if ema9_slope_limit is not None else "None"
        )
        anti_tarde_distance = last.get("anti_tarde_distance")
        anti_tarde_threshold_value = last.get(
            "anti_tarde_threshold", float(ANTI_TARDE_THRESHOLD)
        )
        anti_tarde_distance_str = (
            f"{anti_tarde_distance:.6f}"
            if anti_tarde_distance is not None
            else "None"
        )
        anti_tarde_threshold_str = (
            f"{anti_tarde_threshold_value:.6f}"
            if anti_tarde_threshold_value is not None
            else f"{float(ANTI_TARDE_THRESHOLD):.6f}"
        )

        atr_5m_str = f"{atr_5m:.6f}"
        ema_alignment_ok = last.get("ema_alignment")
        direction = last.get("direction")
        ema_alignment_state = last.get("ema_alignment_state")
        if ema_alignment_state is None:
            ema_alignment_str = "None"
        else:
            status = None
            if ema_alignment_ok is not None:
                status = "ok" if ema_alignment_ok else "mismatch"
            if status and direction:
                ema_alignment_str = f"{ema_alignment_state} ({status} for {direction})"
            elif status:
                ema_alignment_str = f"{ema_alignment_state} ({status})"
            else:
                ema_alignment_str = ema_alignment_state

        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"[DEBUG_reader] Close1m: {close_str} "
            f"ATR5m: {atr_5m_str} "
            f"Trend: {trend_strength_str} "
            f"EMA9_1m: {ema9_1m_str} "
            f"EMA26_1m: {ema26_1m_str} "
            f"EMA9Slope: {ema9_slope_str}/{ema9_slope_limit_str} "
            f"EMAAlign: {ema_alignment_str} "
            f"BodyRatio: {body_ratio_str}/{BODY_RATIO_MIN:.6f} "
            f"AntiTardeDist: {anti_tarde_distance_str} <= {anti_tarde_threshold_str} "
        )

    async def _monitor_trade(self, sym):
        """Monitorea la posición y cancela las órdenes de cierre cuando se cierra."""
        while sym in self.active_trades:
            trade = self.active_trades.get(sym)
            await asyncio.sleep(ORDER_CHECK_INTERVAL)
            if trade is None:
                continue

            # Verificar si se debe mover el SL a break-even
            tp1_id = trade.get("tp1_order_id")
            if tp1_id and not trade.get("moved_be"):
                try:
                    tp1_info = await self.client.futures_get_order(symbol=sym, orderId=tp1_id)
                    if tp1_info and tp1_info.get("status") == "FILLED":
                        # Cancelar el SL anterior
                        stop_id = trade.get("stop_order_id")
                        if stop_id:
                            try:
                                await self.client.futures_cancel_order(symbol=sym, orderId=stop_id)
                            except Exception as e:
                                print(
                                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                    f"[ERROR monitor] Cancelando SL previo de {sym}:",
                                    e,
                                )
                        # Programar nuevo SL en break-even
                        be_price = float(
                            f"{trade['entry_price']:.{trade.get('precision_price', 8)}f}"
                        )
                        try:
                            new_sl = await self.client.futures_create_order(
                                symbol=sym,
                                side=trade.get("close_side"),
                                type="STOP_MARKET",
                                stopPrice=f"{be_price}",
                                closePosition=True,
                            )
                            trade["stop_order_id"] = new_sl.get("orderId")
                            trade["moved_be"] = True
                            print(
                                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                f"[INFO] SL movido a BE {be_price} para {sym}",
                            )
                        except Exception as e:
                            print(
                                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                f"[ERROR monitor] No se pudo mover SL a BE para {sym}:",
                                e,
                            )
                except Exception as e:
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[ERROR monitor] No se pudo obtener estado de TP1 {sym}:",
                        e,
                    )

            # Verificar si la posición sigue abierta
            try:
                pos_info = await self.client.futures_position_information(symbol=sym)
                if isinstance(pos_info, list):
                    pos_entry = next(
                        (p for p in pos_info if float(p.get("positionAmt", 0)) != 0),
                        None,
                    )
                else:
                    pos_entry = (
                        pos_info if float(pos_info.get("positionAmt", 0)) != 0 else None
                    )
                position_amt = float(pos_entry["positionAmt"]) if pos_entry else 0.0
            except Exception as e:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[ERROR monitor] No se pudo obtener posicion de {sym}:",
                    e,
                )
                continue

            if position_amt == 0:
                # Cancelar las órdenes reduce-only que pudieran quedar activas
                stop_id = trade.get("stop_order_id")
                if stop_id:
                    try:
                        await self.client.futures_cancel_order(
                            symbol=sym,
                            orderId=stop_id,
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[INFO] Orden STOP {stop_id} cancelada para {sym}",
                        )
                    except Exception as e:
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[ERROR monitor] Cancelando STOP restante de {sym}:",
                            e,
                        )

                tp_ids = trade.get("tp_order_ids", [])
                for tp_id in tp_ids:
                    try:
                        await self.client.futures_cancel_order(
                            symbol=sym,
                            orderId=tp_id,
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[INFO] Orden TP {tp_id} cancelada para {sym}",
                        )
                    except Exception as e:
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[ERROR monitor] Cancelando TP restante de {sym}:",
                            e,
                        )

                self.active_trades.pop(sym, None)
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[INFO] Trade cerrado para {sym}",
                )
                break

    async def _cache_symbol_filters(self):
        """Carga en memoria los filtros de lote y precio para cada símbolo."""
        try:
            info = await self.client.futures_exchange_info()
        except Exception as e:
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "[ERROR] No se pudo obtener exchange_info:",
                e,
            )
            return

        for s in info.get("symbols", []):
            try:
                filters = s.get("filters", [])
                lot = next(f for f in filters if f["filterType"] == "LOT_SIZE")
                price = next(f for f in filters if f["filterType"] == "PRICE_FILTER")
                min_notional_filter = next(
                    (f for f in filters if f["filterType"] == "MIN_NOTIONAL"),
                    None,
                )
                if min_notional_filter:
                    min_notional = float(
                        min_notional_filter.get("minNotional")
                        or min_notional_filter.get("notional")
                        or 0
                    )
                else:
                    min_notional = 0.0

                step_str = lot["stepSize"]
                tick_str = price["tickSize"]
                step = float(step_str)
                tick = float(tick_str)
                self.symbol_filters[s["symbol"]] = {
                    "step_size": step,
                    "min_qty": float(lot["minQty"]),
                    "precision_qty": count_decimal_places(step_str),
                    "tick_size": tick,
                    "precision_price": count_decimal_places(tick_str),
                    "min_notional": min_notional,
                }
            except Exception as e:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[ERROR] Procesando filtros de {s.get('symbol')}:",
                    e,
                )

        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"[INIT] Filtros cargados: {len(self.symbol_filters)} símbolos",
        )

    async def start(self):
        """
        1) Crea cliente asíncrono de Binance Futures
        2) Inicializa símbolos (por ATR)
        3) Lanza tarea periódica de refiltrado cada REFILTER_INTERVAL
        4) Abre WebSocket suscribiéndose a:
           - {sym}@kline_1m
           - {sym}@kline_5m
        5) Ejecuta _reader(ws) para procesar las velas
        6) Si el WebSocket cierra, se reconecta con nuevos símbolos
        """
        self.client = await AsyncClient.create(self.api_key, self.api_secret)

        await self._cache_symbol_filters()
        await self._init_symbols()
        asyncio.create_task(self._periodic_refilter())

        if self.enable_dashboard:
            self.dashboard_task = asyncio.create_task(self._dashboard_loop())

        while True:
            # Construir URI del WebSocket con velas de 1 y 5 minutos
            streams = []
            for s in self.symbols:
                sl = s.lower()
                streams.append(f"{sl}@kline_1m")
                streams.append(f"{sl}@kline_5m")
            uri = "wss://fstream.binance.com/stream?streams=" + "/".join(streams)
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "[DEBUG] URI:",
                uri,
                "Symbols:",
                self.symbols,
            )

            try:
                async with websockets.connect(
                    uri, ping_interval=WS_PING_INTERVAL, ping_timeout=WS_PING_TIMEOUT
                ) as ws:
                    # ⚡ ADDED: almacenar la referencia al WebSocket
                    self.ws = ws  # ⚡ ADDED

                    await self._reader(ws)

            except (
                asyncio.CancelledError,
                websockets.exceptions.ConnectionClosedError,
            ) as e:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    "[INFO] Conexión cerrada o tarea cancelada; reintentando en 5 segundos. Error:",
                    e,
                )
                await asyncio.sleep(5)
            except KeyboardInterrupt:
                print(
                    "\n",
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    "[INFO] Detenido por el usuario (Ctrl+C).",
                )
                break
            except Exception as e:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    "[ERROR] WebSocket u otro error:",
                    e,
                )
                await asyncio.sleep(5)

        try:
            await self.client.close_connection()
        except Exception as e:
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "[INFO] Error al cerrar conexión:",
                e,
            )
        print(datetime.now(LOCAL_TZ).strftime("%H:%M:%S"), "[INFO] Bot finalizado.")

        if self.dashboard_task:
            self.dashboard_task.cancel()
            try:
                await self.dashboard_task
            except asyncio.CancelledError:
                pass

    async def _init_symbols(self):
        """
        1) Tomar una lista fija de símbolos y validarla contra los filtros.
        2) Calcular ATR(5 min) para cada símbolo resultante.
        3) Inicializar estructuras para cada símbolo final.
        """
        # Reiniciar contadores cada vez que se filtran símbolos
        self.contadores = {
            "ema_alignment": 0,
            "ema_alignment_1m": 0,
            "strong": 0,
            "ema_slope": 0,
            "anti_tarde": 0,
            "all_ok": 0,
            "timestamp": 0,
        }
        # 1) Partir de la lista fija y quedarnos únicamente con símbolos
        #    para los que se hayan cargado filtros previamente.
        seen = set()
        ordered_symbols = []
        for sym in FIXED_SYMBOLS:
            if sym not in seen:
                ordered_symbols.append(sym)
                seen.add(sym)

        available_symbols = [
            sym for sym in ordered_symbols if sym in self.symbol_filters
        ]
        missing_symbols = [
            sym for sym in ordered_symbols if sym not in self.symbol_filters
        ]
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"[INIT] Usando lista fija de símbolos ({len(available_symbols)}/{len(ordered_symbols)})",
        )
        if missing_symbols:
            missing_str = ", ".join(missing_symbols)
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "[INIT] Filtros faltantes para:",
                missing_str,
            )

        # 2) Calcular ATR(5 min) para cada símbolo. Se guarda el ATR absoluto
        #    para uso posterior (SL/TP) y el ATR relativo para métricas internas
        self.atr_values = {}
        self.atr_pct_values = {}
        tr_history_tmp = {}
        prev_close_tmp = {}
        tr_history_1m_tmp = {}
        prev_close_1m_tmp = {}
        atr_1m_tmp = {}
        ema9_history_tmp = {}
        for sym in available_symbols:
            klines = await self.client.futures_klines(
                symbol=sym, interval="5m", limit=60
            )
            trs = []
            for candle, prev in zip(klines[1:], klines[:-1]):
                high = float(candle[2])
                low = float(candle[3])
                prev_close = float(prev[4])
                tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
                trs.append(tr)
            atr_abs = (
                (sum(trs[-ATR_PERIOD:]) / ATR_PERIOD) if len(trs) >= ATR_PERIOD else 0.0
            )
            close_price = float(klines[-1][4])
            atr_pct = atr_abs / close_price if close_price else 0.0
            self.atr_values[sym] = atr_abs
            self.atr_pct_values[sym] = atr_pct
            tr_history_tmp[sym] = deque(trs[-ATR_PERIOD:], maxlen=ATR_PERIOD)
            prev_close_tmp[sym] = close_price

            # Calcular EMAs de 5 minutos
            closes5 = [float(c[4]) for c in klines]
            ema9_5m = None
            ema26_5m = None
            ema50_5m = None
            ema26_tmp = None
            ema50_tmp = None
            ema9_seq = []
            if len(closes5) >= 9:
                ema9_tmp = sum(closes5[:9]) / 9
                ema9_seq.append(ema9_tmp)
                start_idx = 9
                if len(closes5) >= 26:
                    for price in closes5[9:26]:
                        ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                        ema9_seq.append(ema9_tmp)
                    ema26_tmp = sum(closes5[:26]) / 26
                    start_idx = 26
                    if len(closes5) >= 50:
                        for price in closes5[26:50]:
                            ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                            ema9_seq.append(ema9_tmp)
                            ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                        ema50_tmp = sum(closes5[:50]) / 50
                        start_idx = 50
                for price in closes5[start_idx:]:
                    ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                    ema9_seq.append(ema9_tmp)
                    if ema26_tmp is not None:
                        ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                    if ema50_tmp is not None:
                        ema50_tmp = price * (2 / 51) + ema50_tmp * (1 - 2 / 51)
                ema9_5m = ema9_tmp
                ema26_5m = ema26_tmp
                ema50_5m = ema50_tmp
            self.ema9_5m[sym] = ema9_5m
            self.ema26_5m[sym] = ema26_5m
            self.ema50_5m[sym] = ema50_5m
            if ema9_seq:
                hist_values = ema9_seq[-2:]
                self.ema9_5m_hist[sym] = deque(hist_values, maxlen=2)
            else:
                self.ema9_5m_hist[sym] = deque(maxlen=2)

        # 3) Mantener el orden original definido en FIXED_SYMBOLS
        self.symbols = list(available_symbols)
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "[INIT] Símbolos iniciales (orden fijo):",
            self.symbols,
        )

        # Guardar historial de TR y último cierre de 5m solo para los símbolos seleccionados
        self.tr_history_5m = {
            s: tr_history_tmp.get(s, deque(maxlen=ATR_PERIOD)) for s in self.symbols
        }
        self.prev_close_5m = {s: prev_close_tmp.get(s) for s in self.symbols}
        self.ema50_5m = {s: self.ema50_5m.get(s) for s in self.symbols}
        self.ema9_5m_hist = {
            s: self.ema9_5m_hist.get(s, deque(maxlen=2)) for s in self.symbols
        }
        self.ema50 = {s: self.ema50.get(s) for s in self.symbols}

        # 4) Inicializar estructuras por símbolo
        for s in self.symbols:
            self.last_signal_time[s] = 0
            self.closes_history[s] = deque(maxlen=INIT_CANDLES)
            self.high_history[s] = deque(maxlen=INIT_CANDLES)
            self.low_history[s] = deque(maxlen=INIT_CANDLES)
            self.ema9[s] = None
            self.ema26[s] = None
            self.ema50[s] = None

        # 5) Precargar historiales, EMAs y ATR(1m)
        valid_symbols = []
        for s in self.symbols:
            try:
                success = False
                trs_1m = []
                prev_close1m = None
                for attempt in range(2):
                    klines = await self.client.futures_klines(
                        symbol=s, interval="1m", limit=INIT_CANDLES
                    )
                    # Reiniciar listas para cada intento
                    self.closes_history[s].clear()
                    self.high_history[s].clear()
                    self.low_history[s].clear()
                    trs_1m = []
                    prev_close1m = None
                    for candle in klines:
                        high_v = float(candle[2])
                        low_v = float(candle[3])
                        close_v = float(candle[4])
                        self.closes_history[s].append(close_v)
                        self.high_history[s].append(high_v)
                        self.low_history[s].append(low_v)
                        if prev_close1m is not None:
                            tr = max(
                                high_v - low_v,
                                abs(high_v - prev_close1m),
                                abs(low_v - prev_close1m),
                            )
                        else:
                            tr = high_v - low_v
                        trs_1m.append(tr)
                        prev_close1m = close_v

                    klines_5m = await self.client.futures_klines(
                        symbol=s, interval="5m", limit=3
                    )
                    now_ms = int(time.time() * 1000)
                    closed_5m = [k for k in klines_5m if int(k[6]) <= now_ms]
                    if closed_5m:
                        last5 = closed_5m[-1]
                        open5 = float(last5[1])
                        close5 = float(last5[4])
                        high5 = float(last5[2])
                        low5 = float(last5[3])
                        self.last_oc_5m[s] = {
                            "open": open5,
                            "close": close5,
                            "high": high5,
                            "low": low5,
                        }
                        self._last_debug.setdefault(s, {}).update(
                            {
                                "open_5m": open5,
                                "close_5m": close5,
                                "high_5m": high5,
                                "low_5m": low5,
                            }
                        )

                    if len(self.high_history[s]) >= 5 and len(self.low_history[s]) >= 5:
                        success = True
                        break

                if not success:
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[INIT] Datos insuficientes para {s}, descartando",
                    )
                    continue

                hist1m = deque(
                    trs_1m[-TR_HISTORY_1M_MAXLEN:], maxlen=TR_HISTORY_1M_MAXLEN
                )
                tr_history_1m_tmp[s] = hist1m
                prev_close_1m_tmp[s] = prev_close1m
                atr_1m_tmp[s] = sum(hist1m) / len(hist1m) if hist1m else 0.0

                closes = list(self.closes_history[s])

                ema9_tmp = None
                ema26_tmp = None
                ema50_tmp = None
                if len(closes) >= EMA_PERIOD:
                    ema9_tmp = sum(closes[:EMA_PERIOD]) / EMA_PERIOD
                    start_idx = EMA_PERIOD
                    if len(closes) >= 26:
                        for price in closes[EMA_PERIOD:26]:
                            ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                        ema26_tmp = sum(closes[:26]) / 26
                        start_idx = 26
                        if len(closes) >= 50:
                            for price in closes[26:50]:
                                ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                                ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                            ema50_tmp = sum(closes[:50]) / 50
                            start_idx = 50
                    for price in closes[start_idx:]:
                        ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                        if ema26_tmp is not None:
                            ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                        if ema50_tmp is not None:
                            ema50_tmp = price * (2 / 51) + ema50_tmp * (1 - 2 / 51)

                ema9_history_vals = []
                if len(closes) >= EMA_PERIOD:
                    multiplier_ema9 = 2 / (EMA_PERIOD + 1)
                    ema_calc = sum(closes[:EMA_PERIOD]) / EMA_PERIOD
                    ema9_history_vals.append(ema_calc)
                    for price in closes[EMA_PERIOD:]:
                        ema_calc = price * multiplier_ema9 + ema_calc * (1 - multiplier_ema9)
                        ema9_history_vals.append(ema_calc)
                ema9_history_tmp[s] = deque(
                    ema9_history_vals[-(EMA_SLOPE_LOOKBACK + 1):],
                    maxlen=EMA_SLOPE_LOOKBACK + 1,
                )

                self.ema9[s] = ema9_tmp
                self.ema26[s] = ema26_tmp
                self.ema50[s] = ema50_tmp

                valid_symbols.append(s)

            except Exception as e:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[ERROR] Al precargar datos de {s}:",
                    e,
                )

        # Actualizar la lista de símbolos válidos y limpiar estructuras
        self.symbols = valid_symbols
        self.last_signal_time = {
            s: self.last_signal_time.get(s, 0) for s in self.symbols
        }
        self.closes_history = {
            s: self.closes_history.get(s, deque(maxlen=INIT_CANDLES))
            for s in self.symbols
        }
        self.high_history = {
            s: self.high_history.get(s, deque(maxlen=INIT_CANDLES))
            for s in self.symbols
        }
        self.low_history = {
            s: self.low_history.get(s, deque(maxlen=INIT_CANDLES)) for s in self.symbols
        }

        self.ema9 = {s: self.ema9.get(s) for s in self.symbols}
        self.ema26 = {s: self.ema26.get(s) for s in self.symbols}
        self.ema50 = {s: self.ema50.get(s) for s in self.symbols}

        self.ema9_history_1m = {
            s: ema9_history_tmp.get(s, deque(maxlen=EMA_SLOPE_LOOKBACK + 1))
            for s in self.symbols
        }

        self.tr_history_1m = {
            s: tr_history_1m_tmp.get(s, deque(maxlen=TR_HISTORY_1M_MAXLEN))
            for s in self.symbols
        }

        self.prev_close_1m = {s: prev_close_1m_tmp.get(s) for s in self.symbols}
        self.atr_values_1m = {s: atr_1m_tmp.get(s, 0.0) for s in self.symbols}

        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– Pares seleccionados:",
            self.symbols,
        )

    async def _periodic_refilter(self):
        """
        Cada REFILTER_INTERVAL segundos, vuelve a correr _init_symbols()
        y cierra el WebSocket activo para reconectar con nuevos símbolos.
        """
        while True:
            await asyncio.sleep(REFILTER_INTERVAL)
            ts_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")
            print(ts_str, "– Refiltrando pares... Símbolos actuales:", self.symbols)
            await self._init_symbols()
            # ⚡ ADDED: cerrar el WebSocket para reconectar
            if self.ws:
                await self.ws.close()  # ⚡ ADDED

    async def _dashboard_loop(self):
        """Muestra un resumen en consola de los trades activos."""
        while True:
            # Limpiar pantalla
            os.system("cls" if os.name == "nt" else "clear")
            print("Active Trades")
            print("-" * 60)
            for sym, t in self.active_trades.items():
                print(
                    f"{sym:<10} "
                    f"TPIDs: {','.join(str(x) for x in t.get('tp_order_ids', []))} "
                    f"StopID: {t.get('stop_order_id')} "
                )
            print("\nPress Ctrl+C to exit")
            await asyncio.sleep(1)

    async def _reader(self, ws):
        """
        Lee los mensajes del WebSocket de velas y procesa cada vela de 1 minuto
        cerrada, evaluando los filtros de cuerpo, EMAs y posición en rango para
        decidir si dispara una entrada.
        """
        async for msg_str in ws:
            msg = json.loads(msg_str)
            stream = msg.get("stream", "")
            data = msg.get("data", {})
            sym = stream.split("@")[0].upper()

            # ——— Impresión de depuración cada vez que llega un paquete ———
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                "[DEBUG_reader] Stream recibido:",
                stream,
            )

            if f"@kline_1m" in stream:
                k = data.get("k", {})
                close_price = float(k.get("c", 0))
                open_val = float(k.get("o", 0))
                high_val = float(k.get("h", 0))
                low_val = float(k.get("l", 0))
                close_time = int(k.get("T", 0))
                is_closed = k.get("x", False)

                required = EMA_PERIOD
                ema9_tmp = None
                ema26_tmp = None
                ema50_tmp = None
                if len(self.closes_history[sym]) >= required:
                    prev_ema9 = self.ema9.get(sym)
                    prev_ema26 = self.ema26.get(sym)
                    prev_ema50 = self.ema50.get(sym)
                    if prev_ema9 is None:
                        prev_ema9 = (
                            sum(list(self.closes_history[sym])[-EMA_PERIOD:])
                            / EMA_PERIOD
                        )
                    if prev_ema26 is None and len(self.closes_history[sym]) >= 26:
                        prev_ema26 = sum(list(self.closes_history[sym])[-26:]) / 26
                    ema9_tmp = close_price * (2 / 10) + prev_ema9 * (1 - 2 / 10)
                    if prev_ema26 is not None:
                        ema26_tmp = close_price * (2 / 27) + prev_ema26 * (1 - 2 / 27)
                    ema50_tmp = (
                        close_price
                        if prev_ema50 is None
                        else close_price * (2 / 51) + prev_ema50 * (1 - 2 / 51)
                    )

                if not is_closed:
                    self._debug_state(
                        sym,
                        close_price=close_price,
                        open_price=open_val,
                        high_val=high_val,
                        low_val=low_val,
                        ema9_1m=ema9_tmp,
                        ema26_1m=ema26_tmp,
                    )

                if len(self.closes_history[sym]) >= required:
                    now_ts = time.time()

                    if is_closed:
                        self.closes_history[sym].append(close_price)
                        self.high_history[sym].append(high_val)
                        self.low_history[sym].append(low_val)

                        prev_close1m = self.prev_close_1m.get(sym)
                        if prev_close1m is not None:
                            tr = max(
                                high_val - low_val,
                                abs(high_val - prev_close1m),
                                abs(low_val - prev_close1m),
                            )
                        else:
                            tr = high_val - low_val
                        hist1m = self.tr_history_1m.setdefault(
                            sym, deque(maxlen=TR_HISTORY_1M_MAXLEN)
                        )
                        hist1m.append(tr)

                        atr_1m = sum(hist1m) / len(hist1m) if hist1m else 0.0
                        self.atr_values_1m[sym] = atr_1m
                        self.prev_close_1m[sym] = close_price

                        ema26_for_distance = (
                            ema26_tmp
                            if ema26_tmp is not None
                            else self.ema26.get(sym)
                        )
                        anti_tarde_threshold_value = float(ANTI_TARDE_THRESHOLD)
                        anti_tarde_distance = None
                        passed_anti_tarde = False
                        if atr_1m > 0 and ema26_for_distance is not None:
                            anti_tarde_distance = (
                                abs(close_price - ema26_for_distance) / atr_1m
                            )
                            passed_anti_tarde = (
                                anti_tarde_distance <= anti_tarde_threshold_value
                            )

                        debug_entry = self._last_debug.setdefault(sym, {})
                        debug_entry.update(
                            {
                                "anti_tarde_distance": anti_tarde_distance,
                                "anti_tarde_threshold": anti_tarde_threshold_value,
                                "passed_anti_tarde": passed_anti_tarde,
                            }
                        )

                        ema9_slope = None
                        ema9_history = self.ema9_history_1m.setdefault(
                            sym, deque(maxlen=EMA_SLOPE_LOOKBACK + 1)
                        )
                        if ema9_tmp is not None:
                            ema9_history.append(ema9_tmp)
                            if (
                                atr_1m > 0
                                and len(ema9_history) >= EMA_SLOPE_LOOKBACK + 1
                            ):
                                ema9_slope = (
                                    ema9_history[-1] - ema9_history[0]
                                ) / (EMA_SLOPE_LOOKBACK * atr_1m)

                        body = close_price - open_val
                        if body > 0:
                            direction = "long"
                        elif body < 0:
                            direction = "short"
                        else:
                            direction = None

                        slope_threshold = float(EMA_SLOPE_THRESHOLD)
                        slope_limit = slope_threshold
                        if direction == "short":
                            slope_limit = -slope_threshold

                        passed_ema_slope = False
                        if ema9_slope is not None:
                            if direction == "long":
                                passed_ema_slope = ema9_slope >= slope_threshold
                            elif direction == "short":
                                passed_ema_slope = ema9_slope <= -slope_threshold

                        try:
                            self._debug_state(
                                sym,
                                close_price=close_price,
                                open_price=open_val,
                                high_val=high_val,
                                low_val=low_val,
                                ema9_1m=ema9_tmp,
                                ema26_1m=ema26_tmp,
                                ema9_slope=ema9_slope,
                                ema9_slope_limit=slope_limit,
                            )
                        except TypeError:
                            self._debug_state(
                                sym,
                                close_price=close_price,
                                open_price=open_val,
                                high_val=high_val,
                                low_val=low_val,
                                ema9_1m=ema9_tmp,
                                ema26_1m=ema26_tmp,
                            )

                        self.ema9[sym] = ema9_tmp
                        self.ema26[sym] = ema26_tmp
                        self.ema50[sym] = ema50_tmp

                        ema_alignment_1m_state = None
                        if (
                            ema9_tmp is not None
                            and ema26_tmp is not None
                        ):
                            if ema9_tmp > ema26_tmp:
                                ema_alignment_1m_state = "bullish"
                            elif ema9_tmp < ema26_tmp:
                                ema_alignment_1m_state = "bearish"
                            else:
                                ema_alignment_1m_state = "flat"

                        passed_ema_1m = False
                        if direction == "long" and ema_alignment_1m_state == "bullish":
                            passed_ema_1m = True
                        elif direction == "short" and ema_alignment_1m_state == "bearish":
                            passed_ema_1m = True

                        debug_entry = self._last_debug.setdefault(sym, {})
                        if ema_alignment_1m_state is not None:
                            debug_entry["ema_alignment_1m_state"] = (
                                ema_alignment_1m_state
                            )
                        if direction is not None or ema_alignment_1m_state is not None:
                            debug_entry["ema_alignment_1m"] = passed_ema_1m

                        debug_entry["ema9_slope"] = ema9_slope
                        debug_entry["ema9_slope_limit"] = slope_limit
                        debug_entry["ema9_slope_passed"] = passed_ema_slope

                        open_val = float(k.get("o", 0))
                        rng = abs(high_val - low_val)
                        body_ratio = (
                            Decimal(abs(close_price - open_val) / rng)
                            if rng
                            else Decimal("0")
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            "[DEBUG_reader]   → Vela 1m cerrada para",
                            sym,
                            ", Close:",
                            close_price,
                            ", High:",
                            high_val,
                            ", Low:",
                            low_val,
                            ", ema9:",
                            f"{ema9_tmp:.6f}",
                            ", ratio:",
                            f"{body_ratio:.6f}",
                            ", lim:",
                            f"{float(BODY_RATIO_MIN):.6f}",
                        )

                        # Store thresholds early so the bot has them
                        # available from the first candle.
                        debug_entry.update(
                            {
                                "body": body,
                                "body_ratio": body_ratio,
                            }
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[DEBUG_strong] Ratio: {body_ratio:.6f} "
                            f"LimRatio: {float(BODY_RATIO_MIN):.6f}",
                        )

                        if direction:
                            oc = self.last_oc_5m.get(sym, {})
                            open_5m = oc.get("open")
                            close_5m = oc.get("close")
                            high_5m_val = oc.get("high")
                            low_5m_val = oc.get("low")
                            debug_entry.update(
                                {
                                    "open_5m": open_5m,
                                    "close_5m": close_5m,
                                    "high_5m": high_5m_val,
                                    "low_5m": low_5m_val,
                                }
                            )

                            atr_5m = self.atr_values.get(sym, 0)
                            ema9_5 = self.ema9_5m.get(sym)
                            ema26_5 = self.ema26_5m.get(sym)
                            diff5 = (
                                abs(ema9_5 - ema26_5)
                                if ema9_5 is not None and ema26_5 is not None
                                else 0
                            )
                            ema_alignment_ok = False
                            if ema9_5 is not None and ema26_5 is not None:
                                if direction == "long":
                                    ema_alignment_ok = ema9_5 > ema26_5
                                elif direction == "short":
                                    ema_alignment_ok = ema9_5 < ema26_5

                            ema_alignment_state = None
                            if ema9_5 is not None and ema26_5 is not None:
                                if ema9_5 > ema26_5:
                                    ema_alignment_state = "bullish"
                                elif ema9_5 < ema26_5:
                                    ema_alignment_state = "bearish"
                                else:
                                    ema_alignment_state = "flat"

                            debug_entry.update(
                                {
                                    "ema9_5": ema9_5,
                                    "ema26_5": ema26_5,
                                    "ema_alignment": ema_alignment_ok,
                                    "direction": direction,
                                }
                            )
                            if ema_alignment_state is not None:
                                debug_entry["ema_alignment_state"] = (
                                    ema_alignment_state
                                )

                            if (
                                now_ts - self.last_signal_time.get(sym, 0) >= COOLDOWN
                                and atr_5m > 0
                                and ema9_5 is not None
                                and ema26_5 is not None
                            ):
                                passed_ema_alignment = ema_alignment_ok

                                if direction == "long":
                                    passed_strong = (
                                        body > 0
                                        and wick_filter(
                                            open_val, high_val, low_val, close_price
                                        )
                                    )
                                else:
                                    passed_strong = (
                                        body < 0
                                        and wick_filter(
                                            open_val, high_val, low_val, close_price
                                        )
                                    )

                                if passed_strong:
                                    self.contadores["strong"] += 1
                                if passed_ema_1m:
                                    self.contadores["ema_alignment_1m"] += 1
                                if passed_ema_alignment:
                                    self.contadores["ema_alignment"] += 1
                                if passed_ema_slope:
                                    self.contadores["ema_slope"] += 1
                                if passed_anti_tarde:
                                    self.contadores["anti_tarde"] += 1

                                if (
                                    passed_ema_alignment
                                    and passed_strong
                                    and passed_ema_1m
                                    and passed_ema_slope
                                    and passed_anti_tarde
                                ):
                                    self.contadores["all_ok"] += 1

                                slope_value_str = (
                                    f"{ema9_slope:.6f}" if ema9_slope is not None else "None"
                                )
                                slope_limit_str = (
                                    f"{slope_limit:.6f}" if slope_limit is not None else "None"
                                )
                                anti_tarde_distance_str = (
                                    f"{anti_tarde_distance:.6f}"
                                    if anti_tarde_distance is not None
                                    else "None"
                                )
                                anti_tarde_threshold_str = (
                                    f"{anti_tarde_threshold_value:.6f}"
                                    if anti_tarde_threshold_value is not None
                                    else "None"
                                )

                                print(
                                    f"{sym} – EMA alignment ok? {passed_ema_alignment} (total EMA alignment: {self.contadores['ema_alignment']}) dir: {direction}",
                                )
                                print(
                                    f"{sym} – EMA alignment 1m ok? {passed_ema_1m} (total EMA alignment 1m: {self.contadores['ema_alignment_1m']}) dir: {direction}"
                                )
                                print(
                                    f"{sym} – strong ok? {passed_strong} (total strong: {self.contadores['strong']})"
                                )
                                print(
                                    f"{sym} – EMA9 slope ok? {passed_ema_slope} (total slope: {self.contadores['ema_slope']}) slope: {slope_value_str} limit: {slope_limit_str}"
                                )
                                print(
                                    f"{sym} – Anti tarde ok? {passed_anti_tarde} (total anti tarde: {self.contadores['anti_tarde']}) dist<=thr: {anti_tarde_distance_str}/{anti_tarde_threshold_str}"
                                )
                                self.contadores["timestamp"] += 1
                                self._log_counters(sym)
                                if (
                                    passed_ema_alignment
                                    and passed_strong
                                    and passed_ema_1m
                                    and passed_ema_slope
                                    and passed_anti_tarde
                                    and self.puede_entrar(sym, close_time)
                                ):
                                    atr_5m = self.atr_values.get(sym, 0)
                                    trend_strength = (
                                        diff5 / atr_5m if atr_5m else 0.0
                                    )
                                    print(
                                        f"{sym} – trend_strength: {trend_strength:.6f}"
                                    )
                                    if direction == "long":
                                        if trend_strength >= float(TREND_STRENGTH_THRESHOLD):
                                            # Mercado fuerte: SL=2.0×ATR, TP1=1.0×ATR, TP2=1.4×ATR
                                            sl = close_price - atr_5m * 2.0
                                            tp1 = close_price + atr_5m * 1.0
                                            tp2 = close_price + atr_5m * 1.4
                                        else:
                                            # Mercado débil/rango: SL=1.8×ATR, TP único=1.3×ATR, sin TP2
                                            sl = close_price - atr_5m * 1.8
                                            tp1 = close_price + atr_5m * 1.3
                                            tp2 = None
                                            print(
                                                f"{sym} – mercado débil: SL=close - 1.8×ATR5m, "
                                                f"TP único=close + 1.3×ATR5m, sin TP2"
                                            )
                                    else:
                                        if trend_strength >= float(TREND_STRENGTH_THRESHOLD):
                                            # Mercado fuerte: SL=2.0×ATR, TP1=1.0×ATR, TP2=1.4×ATR
                                            sl = close_price + atr_5m * 2.0
                                            tp1 = close_price - atr_5m * 1.0
                                            tp2 = close_price - atr_5m * 1.4
                                        else:
                                            # Mercado débil/rango: SL=1.8×ATR, TP único=1.3×ATR, sin TP2
                                            sl = close_price + atr_5m * 1.8
                                            tp1 = close_price - atr_5m * 1.3
                                            tp2 = None
                                            print(
                                                f"{sym} – mercado débil: SL=close + 1.8×ATR5m, "
                                                f"TP único=close - 1.3×ATR5m, sin TP2"
                                            )
                                    task = asyncio.create_task(
                                        place_futures_order_async(
                                            self.client,
                                            self,
                                            sym,
                                            direction,
                                            close_price,
                                            sl,
                                            tp1,
                                            tp2,
                                            trend_strength=trend_strength,
                                            body=body,
                                            body_ratio=body_ratio,
                                            atr1m=atr_1m,
                                        )
                                    )
                                    self._track_order_task(task, sym, now_ts)

            elif f"@kline_5m" in stream:
                k5 = data.get("k", {})
                close_5m = float(k5.get("c", 0))
                high_5m = float(k5.get("h", 0))
                low_5m = float(k5.get("l", 0))
                open_5m = float(k5.get("o", 0))
                is_closed_5m = k5.get("x", False)
                if is_closed_5m:
                    self.last_oc_5m[sym] = {
                        "open": open_5m,
                        "close": close_5m,
                        "high": high_5m,
                        "low": low_5m,
                    }
                    self._last_debug.setdefault(sym, {}).update(
                        {
                            "open_5m": open_5m,
                            "close_5m": close_5m,
                            "high_5m": high_5m,
                            "low_5m": low_5m,
                        }
                    )
                    self._debug_state(sym)
                    prev9_5 = self.ema9_5m.get(sym)
                    prev26_5 = self.ema26_5m.get(sym)
                    prev50_5 = self.ema50_5m.get(sym)
                    ema9_new = (
                        close_5m
                        if prev9_5 is None
                        else close_5m * (2 / 10) + prev9_5 * (1 - 2 / 10)
                    )
                    ema26_new = (
                        close_5m
                        if prev26_5 is None
                        else close_5m * (2 / 27) + prev26_5 * (1 - 2 / 27)
                    )
                    ema50_new = (
                        close_5m
                        if prev50_5 is None
                        else close_5m * (2 / 51) + prev50_5 * (1 - 2 / 51)
                    )
                    self.ema9_5m[sym] = ema9_new
                    self.ema26_5m[sym] = ema26_new
                    self.ema50_5m[sym] = ema50_new
                    hist9 = self.ema9_5m_hist.setdefault(sym, deque(maxlen=2))
                    hist9.append(ema9_new)

                    # Actualizar ATR(14) en 5 minutos
                    prev_close = self.prev_close_5m.get(sym)
                    if prev_close is not None:
                        tr = max(
                            high_5m - low_5m,
                            abs(high_5m - prev_close),
                            abs(low_5m - prev_close),
                        )
                    else:
                        tr = high_5m - low_5m
                    hist = self.tr_history_5m.setdefault(sym, deque(maxlen=ATR_PERIOD))
                    hist.append(tr)
                    atr = sum(hist) / len(hist)
                    self.atr_values[sym] = atr
                    self.atr_pct_values[sym] = atr / close_5m if close_5m else 0.0
                    self.prev_close_5m[sym] = close_5m

                    if ema9_new > ema26_new:
                        ema_alignment_state = "bullish"
                    elif ema9_new < ema26_new:
                        ema_alignment_state = "bearish"
                    else:
                        ema_alignment_state = "flat"
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[DEBUG_5m] EMA9_5m: {ema9_new:.6f} EMA26_5m: {ema26_new:.6f} "
                        f"EMA50_5m: {ema50_new:.6f} ATR5: {atr:.6f} "
                        f"EMAAlign: {ema_alignment_state}"
                    )
            else:
                self._debug_state(sym)

            self._log_counters(sym)


if __name__ == "__main__":
    enable_dash = os.getenv("DASHBOARD") == "1" or "--dashboard" in sys.argv
    try:
        bot = ImbalanceBot(API_KEY, API_SECRET, enable_dashboard=enable_dash)
        asyncio.run(bot.start())
    except KeyboardInterrupt:
        pass
