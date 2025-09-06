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

# Cada cuánto enviamos ping al WebSocket
WS_PING_INTERVAL = 10
WS_PING_TIMEOUT = 60

# Cada cuánto re-filtramos símbolos (en segundos)
REFILTER_INTERVAL = 3600  # 1 hora

# Después de una señal, esperamos para no volver a entrar en el mismo par
COOLDOWN = 30 * 60  # 30 minutos

# Zona horaria local
LOCAL_TZ = ZoneInfo("America/Asuncion")

# Parámetros para seleccionar pares
TOP_VOLUME = 70
TOP_VOLATILITY = 25  # Número de pares a seleccionar por volatilidad

# Número de velas iniciales para precargar datos
INIT_CANDLES = 30

# Factor para la distancia mínima entre EMA9 y EMA26 en 5 minutos
# antes de permitir una entrada (Diff5 >= ATR5 × DIFF_FACTOR)
DIFF_FACTOR = Decimal("0.6")
DIFF_FACTOR_MAX = Decimal("1.8")

# Periodo de la EMA utilizada para el PAE de 1 minuto
EMA_PERIOD = 9

# Número de períodos para el cálculo del ATR en 5 minutos
ATR_PERIOD = 14



# Cantidad de valores de la primera derivada a considerar
FIRST_DERIV_COUNT_1M = 3

# Margen para comparar diferencias mínimas en derivadas
EPS = 1e-8

# Cantidad de valores de la primera derivada de EMA9 (5m) para evaluar la tendencia
EMA_TREND_COUNT_5M = 2

# Cantidad máxima de valores de EMA para mostrar en mensajes comparativos
EMA_COMPARE_COUNT = 2

# Umbral para considerar pendiente significativa en la EMA9 (5m)
SLOPE_THRESHOLD = 0.04

# Número de velas consecutivas para el filtro direccional
# (se usaba para el filtro direccional, pero se eliminó)

# Parámetros para el filtro de volumen basados en percentiles
VOLUME_PERCENTILE = 60  # percentil requerido
VOLUME_MAX_PERCENTILE = 90
VOLUME_WINDOW = 50  # cantidad de velas para el cálculo

# Mínimo de valores de historial de volumen requeridos antes de aplicar
# el filtro de volumen
MIN_VOLUME_HISTORY = 5

# Factor multiplicador de ATR para determinar el límite del cuerpo
BODY_LIMIT_ATR_FACTOR = Decimal("0.4")
BODY_LIMIT_ATR_FACTOR_MAX = Decimal("2.8")
BODY_RATIO_MIN = Decimal("0.40")
OPP_WICK_MAX_RATIO = Decimal("0.35")
WICK_5M_MAX_RATIO = Decimal("0.30")

# Máxima distancia permitida entre el cierre y la EMA9 en 1 minuto
CLOSE_EMA_ATR_FACTOR = Decimal("0.5")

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
    """Return True if the candle's body is large enough.

    The body ratio is computed against the full candle range.  We take the
    absolute difference between ``high`` and ``low`` to guard against any
    malformed data where the values might be inverted.  This avoids negative
    denominators that could lead to incorrect sign results.
    """

    open_ = Decimal(str(open_))
    high = Decimal(str(high))
    low = Decimal(str(low))
    close = Decimal(str(close))

    rng = abs(high - low)
    if rng > Decimal("0"):
        body_ratio = abs(close - open_) / rng
    else:
        body_ratio = Decimal("0")
    return body_ratio >= BODY_RATIO_MIN


def opp_wick_ok(open_, high, low, close, side):
    """Check if the wick opposite to ``side`` is within the allowed ratio.

    Uses absolute differences to make the computation robust against any
    inverted ``high``/``low`` values.  Wick lengths are clipped at zero to
    avoid propagating negative values that could pass the filter incorrectly.
    """

    open_ = Decimal(str(open_))
    high = Decimal(str(high))
    low = Decimal(str(low))
    close = Decimal(str(close))

    if side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'")

    rng = max(abs(high - low), Decimal("1e-12"))
    upper_wick = max(high - max(open_, close), Decimal("0"))
    lower_wick = max(min(open_, close) - low, Decimal("0"))
    if side == "long":
        ratio = upper_wick / rng
    else:
        ratio = lower_wick / rng
    return ratio <= OPP_WICK_MAX_RATIO, ratio


def _calc_percentile(values, p):
    """Return the pth percentile of ``values``.

    Uses linear interpolation between closest ranks and requires no
    external libraries. ``p`` must be between 0 and 100.
    """
    if not values:
        raise ValueError("values must be non-empty")
    if not 0 <= p <= 100:
        raise ValueError("p must be between 0 and 100")

    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * p / 100
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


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
    diff5=None,
    volume=None,
    volume_threshold=None,
    volume_threshold_max=None,
    body=None,
    body_limit=None,
    body_limit_max=None,
    body_ratio=None,
    opp_wick_ratio=None,
    wick5_ratio=None,
    wick5_limit=None,
    atr1m=None,
    close_ema_diff=None,
    close_ema_limit=None,
    pae_norm_5m=None,
    open_5m=None,
    close_5m=None,
    emas=None,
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
            diff5_str = f"{diff5:.6f}" if diff5 is not None else "None"
            trend_strength_str = (
                f"{trend_strength:.6f}" if trend_strength is not None else "None"
            )
            atr_5m = (
                diff5 / trend_strength
                if diff5 is not None and trend_strength not in (None, 0)
                else None
            )
            diff5_limit = (
                atr_5m * float(DIFF_FACTOR) if atr_5m is not None else None
            )
            diff5_lim_str = (
                f"{diff5_limit:.6f}" if diff5_limit is not None else "None"
            )
            diff5_limit_max = (
                atr_5m * float(DIFF_FACTOR_MAX) if atr_5m is not None else None
            )
            diff5_lim_max_str = (
                f"{diff5_limit_max:.6f}" if diff5_limit_max is not None else "None"
            )
            vol_str = f"{volume:.6f}" if volume is not None else "None"
            threshold_str = (
                f"{volume_threshold:.6f}" if volume_threshold is not None else "None"
            )
            threshold_max_str = (
                f"{volume_threshold_max:.6f}"
                if volume_threshold_max is not None
                else "None"
            )
            body_str = f"{body:.6f}" if body is not None else "None"
            body_lim_str = (
                f"{body_limit:.6f}" if body_limit is not None else "None"
            )
            body_lim_max_str = (
                f"{body_limit_max:.6f}" if body_limit_max is not None else "None"
            )
            body_ratio_str = (
                f"{body_ratio:.6f}" if body_ratio is not None else "None"
            )
            body_ratio_min_str = f"{BODY_RATIO_MIN:.6f}"
            opp_wick_ratio_str = (
                f"{opp_wick_ratio:.6f}" if opp_wick_ratio is not None else "None"
            )
            opp_wick_max_ratio_str = f"{float(OPP_WICK_MAX_RATIO):.6f}"
            wick5_ratio_str = (
                f"{wick5_ratio:.6f}" if wick5_ratio is not None else "None"
            )
            wick5_limit_str = (
                f"{wick5_limit:.6f}" if wick5_limit is not None else "None"
            )
            atr1m_str = f"{atr1m:.6f}" if atr1m is not None else "None"
            close_ema_diff_str = (
                f"{close_ema_diff:.6f}" if close_ema_diff is not None else "None"
            )
            close_ema_limit_str = (
                f"{close_ema_limit:.6f}" if close_ema_limit is not None else "None"
            )
            pae_norm_5m_str = (
                f"{pae_norm_5m:.6f}" if pae_norm_5m is not None else "None"
            )
            pae_limit_str = f"{SLOPE_THRESHOLD:.6f}"
            open_5m_str = f"{open_5m:.6f}" if open_5m is not None else "None"
            close_5m_str = f"{close_5m:.6f}" if close_5m is not None else "None"
            emas_str = "None"
            if emas:
                emas_str = "/".join(
                    f"{e:.6f}" if e is not None else "None"
                    for e in list(emas)[:EMA_COMPARE_COUNT]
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
                                + (
                                    f"Entry: {entry:.6f}  SL: {sl:.6f}  TP1: {tp1:.6f}  TP2: {tp2:.6f}\n"
                                    if tp2 is not None
                                    else f"Entry: {entry:.6f}  SL: {sl:.6f}  TP: {tp1:.6f}\n"
                                )
                                + f"Trend: {trend_strength_str} | Diff5: {diff5_str}/{diff5_lim_str}/{diff5_lim_max_str} | N_PAE5: {pae_norm_5m_str}/{pae_limit_str} | "
                                + f"Vol: {vol_str} min/max {threshold_str}/{threshold_max_str} | "
                                + f"Body: {body_str}/{body_lim_str}/{body_lim_max_str} | "
                                + f"BodyRatio: {body_ratio_str}/{body_ratio_min_str} | "
                                + f"OppWick: {opp_wick_ratio_str}/{opp_wick_max_ratio_str} | "
                                + f"Wick5m: {wick5_ratio_str}/{wick5_limit_str} | "
                                + f"CloseEMA: {close_ema_diff_str}/{close_ema_limit_str} | "
                                + f"ATR1m: {atr1m_str} | "
                                + f"Open5m: {open_5m_str} Close5m: {close_5m_str} | EMA1m: {emas_str}"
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

    # 11) Calcular cantidades parciales para TP1 y TP2
    if tp2 is not None:
        if quantity_num < 2 * step_size:
            tp2 = None
            qty_tp1_num = math.floor(quantity_num / step_size) * step_size
            qty_tp2_num = 0.0
        else:
            qty_tp1_num = math.floor((quantity_num * 0.6) / step_size) * step_size
            qty_tp2_num = quantity_num - qty_tp1_num
            qty_tp2_num = math.floor(qty_tp2_num / step_size) * step_size
            if qty_tp1_num < step_size or qty_tp2_num < step_size:
                tp2 = None
                qty_tp1_num = quantity_num
                qty_tp2_num = 0.0
            else:
                remainder = quantity_num - (qty_tp1_num + qty_tp2_num)
                if remainder > 0:
                    qty_tp1_num += remainder
    else:
        qty_tp1_num = math.floor(quantity_num / step_size) * step_size
        qty_tp2_num = 0.0
    qty_tp1 = f"{qty_tp1_num:.{precision_qty}f}"
    qty_tp2 = f"{qty_tp2_num:.{precision_qty}f}"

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
        self.high_history_5m = {}
        self.low_history_5m = {}
        self.volume_history = {}
        self.volume_threshold = {}
        self.volume_max_threshold = {}
        self.last_volume = {}
        # Últimas razones de mecha (1m) por símbolo
        self.last_wick_cross = {}
        # Últimas razones de mecha (5m) por símbolo
        self.last_wick_5m = {}
        # Últimos valores open/close de vela 5m cerrada
        self.last_oc_5m = {}

        # EMAs para las señales por cruce
        self.ema9 = {}
        self.ema26 = {}
        self.ema50 = {}
        # EMAs en marco temporal de 5 minutos
        self.ema9_5m = {}
        self.ema26_5m = {}
        self.ema50_5m = {}
        self.ema9_5m_hist = {}
        # Historial de primera derivada de EMA9 en 5m
        self.ema9_5m_d1_hist = {}

        # Historial de True Range para el ATR de 5 minutos
        self.tr_history_5m = {}
        self.prev_close_5m = {}

        # Historial de True Range para ATR de 1 minuto
        self.tr_history_1m = {}
        self.prev_close_1m = {}

        # Historial de EMA9 para el cálculo de la primera derivada de 1m
        self.ema_history = {}
        self.first_deriv_history = {}

        # últimos máximos y mínimos de vela cerrada
        self.last_candle_high = {}
        self.last_candle_low = {}

        # Filtros de tamaño y precio por símbolo
        self.symbol_filters = {}

        # Referencia al WebSocket para cerrar en el refilter
        self.ws = None

        # Contadores de condiciones para depurar señales
        self.contadores = {
            "diff": 0,
            "strong": 0,
            "volume": 0,
            "cross": 0,
            "trend5": 0,
            "wick5": 0,
            "close_ema": 0,
            "ema_compare": 0,
            "all_ok": 0,
            "candle5_dir": 0,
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
        contadores. Si se necesita reiniciar "cross", debe pasarse
        explícitamente en ``keys``.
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
            f"{sym} – Contadores (ts: {c['timestamp']}) | Diff: {c['diff']} | "
            f"Strong: {c['strong']} | Vol: {c['volume']} | "
            f"Trend5: {c['trend5']} | Wick5: {c['wick5']} | "
            f"CloseEMA: {c['close_ema']} | EmaCmp: {c['ema_compare']} | AllOk: {c['all_ok']} | Cross: {c['cross']} | "
            f"Candle5Dir: {c['candle5_dir']}"
        )
        print("-" * 40)
        # Mantener ``candle5_dir`` entre señales permite que el bot recuerde
        # la dirección de la vela de 5 minutos hasta que ocurra un
        # refiltrado o se reinicie por completo.  Solo reiniciamos el
        # contador de ``timestamp`` para marcar la nueva etapa.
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
    ):
        """Imprime los valores actuales de los indicadores principales."""
        last = self._last_debug.get(sym, {})
        if close_price is None:
            close_price = last.get("close_price")
        if open_price is None:
            open_price = last.get("open_price")
        if high_val is None:
            high_val = last.get("high_val")
        if low_val is None:
            low_val = last.get("low_val")
        if ema9_1m is None:
            ema9_1m = last.get("ema9_1m")
        if ema26_1m is None:
            ema26_1m = last.get("ema26_1m")

        side = None
        if close_price is not None and open_price is not None:
            side = "long" if close_price >= open_price else "short"
        else:
            cp = last.get("close_price")
            op = last.get("open_price")
            if cp is not None and op is not None:
                side = "long" if cp >= op else "short"

        wick1_ratio = None
        if side is not None:
            wick1_ratio = self.last_wick_cross.get(sym, {}).get(side)
        if wick1_ratio is None:
            wick1_ratio = last.get("opp_wick_ratio")

        wick5_ratio = last.get("wick5_ratio")
        if wick5_ratio is None and side is not None:
            wick5_ratio = self.last_wick_5m.get(sym, {}).get(side)

        close_ema_diff = last.get("close_ema_diff")
        close_ema_limit = last.get("close_ema_limit")

        ema9_5 = self.ema9_5m.get(sym)
        ema26_5 = self.ema26_5m.get(sym)
        diff5 = (
            abs(ema9_5 - ema26_5)
            if ema9_5 is not None and ema26_5 is not None
            else None
        )
        atr_5m = self.atr_values.get(sym, 0)
        trend_strength = (
            diff5 / atr_5m if diff5 is not None and atr_5m > 0 else None
        )
        trend_strength_str = (
            f"{trend_strength:.6f}" if trend_strength is not None else "None"
        )
        diff5_str = f"{diff5:.6f}" if diff5 is not None else "None"
        atr_factor = atr_5m * float(DIFF_FACTOR)
        atr_factor_max = atr_5m * float(DIFF_FACTOR_MAX)

        pae_hist_5m = self.ema9_5m_d1_hist.get(sym)

        last = {
            **last,
            "trend_strength": trend_strength,
            "atr_factor": atr_factor,
            "atr_factor_max": atr_factor_max,
        }
        self._last_debug[sym] = last

        threshold = self.volume_threshold.get(sym, 0)
        threshold_max = self.volume_max_threshold.get(sym, 0)
        last_vol = self.last_volume.get(sym)
        vol_str = f"{last_vol:.6f}" if last_vol is not None else "None"
        threshold_str = f"{threshold:.6f}"
        threshold_max_str = f"{threshold_max:.6f}"

        # ---- Expansión eliminada ----

        body = last.get("body")
        body_limit = last.get("body_limit")
        body_limit_max = last.get("body_limit_max")
        body_ratio = last.get("body_ratio")
        if (
            close_price is not None
            and open_price is not None
            and high_val is not None
            and low_val is not None
        ):
            atr = self.atr_values_1m.get(sym, 0)
            body = close_price - open_price
            body_limit = float(BODY_LIMIT_ATR_FACTOR) * atr
            body_limit_max = float(BODY_LIMIT_ATR_FACTOR_MAX) * atr
            rng = abs(high_val - low_val)
            body_ratio = (
                Decimal(abs(close_price - open_price) / rng)
                if rng
                else Decimal("0")
            )
            side = "long" if close_price >= open_price else "short"
            _, opp_wick_ratio = opp_wick_ok(open_price, high_val, low_val, close_price, side)
            self._last_debug[sym] = {
                **last,
                "close_price": close_price,
                "open_price": open_price,
                "high_val": high_val,
                "low_val": low_val,
                "body": body,
                "body_limit": body_limit,
                "body_limit_max": body_limit_max,
                "body_ratio": body_ratio,
                "opp_wick_ratio": opp_wick_ratio,
                "ema9_1m": ema9_1m,
                "ema26_1m": ema26_1m,
            }

        body_str = f"{body:.6f}" if body is not None else "None"
        body_lim_str = f"{body_limit:.6f}" if body_limit is not None else "None"
        body_lim_max_str = (
            f"{body_limit_max:.6f}" if body_limit_max is not None else "None"
        )
        body_ratio_str = (
            f"{body_ratio:.6f}" if body_ratio is not None else "None"
        )
        wick1_ratio_str = (
            f"{wick1_ratio:.6f}" if wick1_ratio is not None else "None"
        )
        wick5_ratio_str = (
            f"{wick5_ratio:.6f}" if wick5_ratio is not None else "None"
        )
        close_ema_diff_str = (
            f"{close_ema_diff:.6f}" if close_ema_diff is not None else "None"
        )
        close_ema_limit_str = (
            f"{close_ema_limit:.6f}" if close_ema_limit is not None else "None"
        )
        ema_hist = self.ema_history.get(sym)
        if ema_hist:
            ema_vals = list(ema_hist)[-EMA_COMPARE_COUNT:]
            ema_vals = list(reversed(ema_vals))
            ema_chain_str = "/".join(
                f"{v:.6f}" if v is not None else "None" for v in ema_vals
            )
        else:
            ema_chain_str = "None"
        pae_norm_5m = self._calc_ema9_slope_5m(pae_hist_5m, atr_5m)
        pae_norm_5m_str = (
            f"{pae_norm_5m:.6f}" if pae_norm_5m is not None else "None"
        )

        t_diff_str = f"{atr_factor:.6f}/{atr_factor_max:.6f}"

        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"[DEBUG_reader] Diff5: {diff5_str} T_Diff: {t_diff_str} "
            f"PAE_N5: {pae_norm_5m_str} Trend: {trend_strength_str} "
            f"LimSlope: {SLOPE_THRESHOLD:.6f} "
            f"Body: {body_str} T_Body: {body_lim_str}/{body_lim_max_str} "
            f"BodyRatio: {body_ratio_str}/{BODY_RATIO_MIN:.6f} "
            f"Wick1m: {wick1_ratio_str}/{float(OPP_WICK_MAX_RATIO):.6f} "
            f"Wick5m: {wick5_ratio_str}/{float(WICK_5M_MAX_RATIO):.6f} "
            f"CloseEMA: {close_ema_diff_str}/{close_ema_limit_str} "
            f"EMA1m: {ema_chain_str} "
            f"Vol: {vol_str} min/max {threshold_str}/{threshold_max_str}",
        )

    @staticmethod
    def _calc_ema9_slope_5m(fd_hist, atr_5m):
        """Calcula la primera derivada de la EMA9 (5m) normalizada por el ATR."""
        if not fd_hist or atr_5m <= 0:
            return None
        return fd_hist[-1] / atr_5m

    @staticmethod
    def _detect_cross(low, high, close, ema9, ema26):
        cross_long = low < ema9 and close > ema9
        cross_short = high > ema9 and close < ema9
        return cross_long, cross_short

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
        1) Tomar todos los tickers USDT de Futures.
        2) Calcular ATR(5 min) para cada símbolo y quedarnos con los más altos.
        3) Inicializar estructuras para cada símbolo final.
        """
        # Reiniciar contadores cada vez que se filtran símbolos
        self.contadores = {
            "diff": 0,
            "strong": 0,
            "volume": 0,
            "cross": 0,
            "trend5": 0,
            "wick5": 0,
            "close_ema": 0,
            "ema_compare": 0,
            "all_ok": 0,
            "candle5_dir": 0,
            "timestamp": 0,
        }
        # 1) Obtener todos los tickers USDT y su volumen negociado en las
        #    últimas 24 horas. Se llama una sola vez a futures_ticker() y
        #    se reutiliza la respuesta para el listado y el diccionario de
        #    volúmenes negociados.
        ticker_info = await self.client.futures_ticker()
        vol_dict = {
            t["symbol"]: float(t["quoteVolume"])
            for t in ticker_info
            if t["symbol"].endswith("USDT")
        }
        usdt_tickers = [
            t["symbol"] for t in ticker_info if t["symbol"].endswith("USDT")
        ]
        # Excluir explícitamente BTCUSDT, ETHUSDT y algunos adicionales
        usdt_tickers = [
            s
            for s in usdt_tickers
            if s not in ("BTCUSDT", "ETHUSDT", "PAXGUSDT", "BNBUSDT", "BCHUSDT")
        ]
        # Ordenar por volumen y quedarnos con los TOP_VOLUME
        usdt_tickers = sorted(
            usdt_tickers, key=lambda s: vol_dict.get(s, 0), reverse=True
        )[:TOP_VOLUME]
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "[INIT] Total tickers USDT:",
            len(usdt_tickers),
        )

        # 2) Calcular ATR(5 min) para cada símbolo. Se guarda el ATR absoluto
        #    para uso posterior (SL/TP) y se utiliza el ATR relativo para rankear
        atr_dict = {}
        self.atr_values = {}
        self.atr_pct_values = {}
        tr_history_tmp = {}
        prev_close_tmp = {}
        tr_history_1m_tmp = {}
        prev_close_1m_tmp = {}
        atr_1m_tmp = {}
        volume_history_tmp = {}
        volume_threshold_tmp = {}
        volume_max_threshold_tmp = {}
        last_volume_tmp = {}
        for sym in usdt_tickers:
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
            atr_dict[sym] = atr_pct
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
                d1_seq = [ema9_seq[i] - ema9_seq[i - 1] for i in range(1, len(ema9_seq))]
                if d1_seq:
                    d1_hist = d1_seq[-EMA_TREND_COUNT_5M:]
                    if len(d1_hist) < EMA_TREND_COUNT_5M:
                        last_val = d1_hist[-1]
                        d1_hist = [last_val] * (EMA_TREND_COUNT_5M - len(d1_hist)) + d1_hist
                    self.ema9_5m_d1_hist[sym] = deque(d1_hist, maxlen=EMA_TREND_COUNT_5M)
                else:
                    self.ema9_5m_d1_hist[sym] = deque(maxlen=EMA_TREND_COUNT_5M)
            else:
                self.ema9_5m_hist[sym] = deque(maxlen=2)
                self.ema9_5m_d1_hist[sym] = deque(maxlen=EMA_TREND_COUNT_5M)

        # 3) Quedarnos con los top TOP_VOLATILITY por ATR relativo
        sorted_by_atr = sorted(atr_dict.keys(), key=lambda s: atr_dict[s], reverse=True)
        self.symbols = sorted_by_atr[:TOP_VOLATILITY]
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "[INIT] TOP_VOLATILITY symbols:",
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
        self.ema9_5m_d1_hist = {
            s: self.ema9_5m_d1_hist.get(s, deque(maxlen=EMA_TREND_COUNT_5M))
            for s in self.symbols
        }
        self.first_deriv_history = {
            s: self.first_deriv_history.get(s, deque(maxlen=FIRST_DERIV_COUNT_1M))
            for s in self.symbols
        }
        self.ema50 = {s: self.ema50.get(s) for s in self.symbols}

        # 4) Inicializar estructuras por símbolo
        for s in self.symbols:
            self.last_signal_time[s] = 0
            self.closes_history[s] = deque(maxlen=INIT_CANDLES)
            self.high_history[s] = deque(maxlen=INIT_CANDLES)
            self.low_history[s] = deque(maxlen=INIT_CANDLES)
            self.high_history_5m[s] = deque(maxlen=INIT_CANDLES)
            self.low_history_5m[s] = deque(maxlen=INIT_CANDLES)
            self.volume_history[s] = deque(maxlen=VOLUME_WINDOW)
            self.last_volume[s] = None
            self.ema9[s] = None
            self.ema26[s] = None
            self.ema50[s] = None
            self.last_candle_high[s] = None
            self.last_candle_low[s] = None

        # 5) Precargar historiales, EMAs y ATR(1m)
        valid_symbols = []
        last_wick_tmp = {}
        for s in self.symbols:
            try:
                success = False
                trs_1m = []
                prev_close1m = None
                vols_1m = []
                for attempt in range(2):
                    klines = await self.client.futures_klines(
                        symbol=s, interval="1m", limit=INIT_CANDLES
                    )
                    # Reiniciar listas para cada intento
                    self.closes_history[s].clear()
                    self.high_history[s].clear()
                    self.low_history[s].clear()
                    self.high_history_5m[s].clear()
                    self.low_history_5m[s].clear()
                    trs_1m = []
                    prev_close1m = None
                    vols_1m = []
                    for candle in klines:
                        high_v = float(candle[2])
                        low_v = float(candle[3])
                        close_v = float(candle[4])
                        vol_v = float(candle[5])
                        self.closes_history[s].append(close_v)
                        self.high_history[s].append(high_v)
                        self.low_history[s].append(low_v)
                        vols_1m.append(vol_v)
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
                    for candle5 in klines_5m:
                        self.high_history_5m[s].append(float(candle5[2]))
                        self.low_history_5m[s].append(float(candle5[3]))

                    if klines_5m:
                        last5 = klines_5m[-1]
                        open5 = float(last5[1])
                        high5 = float(last5[2])
                        low5 = float(last5[3])
                        close5 = float(last5[4])
                        _, wick_long = opp_wick_ok(open5, high5, low5, close5, "long")
                        _, wick_short = opp_wick_ok(open5, high5, low5, close5, "short")
                        last_wick_tmp[s] = {"long": wick_long, "short": wick_short}

                    if len(self.high_history[s]) >= 5 and len(self.low_history[s]) >= 5:
                        success = True
                        break

                if not success:
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[INIT] Datos insuficientes para {s}, descartando",
                    )
                    continue

                if klines:
                    last = klines[-1]
                    self.last_candle_high[s] = float(last[2])
                    self.last_candle_low[s] = float(last[3])
                    last_volume_tmp[s] = float(last[5])

                hist1m = deque(trs_1m[-ATR_PERIOD:], maxlen=ATR_PERIOD)
                tr_history_1m_tmp[s] = hist1m
                prev_close_1m_tmp[s] = prev_close1m
                atr_1m_tmp[s] = sum(hist1m) / len(hist1m) if hist1m else 0.0

                closes = list(self.closes_history[s])

                # Historial de EMA9 para la primera derivada basada en cierres
                ema_hist = deque(maxlen=FIRST_DERIV_COUNT_1M + 1)

                ema9_tmp = None
                ema26_tmp = None
                ema50_tmp = None
                if len(closes) >= EMA_PERIOD:
                    ema9_tmp = sum(closes[:EMA_PERIOD]) / EMA_PERIOD
                    ema_hist.append(ema9_tmp)

                    start_idx = EMA_PERIOD
                    if len(closes) >= 26:
                        for price in closes[EMA_PERIOD:26]:
                            ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                            ema_hist.append(ema9_tmp)
                        ema26_tmp = sum(closes[:26]) / 26
                        start_idx = 26
                        if len(closes) >= 50:
                            for price in closes[26:50]:
                                ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                                ema_hist.append(ema9_tmp)
                                ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                            ema50_tmp = sum(closes[:50]) / 50
                            start_idx = 50
                    for price in closes[start_idx:]:
                        ema9_tmp = price * (2 / 10) + ema9_tmp * (1 - 2 / 10)
                        ema_hist.append(ema9_tmp)
                        if ema26_tmp is not None:
                            ema26_tmp = price * (2 / 27) + ema26_tmp * (1 - 2 / 27)
                        if ema50_tmp is not None:
                            ema50_tmp = price * (2 / 51) + ema50_tmp * (1 - 2 / 51)

                    # Calcular primera derivada a partir del historial de EMA9
                    fd_hist = deque(maxlen=FIRST_DERIV_COUNT_1M)
                    for i in range(1, len(ema_hist)):
                        fd_hist.append(ema_hist[i] - ema_hist[i - 1])

                self.ema9[s] = ema9_tmp
                self.ema26[s] = ema26_tmp
                self.ema50[s] = ema50_tmp
                self.ema_history[s] = ema_hist
                self.first_deriv_history[s] = fd_hist
                volume_history_tmp[s] = deque(
                    vols_1m[-VOLUME_WINDOW:], maxlen=VOLUME_WINDOW
                )
                if volume_history_tmp[s]:
                    volume_threshold_tmp[s] = _calc_percentile(
                        volume_history_tmp[s], VOLUME_PERCENTILE
                    )
                    volume_max_threshold_tmp[s] = _calc_percentile(
                        volume_history_tmp[s], VOLUME_MAX_PERCENTILE
                    )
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
        self.high_history_5m = {
            s: self.high_history_5m.get(s, deque(maxlen=INIT_CANDLES))
            for s in self.symbols
        }
        self.low_history_5m = {
            s: self.low_history_5m.get(s, deque(maxlen=INIT_CANDLES))
            for s in self.symbols
        }
        self.ema9 = {s: self.ema9.get(s) for s in self.symbols}
        self.ema26 = {s: self.ema26.get(s) for s in self.symbols}
        self.ema50 = {s: self.ema50.get(s) for s in self.symbols}
        self.last_candle_high = {s: self.last_candle_high.get(s) for s in self.symbols}
        self.last_candle_low = {s: self.last_candle_low.get(s) for s in self.symbols}
        self.ema_history = {
            s: self.ema_history.get(s, deque(maxlen=FIRST_DERIV_COUNT_1M + 1))
            for s in self.symbols
        }
        self.first_deriv_history = {
            s: self.first_deriv_history.get(s, deque(maxlen=FIRST_DERIV_COUNT_1M))
            for s in self.symbols
        }

        self.tr_history_1m = {
            s: tr_history_1m_tmp.get(s, deque(maxlen=ATR_PERIOD)) for s in self.symbols
        }
        self.prev_close_1m = {s: prev_close_1m_tmp.get(s) for s in self.symbols}
        self.atr_values_1m = {s: atr_1m_tmp.get(s, 0.0) for s in self.symbols}
        self.volume_history = {
            s: volume_history_tmp.get(s, deque(maxlen=VOLUME_WINDOW))
            for s in self.symbols
        }
        self.volume_threshold = {
            s: volume_threshold_tmp.get(s)
            for s in self.symbols
        }
        self.volume_max_threshold = {
            s: volume_max_threshold_tmp.get(s)
            for s in self.symbols
        }
        self.last_volume = {s: last_volume_tmp.get(s) for s in self.symbols}

        self.last_wick_cross = {
            s: {"long": Decimal("0"), "short": Decimal("0")} for s in self.symbols
        }
        self.last_wick_5m = {
            s: last_wick_tmp.get(s, {"long": Decimal("0"), "short": Decimal("0")})
            for s in self.symbols
        }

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
            for s in self.symbols:
                if len(self.high_history_5m.get(s, [])) < 3 or len(
                    self.low_history_5m.get(s, [])
                ) < 3:
                    self.high_history_5m.setdefault(s, deque(maxlen=INIT_CANDLES))
                    self.low_history_5m.setdefault(s, deque(maxlen=INIT_CANDLES))
                    kl_5m = await self.client.futures_klines(
                        symbol=s, interval="5m", limit=3
                    )
                    for c5 in kl_5m:
                        self.high_history_5m[s].append(float(c5[2]))
                        self.low_history_5m[s].append(float(c5[3]))
                    if kl_5m:
                        last5 = kl_5m[-1]
                        open5 = float(last5[1])
                        high5 = float(last5[2])
                        low5 = float(last5[3])
                        close5 = float(last5[4])
                        _, wick_long = opp_wick_ok(open5, high5, low5, close5, "long")
                        _, wick_short = opp_wick_ok(open5, high5, low5, close5, "short")
                        self.last_wick_5m[s] = {"long": wick_long, "short": wick_short}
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
        Lee todos los mensajes del WebSocket de velas y genera señales
        cuando el PAE de 1 minuto produce un patrón válido. Las señales se
        confirman con la tendencia de las EMAs de 5 minutos.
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
                volume = float(k.get("v", 0))
                close_time = int(k.get("T", 0))
                is_closed = k.get("x", False)

                required = EMA_PERIOD + FIRST_DERIV_COUNT_1M + 1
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
                        self.last_candle_high[sym] = high_val
                        self.last_candle_low[sym] = low_val

                        cross_long = cross_short = False
                        if ema9_tmp is not None and ema26_tmp is not None:
                            cross_long, cross_short = self._detect_cross(
                                low_val, high_val, close_price, ema9_tmp, ema26_tmp
                            )
                            if cross_long or cross_short:
                                self.contadores["cross"] += 1

                        self.ema9[sym] = ema9_tmp
                        self.ema26[sym] = ema26_tmp
                        self.ema50[sym] = ema50_tmp

                        ema_hist = self.ema_history.setdefault(
                            sym, deque(maxlen=FIRST_DERIV_COUNT_1M + 1)
                        )
                        fd_hist = self.first_deriv_history.setdefault(
                            sym, deque(maxlen=FIRST_DERIV_COUNT_1M)
                        )
                        ema_hist.append(ema9_tmp)
                        ema_prev = ema_hist[-2] if len(ema_hist) >= 2 else None
                        if len(ema_hist) >= 2:
                            fd_val = ema_hist[-1] - ema_hist[-2]
                            fd_hist.append(fd_val)

                        emas = list(ema_hist)[-EMA_COMPARE_COUNT:]
                        if len(emas) < EMA_COMPARE_COUNT:
                            passed_ema_compare = True
                        else:
                            passed_ema_compare = False
                            if cross_long:
                                passed_ema_compare = all(
                                    x < y for x, y in zip(emas, emas[1:])
                                )
                            elif cross_short:
                                passed_ema_compare = all(
                                    x > y for x, y in zip(emas, emas[1:])
                                )
                        if passed_ema_compare:
                            self.contadores["ema_compare"] += 1

                        self._last_debug.setdefault(sym, {}).update(
                            {"ema_prev": ema_prev, "ema9_tmp": ema9_tmp}
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[DEBUG_PAE] {sym} FD: "
                            + ", ".join(
                                f"{v:.6f}"
                                for v in list(fd_hist)[-FIRST_DERIV_COUNT_1M:]
                            ),
                        )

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
                            sym, deque(maxlen=ATR_PERIOD)
                        )
                        hist1m.append(tr)
                        self.atr_values_1m[sym] = sum(hist1m) / len(hist1m)
                        self.prev_close_1m[sym] = close_price

                        atr = self.atr_values_1m.get(sym, 0)
                        close_ema_diff = abs(close_price - ema9_tmp)
                        close_ema_limit = float(CLOSE_EMA_ATR_FACTOR) * atr
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[DEBUG_close_ema] {sym} Diff: {close_ema_diff:.6f} Lim: {close_ema_limit:.6f}",
                        )
                        passed_close_ema = close_ema_diff <= close_ema_limit
                        open_val = float(k.get("o", 0))
                        rng = abs(high_val - low_val)
                        body_ratio = (
                            Decimal(abs(close_price - open_val) / rng)
                            if rng
                            else Decimal("0")
                        )
                        side_dbg = "long" if close_price >= open_val else "short"
                        _, opp_wick_ratio = opp_wick_ok(
                            open_val, high_val, low_val, close_price, side_dbg
                        )
                        self.last_wick_cross.setdefault(
                            sym, {"long": Decimal("0"), "short": Decimal("0")}
                        )
                        self.last_wick_cross[sym][side_dbg] = opp_wick_ratio
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            "[DEBUG_reader]   → Vela 1m cerrada para",
                            sym,
                            ", close:",
                            close_price,
                            ", high:",
                            high_val,
                            ", low:",
                            low_val,
                            ", ema9:",
                            f"{ema9_tmp:.6f}",
                            ", ratio:",
                            f"{body_ratio:.6f}",
                            ", lim:",
                            f"{float(BODY_RATIO_MIN):.6f}",
                            ", opp_ratio:",
                            f"{opp_wick_ratio:.6f}",
                            ", opp_lim:",
                            f"{float(OPP_WICK_MAX_RATIO):.6f}",
                        )

                        body = close_price - open_val
                        body_limit = float(BODY_LIMIT_ATR_FACTOR) * atr
                        body_limit_max = float(BODY_LIMIT_ATR_FACTOR_MAX) * atr
                        # Store thresholds early so the bot has them
                        # available from the first candle.
                        self._last_debug.setdefault(sym, {}).update(
                            {
                                "body": body,
                                "body_limit": body_limit,
                                "body_limit_max": body_limit_max,
                                "body_ratio": body_ratio,
                                "opp_wick_ratio": opp_wick_ratio,
                                "close_ema_diff": close_ema_diff,
                                "close_ema_limit": close_ema_limit,
                            }
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                            f"[DEBUG_strong] Body: {body:.6f} Lim: {body_limit:.6f}/{body_limit_max:.6f} "
                            f"Ratio: {body_ratio:.6f} LimRatio: {float(BODY_RATIO_MIN):.6f} "
                            f"OppWick: {opp_wick_ratio:.6f} LimOpp: {float(OPP_WICK_MAX_RATIO):.6f}",
                        )

                        if cross_long or cross_short:
                            oc = self.last_oc_5m.get(sym, {})
                            open_5m = oc.get("open")
                            close_5m = oc.get("close")
                            candle5_dir_ok = False
                            if open_5m is not None and close_5m is not None:
                                if cross_long and close_5m > open_5m:
                                    candle5_dir_ok = True
                                elif cross_short and close_5m < open_5m:
                                    candle5_dir_ok = True
                                if candle5_dir_ok:
                                    self.contadores["candle5_dir"] += 1
                            print(
                                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                f"[DEBUG_candle5_dir] {sym} open_5m: {open_5m} close_5m: {close_5m} ok?: {candle5_dir_ok}",
                            )
                            self._last_debug.setdefault(sym, {}).update(
                                {
                                    "open_5m": open_5m,
                                    "close_5m": close_5m,
                                }
                            )

                            last_wicks = self.last_wick_5m.get(sym, {})
                            upper = last_wicks.get("long", Decimal("0"))
                            lower = last_wicks.get("short", Decimal("0"))
                            wick5_ratio = upper if cross_long else lower
                            wick5_ok = wick5_ratio <= WICK_5M_MAX_RATIO
                            if wick5_ok:
                                self.contadores["wick5"] += 1
                            print(
                                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                f"[DEBUG_reader] {sym} Wick5m: {float(wick5_ratio):.6f} Lim: {float(WICK_5M_MAX_RATIO):.6f}",
                            )
                            self._last_debug.setdefault(sym, {}).update(
                                {
                                    "wick5_ratio": wick5_ratio,
                                    "wick5_ok": wick5_ok,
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
                            atr_factor = atr_5m * float(DIFF_FACTOR)
                            atr_factor_max = atr_5m * float(DIFF_FACTOR_MAX)

                            if (
                                now_ts - self.last_signal_time.get(sym, 0) >= COOLDOWN
                                and atr_5m > 0
                                and ema9_5 is not None
                                and ema26_5 is not None
                            ):
                                passed_diff = atr_factor <= diff5 <= atr_factor_max

                                if cross_long:
                                    opp_ok, opp_wick_ratio = opp_wick_ok(
                                        open_val, high_val, low_val, close_price, "long"
                                    )
                                    passed_strong = (
                                        body > 0
                                        and body_limit < abs(body) < body_limit_max
                                        and wick_filter(open_val, high_val, low_val, close_price)
                                        and opp_ok
                                    )
                                else:
                                    opp_ok, opp_wick_ratio = opp_wick_ok(
                                        open_val, high_val, low_val, close_price, "short"
                                    )
                                    passed_strong = (
                                        body < 0
                                        and body_limit < abs(body) < body_limit_max
                                        and wick_filter(open_val, high_val, low_val, close_price)
                                        and opp_ok
                                    )
                                self._last_debug.setdefault(sym, {}).update(
                                    {"opp_wick_ratio": opp_wick_ratio}
                                )

                                vol_hist = self.volume_history.get(sym, [])
                                threshold = self.volume_threshold.get(sym)
                                max_threshold = self.volume_max_threshold.get(sym)
                                if (
                                    len(vol_hist) >= MIN_VOLUME_HISTORY
                                    and threshold is not None
                                    and max_threshold is not None
                                ):
                                    passed_volume = (
                                        threshold <= volume <= max_threshold
                                    )
                                    volume_filter_applied = True
                                else:
                                    passed_volume = True
                                    volume_filter_applied = False
                                debug_data = {
                                    "volume_filter_applied": volume_filter_applied
                                }
                                if threshold is not None:
                                    debug_data["volume_threshold"] = threshold
                                if max_threshold is not None:
                                    debug_data["volume_threshold_max"] = max_threshold
                                self._last_debug.setdefault(sym, {}).update(debug_data)

                                ema9_d1_hist = self.ema9_5m_d1_hist.get(sym)
                                pae_norm_5m = self._calc_ema9_slope_5m(ema9_d1_hist, atr_5m)
                                passed_trend = False
                                if (
                                    ema9_d1_hist
                                    and len(ema9_d1_hist) >= EMA_TREND_COUNT_5M
                                    and pae_norm_5m is not None
                                ):
                                    recent_pae = list(ema9_d1_hist)[-EMA_TREND_COUNT_5M:]
                                    if cross_long:
                                        passed_trend = (
                                            all(v > 0 for v in recent_pae)
                                            and pae_norm_5m > SLOPE_THRESHOLD
                                        )
                                    elif cross_short:
                                        passed_trend = (
                                            all(v < 0 for v in recent_pae)
                                            and pae_norm_5m <= -SLOPE_THRESHOLD
                                        )

                                if passed_strong:
                                    self.contadores["strong"] += 1
                                if passed_diff:
                                    self.contadores["diff"] += 1
                                if passed_volume:
                                    self.contadores["volume"] += 1
                                if passed_trend:
                                    self.contadores["trend5"] += 1
                                if passed_close_ema:
                                    self.contadores["close_ema"] += 1

                                if (
                                    passed_diff
                                    and passed_strong
                                    and passed_volume
                                    and passed_trend
                                    and wick5_ok
                                    and passed_close_ema
                                    and passed_ema_compare
                                    and candle5_dir_ok
                                ):
                                    self.contadores["all_ok"] += 1

                                lim_str = (
                                    f"{threshold:.6f}" if threshold is not None else "None"
                                )
                                lim_max_str = (
                                    f"{max_threshold:.6f}" if max_threshold is not None else "None"
                                )
                                print(
                                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                                    f"[DEBUG_volume] {sym} Vol: {volume:.6f} min/max {lim_str}/{lim_max_str}",
                                )

                                self.volume_history[sym].append(volume)
                                self.last_volume[sym] = volume
                                if self.volume_history[sym]:
                                    self.volume_threshold[sym] = _calc_percentile(
                                        self.volume_history[sym], VOLUME_PERCENTILE
                                    )
                                    self.volume_max_threshold[sym] = _calc_percentile(
                                        self.volume_history[sym],
                                        VOLUME_MAX_PERCENTILE,
                                    )

                                print(
                                    f"{sym} – diff ok? {passed_diff} (total diff: {self.contadores['diff']})"
                                )
                                print(
                                    f"{sym} – strong ok? {passed_strong} (total strong: {self.contadores['strong']})"
                                )
                                print(
                                    f"{sym} – volume ok? {passed_volume} (total vol: {self.contadores['volume']})"
                                )
                                print(
                                    f"{sym} – trend5 ok? {passed_trend} (total trend5: {self.contadores['trend5']})",
                                )
                                print(
                                    f"{sym} – wick5 ok? {wick5_ok} (total wick5: {self.contadores['wick5']})",
                                )
                                print(
                                    f"{sym} – closeEMA ok? {passed_close_ema}"
                                )
                                print(
                                    f"{sym} – emaCompare ok? {passed_ema_compare} (total ema_compare: {self.contadores['ema_compare']})"
                                )
                                self.contadores["timestamp"] += 1
                                self._log_counters(sym)

                                self.limpiar_entradas_antiguas(close_time)

                                if (
                                    passed_diff
                                    and passed_strong
                                    and (not volume_filter_applied or passed_volume)
                                    and passed_trend
                                    and wick5_ok
                                    and passed_close_ema
                                    and passed_ema_compare
                                    and candle5_dir_ok
                                ):
                                    if (
                                        cross_long
                                        and ema9_5 > ema26_5
                                        and self.puede_entrar(sym, close_time)
                                    ):
                                        atr_5m = self.atr_values.get(sym, 0)
                                        trend_strength = (
                                            diff5 / atr_5m if atr_5m else 0.0
                                        )
                                        print(
                                            f"{sym} – trend_strength: {trend_strength:.6f}"
                                        )
                                        if trend_strength >= float(TREND_STRENGTH_THRESHOLD):
                                            # Mercado fuerte: SL=1.2×ATR, TP1=1.0×ATR, TP2=1.4×ATR
                                            sl = close_price - atr_5m * 1.2
                                            tp1 = close_price + atr_5m * 1.0
                                            tp2 = close_price + atr_5m * 1.4
                                        else:
                                            # Mercado débil/rango: SL=1.0×ATR, TP1=1.0×ATR, sin TP2
                                            sl = close_price - atr_5m * 1.0
                                            tp1 = close_price + atr_5m * 1.0
                                            tp2 = None
                                        task = asyncio.create_task(
                                            place_futures_order_async(
                                                self.client,
                                                self,
                                                sym,
                                                "long",
                                                close_price,
                                                sl,
                                                tp1,
                                                tp2,
                                                trend_strength=trend_strength,
                                                diff5=diff5,
                                                volume=volume,
                                                volume_threshold=threshold,
                                                volume_threshold_max=max_threshold,
                                                body=body,
                                                body_limit=body_limit,
                                                body_limit_max=body_limit_max,
                                                body_ratio=body_ratio,
                                                opp_wick_ratio=opp_wick_ratio,
                                                wick5_ratio=wick5_ratio,
                                                wick5_limit=WICK_5M_MAX_RATIO,
                                                atr1m=atr,
                                                close_ema_diff=close_ema_diff,
                                                close_ema_limit=close_ema_limit,
                                                pae_norm_5m=pae_norm_5m,
                                                open_5m=open_5m,
                                                close_5m=close_5m,
                                                emas=list(
                                                    reversed(
                                                        list(ema_hist)[-EMA_COMPARE_COUNT:]
                                                    )
                                                ),
                                            )
                                        )
                                        self._track_order_task(task, sym, now_ts)
                                    elif (
                                        cross_short
                                        and ema9_5 < ema26_5
                                        and self.puede_entrar(sym, close_time)
                                    ):
                                        atr_5m = self.atr_values.get(sym, 0)
                                        trend_strength = (
                                            diff5 / atr_5m if atr_5m else 0.0
                                        )
                                        print(
                                            f"{sym} – trend_strength: {trend_strength:.6f}"
                                        )
                                        if trend_strength >= float(TREND_STRENGTH_THRESHOLD):
                                            # Mercado fuerte: SL=1.2×ATR, TP1=1.0×ATR, TP2=1.4×ATR
                                            sl = close_price + atr_5m * 1.2
                                            tp1 = close_price - atr_5m * 1.0
                                            tp2 = close_price - atr_5m * 1.4
                                        else:
                                            # Mercado débil/rango: SL=1.0×ATR, TP1=1.0×ATR, sin TP2
                                            sl = close_price + atr_5m * 1.0
                                            tp1 = close_price - atr_5m * 1.0
                                            tp2 = None
                                        task = asyncio.create_task(
                                            place_futures_order_async(
                                                self.client,
                                                self,
                                                sym,
                                                "short",
                                                close_price,
                                                sl,
                                                tp1,
                                                tp2,
                                                trend_strength=trend_strength,
                                                diff5=diff5,
                                                volume=volume,
                                                volume_threshold=threshold,
                                                volume_threshold_max=max_threshold,
                                                body=body,
                                                body_limit=body_limit,
                                                body_limit_max=body_limit_max,
                                                body_ratio=body_ratio,
                                                opp_wick_ratio=opp_wick_ratio,
                                                wick5_ratio=wick5_ratio,
                                                wick5_limit=WICK_5M_MAX_RATIO,
                                                atr1m=atr,
                                                close_ema_diff=close_ema_diff,
                                                close_ema_limit=close_ema_limit,
                                                pae_norm_5m=pae_norm_5m,
                                                open_5m=open_5m,
                                                close_5m=close_5m,
                                                emas=list(
                                                    reversed(
                                                        list(ema_hist)[-EMA_COMPARE_COUNT:]
                                                    )
                                                ),
                                            )
                                        )
                                        self._track_order_task(task, sym, now_ts)

            elif f"@kline_5m" in stream:
                k5 = data.get("k", {})
                self._debug_state(sym)
                close_5m = float(k5.get("c", 0))
                high_5m = float(k5.get("h", 0))
                low_5m = float(k5.get("l", 0))
                open_5m = float(k5.get("o", 0))
                is_closed_5m = k5.get("x", False)
                if is_closed_5m:
                    _, wick_long = opp_wick_ok(
                        open_5m, high_5m, low_5m, close_5m, "long"
                    )
                    _, wick_short = opp_wick_ok(
                        open_5m, high_5m, low_5m, close_5m, "short"
                    )
                    self.last_oc_5m[sym] = {"open": open_5m, "close": close_5m}
                    self.last_wick_5m[sym] = {
                        "long": wick_long,
                        "short": wick_short,
                    }
                    self._last_debug.setdefault(sym, {}).update(
                        {
                            "wick_long": wick_long,
                            "wick_short": wick_short,
                        }
                    )
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        "[DEBUG_wick5]   → Vela 5m cerrada para",
                        sym,
                        ", open:",
                        open_5m,
                        ", close:",
                        close_5m,
                        ", wick_long:",
                        f"{wick_long:.6f}",
                        ", wick_short:",
                        f"{wick_short:.6f}",
                        ", lim:",
                        f"{float(WICK_5M_MAX_RATIO):.6f}",
                    )
                    self.high_history_5m.setdefault(
                        sym, deque(maxlen=INIT_CANDLES)
                    ).append(high_5m)
                    self.low_history_5m.setdefault(
                        sym, deque(maxlen=INIT_CANDLES)
                    ).append(low_5m)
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
                    prev_ema9 = hist9[-1] if hist9 else None
                    hist9.append(ema9_new)
                    fd_hist = self.ema9_5m_d1_hist.setdefault(
                        sym, deque(maxlen=EMA_TREND_COUNT_5M)
                    )
                    if prev_ema9 is not None:
                        fd_hist.append(ema9_new - prev_ema9)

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

                    diff5 = abs(ema9_new - ema26_new)
                    atr_factor = atr * float(DIFF_FACTOR)
                    atr_factor_max = atr * float(DIFF_FACTOR_MAX)
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[DEBUG_5m] EMA9_5m: {ema9_new:.6f} EMA26_5m: {ema26_new:.6f} "
                        f"EMA50_5m: {ema50_new:.6f} Diff5: {diff5:.6f} ATR5: {atr:.6f} "
                        f"ATRxF: {atr_factor:.6f}/{atr_factor_max:.6f}",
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
