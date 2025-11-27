import asyncio
import json
import time
import math
from decimal import Decimal
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from collections import deque
from typing import Deque
import os
import sys
import aiohttp
import websockets
from binance import AsyncClient, BinanceAPIException, Client
import logging
import pandas as pd
try:
    import numpy as np
except ImportError:  # pragma: no cover - entorno sin numpy
    class _NumpyFallback:
        @staticmethod
        def array(values, dtype=float):
            return [[dtype(x) for x in row] for row in values]

        @staticmethod
        def nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0):
            def _sanitize(value):
                if isinstance(value, float):
                    if math.isnan(value):
                        return nan
                    if value == float("inf"):
                        return posinf
                    if value == float("-inf"):
                        return neginf
                return value

            return [[_sanitize(v) for v in row] for row in arr]

    np = _NumpyFallback()

try:
    from joblib import load as joblib_load
except ImportError:  # pragma: no cover
    import pickle

    def joblib_load(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)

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

FEATURE_COLS = [
    "TR_z",
    "vol_ratio",
    "CVD_z",
    "dist_slow_5m",
    "mom3",
    "atr5m",
]

FEATURE_COLS_SHORT_5M = [
    "TR_z",
    "vol_ratio",
    "CVD_z",
    "dist_slow_5m",
    "mom3",
    "atr5m",
    "rsi_14_z",
    "wick_upper_ratio",
    "vwap_dist",
    "vel_1m",
    "sell_pressure",
]

LONG_PROBA_THRESHOLD = 0.70
SHORT_PROBA_THRESHOLD = 0.55

LONG_TP_ATR_MULT = 1.0
LONG_SL_ATR_MULT = 1.0
SHORT_TP_ATR_MULT = 1.0
SHORT_SL_ATR_MULT = 1.0

FEATURE_TR_WINDOW = 50
FEATURE_CVD_WINDOW = 50
FEATURE_VOLUME_WINDOW = 10
FEATURE_ATR_WINDOW = 100
FEATURE_CLOSE_WINDOW = 120
LONG_MODEL_PATH = Path(__file__).with_name("ml_model_tp.pkl")
SHORT_MODEL_PATH = Path(__file__).with_name("ml_model_short_5m.pkl")


def _format_ml_features_line(symbol: str, features: dict) -> str:
    """Return a human readable representation of the ML features."""

    def _fmt(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "nan"

    return (
        f"[ML-FEATURES] {symbol} | "
        f"TR_z={_fmt(features.get('tr_z'))}, "
        f"vol_ratio={_fmt(features.get('vol_ratio'))}, "
        f"CVD_z={_fmt(features.get('cvd_z'))}, "
        f"dist_slow_5m={_fmt(features.get('dist_slow_5m'))}, "
        f"mom3={_fmt(features.get('mom3'))}, "
        f"atr5m={_fmt(features.get('atr5m'))}, "
        f"p_long={_fmt(features.get('p_long'))}, "
        f"p_short={_fmt(features.get('p_short'))}"
    )


def _format_ml_short_features_line(symbol: str, features: dict) -> str:
    """Return a human readable representation of the short-only ML features."""

    def _fmt(value):
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "nan"

    return (
        f"[ML-FEATURES-SHORT] {symbol} | "
        f"TR_z={_fmt(features.get('TR_z') or features.get('tr_z'))}, "
        f"vol_ratio={_fmt(features.get('vol_ratio'))}, "
        f"CVD_z={_fmt(features.get('CVD_z') or features.get('cvd_z'))}, "
        f"dist_slow_5m={_fmt(features.get('dist_slow_5m'))}, "
        f"mom3={_fmt(features.get('mom3'))}, "
        f"atr5m={_fmt(features.get('atr5m'))}, "
        f"rsi_14_z={_fmt(features.get('rsi_14_z'))}, "
        f"wick_upper_ratio={_fmt(features.get('wick_upper_ratio'))}, "
        f"vwap_dist={_fmt(features.get('vwap_dist'))}, "
        f"vel_1m={_fmt(features.get('vel_1m'))}, "
        f"sell_pressure={_fmt(features.get('sell_pressure'))}, "
        f"p_short={_fmt(features.get('p_short'))}"
    )


def _normalize_class_label(label) -> str:
    """Return a normalized representation for class labels.

    Binance models may persist the class names as uppercase strings, lowercase
    strings or even objects such as enums.  Converting them to uppercase strings
    lets us perform reliable comparisons when mapping probabilities to
    ``LONG``/``SHORT`` predictions.
    """

    if isinstance(label, str):
        return label.strip().upper()
    return str(label).strip().upper()


def _extract_long_short_probabilities(model, proba_row):
    """Return ``(p_long, p_short)`` honoring the model class ordering."""

    if proba_row is None:
        return 0.0, 0.0

    try:
        total = len(proba_row)
    except TypeError:
        proba_row = [proba_row]
        total = 1

    def _value_at(idx):
        if idx is None or idx < 0 or idx >= total:
            return None
        try:
            return float(proba_row[idx])
        except (TypeError, ValueError):
            return None

    classes = getattr(model, "classes_", None)
    idx_long = idx_short = None
    if classes is not None:
        normalized = [_normalize_class_label(c) for c in classes]
        for idx, label in enumerate(normalized):
            if label == "LONG" and idx_long is None:
                idx_long = idx
            elif label == "SHORT" and idx_short is None:
                idx_short = idx

    p_long = _value_at(idx_long)
    p_short = _value_at(idx_short)

    if p_long is None:
        if idx_long is not None:
            p_long = _value_at(idx_long)
        elif total > 1:
            p_long = _value_at(1)
        else:
            p_long = _value_at(0)

    if p_short is None:
        if idx_short is not None:
            p_short = _value_at(idx_short)
        elif total > 1:
            p_short = _value_at(0)

    if p_long is None and p_short is not None:
        p_long = max(0.0, min(1.0, 1.0 - p_short))
    if p_short is None and p_long is not None:
        p_short = max(0.0, min(1.0, 1.0 - p_long))

    if p_long is None:
        p_long = 0.0
    if p_short is None:
        p_short = 0.0

    return p_long, p_short


async def _send_telegram_message(text: str) -> None:
    """Send ``text`` to the configured Telegram chat with retries."""

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    max_retries = 3
    delay = 1

    async with aiohttp.ClientSession() as session:
        for attempt in range(max_retries):
            try:
                response = await session.post(url, data=payload)
                if 200 <= response.status < 300:
                    return
                body = await response.text()
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[ERROR Telegram] Status {response.status}: {body}",
                )
            except Exception as exc:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    "[ERROR Telegram] No se pudo enviar mensaje, error:",
                    exc,
                )
            if attempt < max_retries - 1:
                await asyncio.sleep(delay)
                delay *= 2

    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "[ERROR Telegram] Se agotaron los reintentos",
    )


def _is_insufficient_funds_error(exc: Exception) -> bool:
    """Return ``True`` if *exc* indicates insufficient margin or balance."""

    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in {-2019, -2021, -30013}:
        return True
    message = str(exc).lower()
    keywords = [
        "insufficient margin",
        "insufficient balance",
        "not enough balance",
        "insufficient position",
    ]
    return any(keyword in message for keyword in keywords)

FIXED_SYMBOLS = [
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "LTCUSDT",
    "OPUSDT",
    "SUIUSDT",
    "TONUSDT",
    "BCHUSDT",
    "APTUSDT",
    "FILUSDT",
    "ATOMUSDT",
    "INJUSDT",
    "AXSUSDT",
    "RUNEUSDT",
    "STXUSDT",
    "GALAUSDT",
    "SANDUSDT",
    "EGLDUSDT",
    "MINAUSDT",
    "IMXUSDT",
    "BLURUSDT",
    "1INCHUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "MANAUSDT",
    "ORDIUSDT",
    "WIFUSDT",
    "JUPUSDT",
    "ENSUSDT",
    "ARUSDT",
    "SFPUSDT",
    "CHZUSDT",
    "TWTUSDT",
    "HBARUSDT",
]

# Cada cuánto enviamos ping al WebSocket
WS_PING_INTERVAL = 10
WS_PING_TIMEOUT = 60

# Cada cuánto re-filtramos símbolos (en segundos)
REFILTER_INTERVAL = 3600  # 1 hora

# Zona horaria local
LOCAL_TZ = ZoneInfo("America/Asuncion")

# Número de velas iniciales para precargar datos
INIT_CANDLES = 120

# Periodo de la EMA de 1 minuto usada en el filtro de proximidad al precio
EMA_PERIOD = 9

# Número de períodos para el cálculo del ATR en 5 minutos
ATR_PERIOD = 14

# Tamaño máximo del historial de TR en 1m
TR_HISTORY_1M_MAXLEN = ATR_PERIOD

# Intervalo de chequeo para monitorear las órdenes de cierre
ORDER_CHECK_INTERVAL = 1  # Segundos


_MODEL_CACHE = {}
_MODEL_ATTEMPTED = set()


def _nanmedian(values):
    cleaned = sorted(v for v in values if not math.isnan(v))
    if not cleaned:
        return math.nan
    mid = len(cleaned) // 2
    if len(cleaned) % 2:
        return cleaned[mid]
    return (cleaned[mid - 1] + cleaned[mid]) / 2


def _rolling_zscore(history: Deque[float], window: int) -> float:
    """Return the z-score using ddof=1 and zero when history is insufficient."""

    n = len(history)
    if n < window or window <= 1:
        return 0.0
    recent = list(history)[-window:]
    mean = sum(recent) / window
    variance = sum((v - mean) ** 2 for v in recent) / (window - 1)
    if variance <= 0:
        return 0.0
    std = math.sqrt(variance)
    if std == 0:
        return 0.0
    return (recent[-1] - mean) / std


def _load_trained_model(path: Path | str):
    global _MODEL_CACHE, _MODEL_ATTEMPTED

    model_path = Path(path)
    if model_path in _MODEL_ATTEMPTED:
        return _MODEL_CACHE.get(model_path)

    _MODEL_ATTEMPTED.add(model_path)
    if not model_path.exists():
        print(f"[ML-MODEL][ERROR] No se encontró el archivo de modelo: {model_path}")
        logger.warning("Modelo ML no encontrado en %s", model_path)
        return None
    try:
        print(f"[ML-MODEL] Cargando modelo desde: {model_path}")
        _MODEL_CACHE[model_path] = joblib_load(model_path)
        print("[ML-MODEL] Modelo cargado correctamente.")
        logger.info("Modelo ML cargado desde %s", model_path)
    except Exception as exc:
        logger.exception("Error al cargar el modelo ML", exc_info=exc)
        _MODEL_CACHE[model_path] = None
    return _MODEL_CACHE.get(model_path)


def count_decimal_places(value: str) -> int:
    """Return the number of decimal places for a numeric string.

    Trailing zeros are ignored so that values like ``"0.0500"`` yield ``2``.
    Using :class:`~decimal.Decimal` ensures the precision is computed
    directly from the original string without floating point artifacts.
    """

    d = Decimal(value)
    return max(0, -d.normalize().as_tuple().exponent)


async def place_futures_order_async(
    client,
    bot,
    sym,
    signal,
    entry,
    sl,
    tp1,
    atr1m=None,
):
    """Envía una orden de mercado y programa las órdenes de salida.

    Se envía una orden ``MARKET`` para abrir la posición, junto con un
    ``STOP_MARKET`` y un único ``TAKE_PROFIT_MARKET`` basados en niveles de
    ATR. No se utiliza trailing stop. Cuando la posición se cierra, las
    órdenes pendientes se cancelan. Cumple además con:

      • stepSize y minQty  (LOT_SIZE)
      • tickSize           (PRICE_FILTER)
      • minNotional (si existe; en caso contrario se omite)
    """
    now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")

    # 1) Notificar a Telegram (si falla, se ignora)
    atr_5m = bot.atr_values.get(sym) if hasattr(bot, "atr_values") else None
    atr_5m_str = f"{atr_5m:.6f}" if atr_5m is not None else "None"
    atr1m_str = f"{atr1m:.6f}" if atr1m is not None else "None"
    # Entry se usa como precio de cierre de la vela de 1m
    entry_str = f"{entry:.6f}"
    close1m_str = entry_str

    symbol_debug = None
    last_debug = getattr(bot, "_last_debug", None)
    if last_debug and hasattr(last_debug, "get"):
        candidate_debug = last_debug.get(sym, {})
        if isinstance(candidate_debug, dict):
            symbol_debug = candidate_debug

    price_line = f"Entry: {entry_str}  SL: {sl:.6f}  TP: {tp1:.6f}\n"

    metrics_line = " | ".join(
        [
            f"Close1m: {close1m_str}",
            f"ATR5m: {atr_5m_str}",
            f"ATR1m: {atr1m_str}",
        ]
    )

    ml_features = {}
    ml_features_short = {}
    if isinstance(symbol_debug, dict):
        stored_features = symbol_debug.get("ml_features")
        if isinstance(stored_features, dict):
            ml_features = stored_features
        stored_short_features = symbol_debug.get("ml_features_short")
        if isinstance(stored_short_features, dict):
            ml_features_short = stored_short_features
    features_line = _format_ml_features_line(sym, ml_features)
    features_short_line = (
        "\n" + _format_ml_short_features_line(sym, ml_features_short)
        if ml_features_short
        else ""
    )

    telegram_text = (f"🔔 {signal.upper()} {sym}\n" + price_line + metrics_line) + f"\n{features_line}{features_short_line}"

    await _send_telegram_message(telegram_text)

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

    # 11) Cantidad asignada al TP (posición completa)
    tp_quantity = quantity

    # 12) Ajustar SL/TP para que no queden en el mismo precio que la entrada
    #     (un valor redondeado igual al precio actual se completa de inmediato
    #     en Binance). Nos aseguramos de dejar al menos 1 tick de separación.
    entry_rounded = float(f"{entry:.{precision_price}f}")
    min_offset = tick_size
    if signal == "long":
        if entry_rounded - sl < min_offset:
            sl = entry_rounded - min_offset
        if tp1 - entry_rounded < min_offset:
            tp1 = entry_rounded + min_offset
    else:  # short
        if entry_rounded - tp1 < min_offset:
            tp1 = entry_rounded - min_offset
        if sl - entry_rounded < min_offset:
            sl = entry_rounded + min_offset

    # 13) Formatear SL y TPs al tickSize correspondiente
    sl_price = f"{sl:.{precision_price}f}"
    tp1_price = f"{tp1:.{precision_price}f}"
    print(
        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
        "– SL formateado:",
        sl_price,
        "TP:",
        tp1_price,
    )

    # 13bis) Verificar que el TP cubra al menos la comisión estimada (0,1%)
    price_diff = tp1 - entry if signal == "long" else entry - tp1
    gross_profit = quantity_num * price_diff
    estimated_commission = quantity_num * float(entry) * 0.001
    if gross_profit <= estimated_commission:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– TP descartado: ganancia bruta",
            gross_profit,
            "<= comisión estimada",
            estimated_commission,
        )
        return False

    # 14) Enviar orden de mercado (MARKET)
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
        if _is_insufficient_funds_error(e):
            await _send_telegram_message(
                (
                    f"⚠️ {signal.upper()} {sym}\n"
                    "Orden no ejecutada por fondos insuficientes. "
                    f"Qty={quantity} Entry={entry_str}"
                )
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
        if _is_insufficient_funds_error(e):
            await _send_telegram_message(
                (
                    f"⚠️ {signal.upper()} {sym}\n"
                    "Orden no ejecutada por fondos insuficientes. "
                    f"Qty={quantity} Entry={entry_str}"
                )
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

    # 15) Programar SL y TP dentro de una transacción lógica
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
            quantity=tp_quantity,
            reduceOnly=True,
        )
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            f"– TP programado a {tp1_price} qty={tp_quantity}"
        )
        tp_ids = [tp_order1["orderId"]]
        tp1_id = tp_order1["orderId"]
        if hasattr(bot, "active_trades"):
            trade_info = {
                "close_side": opposite,
                "stop_order_id": sl_order["orderId"],
                "tp_order_ids": tp_ids,
                "tp1_order_id": tp1_id,
                "entry_price": float(f"{entry:.{precision_price}f}"),
                "precision_price": precision_price,
                "tp1_filled": False,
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
    def __init__(
        self,
        api_key,
        api_secret,
        enable_dashboard=False,
        ml_model=None,
        ml_model_long=None,
        ml_model_short=None,
    ):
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

        # Modo depuración para imprimir detalles de órdenes
        self.debug_order_info = False

        # Últimos valores mostrados en _debug_state por símbolo
        self._last_debug = {}

        # Modelos ML precargados
        self.ml_model_long = (
            ml_model_long
            if ml_model_long is not None
            else ml_model
            if ml_model is not None
            else _load_trained_model(LONG_MODEL_PATH)
        )
        self.ml_model_short = (
            ml_model_short if ml_model_short is not None else _load_trained_model(SHORT_MODEL_PATH)
        )

        # Buffers de features por símbolo
        self.ml_feature_state = {}
        self.ml_feature_state_short_5m = {}

        # Últimas probabilidades SHORT por símbolo
        self.last_short_probability = {}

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

        open_5m = previous_values.get("open_5m")
        close_5m = previous_values.get("close_5m")
        high_5m = previous_values.get("high_5m")
        low_5m = previous_values.get("low_5m")

        atr_5m = self.atr_values.get(sym, 0)

        updated_values = {
            "atr_5m": atr_5m,
        }
        if ema9_1m is not None:
            updated_values["ema9_1m"] = ema9_1m
        if ema26_1m is not None:
            updated_values["ema26_1m"] = ema26_1m

        last = {**previous_values, **updated_values}

        if (
            close_price is not None
            and open_price is not None
            and high_val is not None
            and low_val is not None
        ):
            updates = {
                "close_price": close_price,
                "open_price": open_price,
                "high_val": high_val,
                "low_val": low_val,
            }
            if ema9_1m is not None:
                updates["ema9_1m"] = ema9_1m
            if ema26_1m is not None:
                updates["ema26_1m"] = ema26_1m
            last.update(updates)

        self._last_debug[sym] = last

        close_str = f"{close_price:.6f}" if close_price is not None else "None"
        atr_5m_str = f"{atr_5m:.6f}"

        log_parts = [
            f"[DEBUG_reader] Close1m: {close_str}",
            f"ATR5m: {atr_5m_str}",
        ]

        ml_features = last.get("ml_features")
        if isinstance(ml_features, dict):
            log_parts.append(_format_ml_features_line(sym, ml_features))

        ml_features_short = last.get("ml_features_short")
        if isinstance(ml_features_short, dict):
            log_parts.append(_format_ml_short_features_line(sym, ml_features_short))

        print(datetime.now(LOCAL_TZ).strftime("%H:%M:%S"), " ".join(log_parts))

    def _get_feature_buffers(self, sym):
        state = self.ml_feature_state.get(sym)
        if state is None:
            state = {
                "tr": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "volume": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "cvd": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "close": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "atr": deque(maxlen=FEATURE_ATR_WINDOW),
            }
            self.ml_feature_state[sym] = state
        return state

    def _get_feature_buffers_short_5m(self, sym):
        state = self.ml_feature_state_short_5m.get(sym)
        if state is None:
            state = {
                "tr": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "volume": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "cvd": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "close": deque(maxlen=FEATURE_CLOSE_WINDOW),
                "atr": deque(maxlen=FEATURE_ATR_WINDOW),
                "rsi": deque(maxlen=FEATURE_CLOSE_WINDOW),
            }
            self.ml_feature_state_short_5m[sym] = state
        return state

    def _sanitize_atr5m(self, sym, atr_value):
        buffers = self._get_feature_buffers(sym)
        history = buffers["atr"]
        value = float(atr_value) if atr_value is not None else math.nan
        if value == 0:
            value = math.nan
        history.append(value)
        window = list(history)[-FEATURE_ATR_WINDOW:]
        median_val = _nanmedian(window) if window else math.nan
        cleaned = value
        if math.isnan(cleaned) and not math.isnan(median_val):
            cleaned = median_val
        if math.isnan(cleaned):
            for v in reversed(history):
                if not math.isnan(v):
                    cleaned = v
                    break
        if math.isnan(cleaned):
            for v in history:
                if not math.isnan(v):
                    cleaned = v
                    break
        if math.isnan(cleaned):
            cleaned = 0.0
        history[-1] = cleaned
        return cleaned

    def _sanitize_atr5m_short(self, sym, atr_value, buffers=None, update=True):
        buffers = buffers if buffers is not None else self._get_feature_buffers_short_5m(sym)
        history = buffers["atr"] if update else deque(buffers["atr"], maxlen=buffers["atr"].maxlen)
        value = float(atr_value) if atr_value is not None else math.nan
        if value == 0:
            value = math.nan
        history.append(value)
        window = list(history)[-FEATURE_ATR_WINDOW:]
        median_val = _nanmedian(window) if window else math.nan
        cleaned = value
        if math.isnan(cleaned) and not math.isnan(median_val):
            cleaned = median_val
        if math.isnan(cleaned):
            for v in reversed(history):
                if not math.isnan(v):
                    cleaned = v
                    break
        if math.isnan(cleaned):
            for v in history:
                if not math.isnan(v):
                    cleaned = v
                    break
        if math.isnan(cleaned):
            cleaned = 0.0
        history[-1] = cleaned
        return cleaned

    def _calculate_ml_features(self, sym, bar, tr_value):
        if tr_value is None:
            return None

        buffers = self._get_feature_buffers(sym)
        atr5m = self._sanitize_atr5m(sym, bar.get("atr5m"))
        if atr5m is None or atr5m <= 0 or math.isnan(atr5m):
            return None

        buffers["tr"].append(tr_value)
        volume = float(bar.get("volume", 0.0))
        buffers["volume"].append(volume)
        taker_buy = float(bar.get("taker_buy_base_volume", 0.0))
        sell = max(volume - taker_buy, 0.0)
        cvd_delta = taker_buy - sell
        buffers["cvd"].append(cvd_delta)
        close_price = float(bar.get("close", 0.0))
        buffers["close"].append(close_price)

        if len(buffers["tr"]) < FEATURE_TR_WINDOW:
            tr_z = 0.0
        else:
            tr_z = _rolling_zscore(buffers["tr"], FEATURE_TR_WINDOW)

        if len(buffers["cvd"]) < FEATURE_CVD_WINDOW:
            cvd_z = 0.0
        else:
            cvd_z = _rolling_zscore(buffers["cvd"], FEATURE_CVD_WINDOW)

        if len(buffers["volume"]) < FEATURE_VOLUME_WINDOW:
            vol_ratio = 0.0
        else:
            recent_vol = list(buffers["volume"])[-FEATURE_VOLUME_WINDOW:]
            vol_ma = sum(recent_vol) / FEATURE_VOLUME_WINDOW
            vol_ratio = volume / vol_ma if vol_ma else 0.0

        ema26_5m = bar.get("ema26_5m")
        if ema26_5m is None:
            return None

        closes = list(buffers["close"])
        if len(closes) < 4:
            mom3 = 0.0
        else:
            close_shift3 = closes[-4]
            mom3 = (close_price - close_shift3) / atr5m

        dist_slow_5m = (close_price - ema26_5m) / atr5m

        features = {
            "tr_z": tr_z,
            "vol_ratio": vol_ratio,
            "cvd_z": cvd_z,
            "dist_slow_5m": dist_slow_5m,
            "mom3": mom3,
            "atr5m": atr5m,
            "close_price": close_price,
        }

        return features

    def _calculate_ml_features_short_5m(self, sym, bar, tr_value, update_buffers=True):
        if tr_value is None:
            return None

        try:
            buffers = self._get_feature_buffers_short_5m(sym)
            working_buffers = (
                buffers
                if update_buffers
                else {
                    "tr": deque(buffers["tr"], maxlen=buffers["tr"].maxlen),
                    "volume": deque(buffers["volume"], maxlen=buffers["volume"].maxlen),
                    "cvd": deque(buffers["cvd"], maxlen=buffers["cvd"].maxlen),
                    "close": deque(buffers["close"], maxlen=buffers["close"].maxlen),
                    "atr": deque(buffers["atr"], maxlen=buffers["atr"].maxlen),
                    "rsi": deque(buffers["rsi"], maxlen=buffers["rsi"].maxlen),
                }
            )
            atr5m = self._sanitize_atr5m_short(
                sym, bar.get("atr5m"), buffers=working_buffers, update=update_buffers
            )
            if atr5m is None or atr5m <= 0 or math.isnan(atr5m):
                return None

            working_buffers["tr"].append(tr_value)
            volume = float(bar.get("volume", 0.0))
            working_buffers["volume"].append(volume)
            taker_buy = float(bar.get("taker_buy_base_volume", 0.0))
            sell = max(volume - taker_buy, 0.0)
            cvd_delta = taker_buy - sell
            working_buffers["cvd"].append(cvd_delta)
            close_price = float(bar.get("close", 0.0))
            working_buffers["close"].append(close_price)

            if len(working_buffers["tr"]) < FEATURE_TR_WINDOW:
                tr_z = 0.0
            else:
                tr_z = _rolling_zscore(working_buffers["tr"], FEATURE_TR_WINDOW)

            if len(working_buffers["cvd"]) < FEATURE_CVD_WINDOW:
                cvd_z = 0.0
            else:
                cvd_z = _rolling_zscore(working_buffers["cvd"], FEATURE_CVD_WINDOW)

            if len(working_buffers["volume"]) < FEATURE_VOLUME_WINDOW:
                vol_ratio = 0.0
            else:
                recent_vol = list(working_buffers["volume"])[-FEATURE_VOLUME_WINDOW:]
                vol_ma = sum(recent_vol) / FEATURE_VOLUME_WINDOW
                vol_ratio = volume / vol_ma if vol_ma else 0.0

            ema26_5m = bar.get("ema26_5m")
            if ema26_5m is None:
                return None

            closes = list(working_buffers["close"])
            if len(closes) < 4:
                mom3 = 0.0
            else:
                close_shift3 = closes[-4]
                mom3 = (close_price - close_shift3) / atr5m if atr5m else 0.0

            dist_slow_5m = (close_price - ema26_5m) / atr5m if atr5m else 0.0

            rsi_14_z = None
            if len(closes) >= 15:
                deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
                recent = deltas[-14:]
                gains = [d for d in recent if d > 0]
                losses = [-d for d in recent if d < 0]
                avg_gain = sum(gains) / 14 if gains else 0.0
                avg_loss = sum(losses) / 14 if losses else 0.0
                if avg_gain == 0 and avg_loss == 0:
                    rsi_value = 50.0
                elif avg_loss == 0:
                    rsi_value = 100.0
                else:
                    rs = avg_gain / avg_loss
                    rsi_value = 100 - (100 / (1 + rs))
                working_buffers["rsi"].append(rsi_value)
                rsi_14_z = _rolling_zscore(
                    working_buffers["rsi"], min(len(working_buffers["rsi"]), FEATURE_TR_WINDOW)
                )

            if rsi_14_z is None:
                return None

            high_val = float(bar.get("high", 0.0))
            low_val = float(bar.get("low", 0.0))
            open_val = float(bar.get("open", 0.0))
            body_top = max(open_val, close_price)
            range_val = high_val - low_val
            wick_upper_ratio = (high_val - body_top) / range_val if range_val else 0.0

            typical_price = (high_val + low_val + close_price) / 3 if range_val or close_price else close_price
            vwap_dist = (close_price - typical_price) / atr5m if atr5m else 0.0

            closes_1m = self.closes_history.get(sym)
            vel_1m = None
            if closes_1m and len(closes_1m) >= 6:
                close_prev = closes_1m[-6]
                vel_1m = (closes_1m[-1] - close_prev) / 5
            elif closes_1m and len(closes_1m) >= 2:
                vel_1m = closes_1m[-1] - closes_1m[-2]

            if vel_1m is None:
                return None

            vel_1m = vel_1m / atr5m if atr5m else 0.0

            sell_pressure = (volume - taker_buy) / volume if volume else 0.0

            features = {
                "TR_z": tr_z,
                "vol_ratio": vol_ratio,
                "CVD_z": cvd_z,
                "dist_slow_5m": dist_slow_5m,
                "mom3": mom3,
                "atr5m": atr5m,
                "rsi_14_z": rsi_14_z,
                "wick_upper_ratio": wick_upper_ratio,
                "vwap_dist": vwap_dist,
                "vel_1m": vel_1m,
                "sell_pressure": sell_pressure,
                "close_price": close_price,
            }

            return features
        except Exception as exc:  # pragma: no cover - logging/handling
            logger.exception("Error al calcular features SHORT 5m", exc_info=exc)
            return None

    def _store_short_features(self, sym, features, p_short):
        snapshot = {**features, "p_short": p_short}
        self._last_debug.setdefault(sym, {}).setdefault("ml_features_short", {}).update(snapshot)
        return snapshot

    def _predict_probability(self, model, feature_vector, columns):
        if model is None:
            return None

        try:
            x = np.array([feature_vector], dtype=float)
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            x_df = pd.DataFrame(x, columns=columns)
            proba = model.predict_proba(x_df)
            row = proba[0]
            classes = getattr(model, "classes_", None)
            idx_class_1 = None
            if classes is not None:
                for idx, class_label in enumerate(classes):
                    if class_label == 1:
                        idx_class_1 = idx
                        break

            if idx_class_1 is None:
                idx_class_1 = 1 if len(row) > 1 else 0

            return float(row[idx_class_1])
        except Exception as exc:  # pragma: no cover - logging/handling
            logger.exception("Error al obtener predict_proba", exc_info=exc)
            return None

    def _predict_long_probability(self, features):
        feature_vector = [
            features.get("tr_z", 0.0),
            features.get("vol_ratio", 0.0),
            features.get("cvd_z", 0.0),
            features.get("dist_slow_5m", 0.0),
            features.get("mom3", 0.0),
            features.get("atr5m", 0.0),
        ]

        proba = self._predict_probability(self.ml_model_long, feature_vector, FEATURE_COLS)
        return proba if proba is not None else 0.0

    def _predict_short_probability_5m(self, features):
        feature_vector = [
            features.get("TR_z", 0.0),
            features.get("vol_ratio", 0.0),
            features.get("CVD_z", 0.0),
            features.get("dist_slow_5m", 0.0),
            features.get("mom3", 0.0),
            features.get("atr5m", 0.0),
            features.get("rsi_14_z", 0.0),
            features.get("wick_upper_ratio", 0.0),
            features.get("vwap_dist", 0.0),
            features.get("vel_1m", 0.0),
            features.get("sell_pressure", 0.0),
        ]

        proba = self._predict_probability(
            self.ml_model_short, feature_vector, FEATURE_COLS_SHORT_5M
        )
        return proba if proba is not None else 0.0

    def _dual_ml_decision(self, p_long, p_short, atr_value, close_price):
        if atr_value is None or atr_value <= 0:
            return None

        if p_long >= LONG_PROBA_THRESHOLD and p_long >= p_short:
            side = "LONG"
            tp_price = close_price + LONG_TP_ATR_MULT * atr_value
            sl_price = close_price - LONG_SL_ATR_MULT * atr_value
        elif p_short >= SHORT_PROBA_THRESHOLD and p_short > p_long:
            side = "SHORT"
            tp_price = close_price - SHORT_TP_ATR_MULT * atr_value
            sl_price = close_price + SHORT_SL_ATR_MULT * atr_value
        else:
            return None

        return side, tp_price, sl_price

    def get_ml_signal_for_latest_bar(self, sym, bar, tr_value, is_warmup=False):
        if tr_value is None:
            return None

        features = self._calculate_ml_features(sym, bar, tr_value)
        if features is None:
            return None

        if self.ml_model_long is None:
            return None

        p_long = self._predict_long_probability(features)
        p_short = self.last_short_probability.get(sym)

        if p_short is None and self.ml_model_short is not None:
            fallback_vector = [
                features.get("tr_z", 0.0),
                features.get("vol_ratio", 0.0),
                features.get("cvd_z", 0.0),
                features.get("dist_slow_5m", 0.0),
                features.get("mom3", 0.0),
                features.get("atr5m", 0.0),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
            p_short = self._predict_probability(
                self.ml_model_short, fallback_vector, FEATURE_COLS_SHORT_5M
            )

        p_short = p_short if p_short is not None else 0.0

        feature_snapshot = {
            "tr_z": features["tr_z"],
            "vol_ratio": features["vol_ratio"],
            "cvd_z": features["cvd_z"],
            "dist_slow_5m": features["dist_slow_5m"],
            "mom3": features["mom3"],
            "atr5m": features["atr5m"],
            "p_long": p_long,
            "p_short": p_short,
        }

        self._last_debug.setdefault(sym, {}).update({"ml_features": feature_snapshot})

        if not is_warmup:
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                _format_ml_features_line(sym, feature_snapshot),
            )

        if is_warmup:
            return None

        decision = self._dual_ml_decision(
            p_long,
            p_short,
            features.get("atr5m"),
            features.get("close_price"),
        )

        if decision is None:
            return None

        side, tp_price, sl_price = decision
        entry_price = features["close_price"]

        entry_time = bar.get("open_time_local")
        if isinstance(entry_time, datetime):
            entry_time = entry_time.isoformat()

        return {
            "symbol": sym,
            "side": side,
            "entry_price": entry_price,
            "tp_price": tp_price,
            "sl_price": sl_price,
            "entry_time": entry_time,
            "p_long": p_long,
            "p_short": p_short,
            "atr5m": features["atr5m"],
        }

    async def _monitor_trade(self, sym):
        """Monitorea la posición y cancela las órdenes de cierre cuando se cierra."""
        while sym in self.active_trades:
            trade = self.active_trades.get(sym)
            await asyncio.sleep(ORDER_CHECK_INTERVAL)
            if trade is None:
                continue

            # Verificar si se debe mover el SL a break-even
            tp1_id = trade.get("tp1_order_id")
            if tp1_id and not trade.get("tp1_filled"):
                try:
                    tp1_info = await self.client.futures_get_order(symbol=sym, orderId=tp1_id)
                    if tp1_info and tp1_info.get("status") == "FILLED":
                        trade["tp1_filled"] = True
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
        await self._warmup_history()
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

    def _ensure_short_features_after_warmup(self, sym, bar5):
        if not bar5:
            return
        tr_history = self.tr_history_5m.get(sym)
        tr_value = tr_history[-1] if tr_history else None
        if tr_value is None:
            return

        short_features = self._calculate_ml_features_short_5m(
            sym, bar5, tr_value, update_buffers=False
        )
        if short_features is None:
            return

        p_short = self._predict_short_probability_5m(short_features)
        self.last_short_probability[sym] = p_short
        self._store_short_features(sym, short_features, p_short)

    async def _warmup_history(self):
        if not self.symbols:
            return
        print("[WARMUP] Iniciando precarga histórica para símbolos...")
        for sym in self.symbols:
            try:
                candles_1m = await self.client.futures_klines(
                    symbol=sym, interval="1m", limit=60
                )
                candles_5m = await self.client.futures_klines(
                    symbol=sym, interval="5m", limit=60
                )
            except Exception as exc:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    f"[WARMUP] Error al pedir historial de {sym}:",
                    exc,
                )
                continue

            len_1m = len(candles_1m)
            len_5m = len(candles_5m)
            print(f"[WARMUP] {sym}: velas 1m={len_1m}, velas 5m={len_5m}")

            parsed_candles_5m = []
            for candle in candles_5m:
                bar5 = self._parse_rest_kline(candle)
                if bar5 is None:
                    continue
                parsed_candles_5m.append(bar5)
                await self._handle_kline_5m(sym, bar5, is_warmup=True)

            for candle in candles_1m:
                bar1 = self._parse_rest_kline(candle)
                if bar1 is None:
                    continue
                await self._handle_kline_1m(sym, bar1, is_warmup=True)

            if parsed_candles_5m:
                self._ensure_short_features_after_warmup(sym, parsed_candles_5m[-1])

        print("[WARMUP] Finalizado. Iniciando WebSocket en modo live.")

    def _parse_ws_kline(self, kline):
        if not kline:
            return None
        open_time = int(kline.get("t", 0))
        close_time = int(kline.get("T", 0))
        open_time_local = (
            datetime.fromtimestamp(open_time / 1000, tz=LOCAL_TZ)
            if open_time
            else None
        )
        return {
            "open": float(kline.get("o", 0)),
            "high": float(kline.get("h", 0)),
            "low": float(kline.get("l", 0)),
            "close": float(kline.get("c", 0)),
            "volume": float(kline.get("v", 0)),
            "taker_buy_base_volume": float(kline.get("V", 0)),
            "open_time": open_time,
            "close_time": close_time,
            "open_time_local": open_time_local,
            "is_closed": bool(kline.get("x", False)),
        }

    def _parse_rest_kline(self, kline):
        if not kline:
            return None
        try:
            open_time = int(kline[0])
            close_time = int(kline[6]) if len(kline) > 6 else None
            open_time_local = (
                datetime.fromtimestamp(open_time / 1000, tz=LOCAL_TZ)
                if open_time
                else None
            )
            taker_buy = float(kline[9]) if len(kline) > 9 else 0.0
        except (ValueError, TypeError, IndexError):
            return None

        return {
            "open": float(kline[1]),
            "high": float(kline[2]),
            "low": float(kline[3]),
            "close": float(kline[4]),
            "volume": float(kline[5]),
            "taker_buy_base_volume": taker_buy,
            "open_time": open_time,
            "close_time": close_time,
            "open_time_local": open_time_local,
            "is_closed": True,
        }

    async def _handle_kline_1m(self, sym, bar, is_warmup=False):
        if bar is None:
            return
        close_price = float(bar.get("close", 0))
        open_val = float(bar.get("open", 0))
        high_val = float(bar.get("high", 0))
        low_val = float(bar.get("low", 0))
        volume = float(bar.get("volume", 0))
        taker_buy_volume = float(bar.get("taker_buy_base_volume", 0))
        close_time = int(bar.get("close_time") or 0)
        is_closed = bool(bar.get("is_closed", False))
        open_time_local = bar.get("open_time_local")

        required = EMA_PERIOD
        ema9_tmp = None
        ema26_tmp = None
        ema50_tmp = None
        closes_hist = self.closes_history.setdefault(sym, deque(maxlen=INIT_CANDLES))
        if len(closes_hist) >= required:
            prev_ema9 = self.ema9.get(sym)
            prev_ema26 = self.ema26.get(sym)
            prev_ema50 = self.ema50.get(sym)
            if prev_ema9 is None:
                prev_ema9 = sum(list(closes_hist)[-EMA_PERIOD:]) / EMA_PERIOD
            if prev_ema26 is None and len(closes_hist) >= 26:
                prev_ema26 = sum(list(closes_hist)[-26:]) / 26
            ema9_tmp = close_price * (2 / 10) + prev_ema9 * (1 - 2 / 10)
            if prev_ema26 is not None:
                ema26_tmp = close_price * (2 / 27) + prev_ema26 * (1 - 2 / 27)
            ema50_tmp = (
                close_price
                if prev_ema50 is None
                else close_price * (2 / 51) + prev_ema50 * (1 - 2 / 51)
            )

        if not is_closed and not is_warmup:
            self._debug_state(
                sym,
                close_price=close_price,
                open_price=open_val,
                high_val=high_val,
                low_val=low_val,
                ema9_1m=ema9_tmp,
                ema26_1m=ema26_tmp,
            )

        if len(closes_hist) < required:
            return

        now_ts = time.time()

        if is_closed:
            closes_hist.append(close_price)
            high_hist = self.high_history.setdefault(sym, deque(maxlen=INIT_CANDLES))
            low_hist = self.low_history.setdefault(sym, deque(maxlen=INIT_CANDLES))
            high_hist.append(high_val)
            low_hist.append(low_val)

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

            debug_entry = self._last_debug.setdefault(sym, {})

            if not is_warmup:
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

            oc = self.last_oc_5m.get(sym, {})
            debug_entry.update(
                {
                    "open_5m": oc.get("open"),
                    "close_5m": oc.get("close"),
                    "high_5m": oc.get("high"),
                    "low_5m": oc.get("low"),
                }
            )

            bar_payload = {
                "open": open_val,
                "high": high_val,
                "low": low_val,
                "close": close_price,
                "volume": volume,
                "taker_buy_base_volume": taker_buy_volume,
                "ema26_5m": self.ema26_5m.get(sym),
                "atr5m": self.atr_values.get(sym),
                "open_time_local": open_time_local,
            }

            signal = self.get_ml_signal_for_latest_bar(
                sym, bar_payload, tr, is_warmup=is_warmup
            )
            if signal:
                debug_entry.update(
                    {
                        "p_long": signal.get("p_long"),
                        "p_short": signal.get("p_short"),
                    }
                )

            if (
                not is_warmup
                and signal
                and signal.get("atr5m", 0) > 0
                and signal.get("side", "").upper() == "LONG"
            ):
                direction = signal["side"].lower()
                task = asyncio.create_task(
                    place_futures_order_async(
                        self.client,
                        self,
                        sym,
                        direction,
                        signal["entry_price"],
                        signal["sl_price"],
                        signal["tp_price"],
                        atr1m=atr_1m,
                    )
                )
                self._track_order_task(task, sym, now_ts)

    async def _handle_kline_5m(self, sym, bar, is_warmup=False):
        if bar is None:
            return
        close_5m = float(bar.get("close", 0))
        high_5m = float(bar.get("high", 0))
        low_5m = float(bar.get("low", 0))
        open_5m = float(bar.get("open", 0))
        volume_5m = float(bar.get("volume", 0))
        taker_buy_volume_5m = float(bar.get("taker_buy_base_volume", 0))
        is_closed_5m = bool(bar.get("is_closed", False))
        if not is_closed_5m:
            return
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
        if not is_warmup:
            self._debug_state(sym)
        prev9_5 = self.ema9_5m.get(sym)
        prev26_5 = self.ema26_5m.get(sym)
        prev50_5 = self.ema50_5m.get(sym)
        ema9_new = (
            close_5m if prev9_5 is None else close_5m * (2 / 10) + prev9_5 * (1 - 2 / 10)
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

        short_features = self._calculate_ml_features_short_5m(
            sym,
            {
                "open": open_5m,
                "high": high_5m,
                "low": low_5m,
                "close": close_5m,
                "volume": volume_5m,
                "taker_buy_base_volume": taker_buy_volume_5m,
                "ema26_5m": self.ema26_5m.get(sym),
                "atr5m": atr,
            },
            tr,
        )

        if short_features is not None:
            p_short = self._predict_short_probability_5m(short_features)
            self.last_short_probability[sym] = p_short
            short_snapshot = self._store_short_features(sym, short_features, p_short)

            if (
                not is_warmup
                and atr > 0
                and p_short >= SHORT_PROBA_THRESHOLD
                and p_short > 0
            ):
                entry_price = close_5m
                tp_price = entry_price - SHORT_TP_ATR_MULT * atr
                sl_price = entry_price + SHORT_SL_ATR_MULT * atr
                now_ts = time.time()
                task = asyncio.create_task(
                    place_futures_order_async(
                        self.client,
                        self,
                        sym,
                        "short",
                        entry_price,
                        sl_price,
                        tp_price,
                        atr1m=self.atr_values_1m.get(sym),
                    )
                )
                self._track_order_task(task, sym, now_ts)

            if not is_warmup:
                print(
                    datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                    _format_ml_short_features_line(sym, short_snapshot),
                )

        if not is_warmup:
            print(
                datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                f"[DEBUG_5m] Close: {close_5m:.6f} ATR5: {atr:.6f}",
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
                bar = self._parse_ws_kline(data.get("k", {}))
                await self._handle_kline_1m(sym, bar, is_warmup=False)

            elif f"@kline_5m" in stream:
                bar5 = self._parse_ws_kline(data.get("k", {}))
                await self._handle_kline_5m(sym, bar5, is_warmup=False)
            else:
                self._debug_state(sym)


if __name__ == "__main__":
    enable_dash = os.getenv("DASHBOARD") == "1" or "--dashboard" in sys.argv
    try:
        bot = ImbalanceBot(API_KEY, API_SECRET, enable_dashboard=enable_dash)
        asyncio.run(bot.start())
    except KeyboardInterrupt:
        pass
