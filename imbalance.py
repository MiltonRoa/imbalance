import asyncio
import json
import time
import math
from decimal import Decimal
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from collections import deque, defaultdict
from typing import Deque
import os
import sys
import aiohttp
import websockets
from binance import AsyncClient, BinanceAPIException, Client
import logging
try:
    import numpy as _np
    import pandas as _pd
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

    _np = _NumpyFallback()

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
    "atr5m",
    "ATR1m",
    "ATR5m_z",
    "atr_ratio_1m_5m",
    "body_pct",
    "wick_balance",
    "body_to_atr5m",
    "range_to_atr5m",
    "body_pct_lag1",
    "body_pct_lag2",
    "body_pct_lag3",
    "wick_balance_lag1",
    "wick_balance_lag2",
    "wick_balance_lag3",
    "body_dir",
    "body_dir_lag1",
    "body_dir_lag2",
    "body_dir_lag3",
    "close_lag1",
    "close_lag2",
    "close_lag3",
    "mom1_to_atr5m",
    "mom2_to_atr5m",
    "mom3_to_atr5m",
    "ret_log1",
    "ret_log3",
    "close_rel_high10",
    "close_rel_low10",
    "dist_fast_1m",
    "dist_slow_1m",
    "slope_fast_1m",
    "slope_slow_1m",
    "dist_slow_5m",
    "slope_slow_5m",
    "vol_ratio",
    "CVD_z",
    "taker_buy_ratio",
    "taker_buy_imbalance",
]

LONG_PROBA_THRESHOLD = 0.90

LONG_TP_ATR_MULT = 1.5
LONG_SL_ATR_MULT = 1.5

SHORT_MODEL_PATH = Path(__file__).with_name("model_short_1m_v3_lgbm.pkl")
STRUCT_MODEL_PATH = Path(
    __file__
).with_name("struct_short_1m_v1_lgbm_365d_30d.pkl")

# Umbral único para SHORT v3 (sin filtros extra)
SHORT_PROBA_BASE = 0.90

SHORT_TP_ATR_MULT = 1.5
SHORT_SL_ATR_MULT = 1.5

STRUCT_PROBA_THRESHOLD = 0.60

SHORT_COOLDOWN_SECONDS = 300

FEATURE_ATR5M_Z_WINDOW = 200
FEATURE_CVD_WINDOW = 200
FEATURE_VOLUME_WINDOW = 20
FEATURE_BODY_WINDOW = 10
FEATURE_CLOSE_WINDOW = 120
FEATURE_ATR_WINDOW = 200
LONG_MODEL_PATH = Path(__file__).with_name("model_long_1m_v3_lgbm.pkl")
TINY_VALUE = 1e-8
STRUCT_WINDOWS = [12, 36, 120]
STRUCT_EPS = 1e-9


def _format_ml_features_line(symbol: str, features: dict) -> str:
    """Return a human readable representation of all ML features."""

    def _fmt(value):
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return "nan"

    if not isinstance(features, dict) or not features:
        return f"[ML-FEATURES] {symbol} | sin datos"

    pairs = [f"{name}={_fmt(features.get(name))}" for name in FEATURE_COLS]
    if "p_long" in features:
        pairs.append(f"p_long={_fmt(features.get('p_long'))}")
    if "p_short" in features:
        pairs.append(f"p_short={_fmt(features.get('p_short'))}")
    if "p_struct" in features:
        pairs.append(f"p_struct={_fmt(features.get('p_struct'))}")

    lines = []
    chunk = []
    for idx, pair in enumerate(pairs, start=1):
        chunk.append(pair)
        if idx % 6 == 0:
            lines.append(", ".join(chunk))
            chunk = []
    if chunk:
        lines.append(", ".join(chunk))

    header = f"[ML-FEATURES] {symbol}"
    return header + "\n" + "\n".join(lines)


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
    "EGLDUSDT",
    "MINAUSDT",
    "IMXUSDT",
    "BLURUSDT",
    "1INCHUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "ORDIUSDT",
    "WIFUSDT",
    "JUPUSDT",
    "ENSUSDT",
    "ARUSDT",
    "SFPUSDT",
    "CHZUSDT",
    "TWTUSDT",
]

# Cada cuánto enviamos ping al WebSocket
WS_PING_INTERVAL = 10
WS_PING_TIMEOUT = 60

# Cada cuánto re-filtramos símbolos (en segundos)
REFILTER_INTERVAL = 3600  # 1 hora

# Zona horaria local
LOCAL_TZ = ZoneInfo("America/Asuncion")

# Número de velas iniciales para precargar datos
INIT_CANDLES = 300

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


async def futures_create_algo_conditional(
    client,
    *,
    symbol,
    side,
    order_type,
    trigger_price,
    quantity=None,
    close_position=False,
    reduce_only=False,
    client_algo_id=None,
):
    """
    Llama POST /fapi/v1/algoOrder con algoType=CONDITIONAL.

    - order_type será "STOP_MARKET" (SL) o "TAKE_PROFIT_MARKET" (TP).
    - trigger_price va en el parámetro 'triggerPrice' (no 'stopPrice').
    - workingType siempre es "MARK_PRICE".
    - closePosition=true se usa SOLO para SL de cierre total (no enviar quantity ni reduceOnly en ese caso).
    - reduceOnly=true se usa SOLO para TP con quantity (no enviar closePosition en ese caso).
    Devuelve la respuesta y el algoId (si viene como 'algoId').
    """

    params = {
        "algoType": "CONDITIONAL",
        "symbol": symbol,
        "side": side,
        "type": order_type,
        "triggerPrice": str(trigger_price),
        "workingType": "MARK_PRICE",
        "timestamp": int(time.time() * 1000),
    }

    if client_algo_id is not None:
        params["clientAlgoId"] = client_algo_id

    if close_position:
        params["closePosition"] = "true"
    elif reduce_only:
        if quantity is None:
            raise ValueError("quantity es obligatorio cuando reduce_only=True")
        params["reduceOnly"] = "true"
        params["quantity"] = str(quantity)
    elif quantity is not None:
        params["quantity"] = str(quantity)

    resp = await client._request_futures_api(
        "post", "algoOrder", signed=True, data=params
    )
    algo_id = resp.get("algoId") if isinstance(resp, dict) else None
    return resp, algo_id


async def create_algo_sl_tp_orders(client, symbol, side, sl_price, tp_price, tp_quantity):
    """Create STOP/TP algo orders with signing and detailed failure handling."""

    try:
        sl_order, stop_algo_id = await futures_create_algo_conditional(
            client,
            symbol=symbol,
            side=side,
            order_type="STOP_MARKET",
            trigger_price=str(sl_price),
            close_position=True,
        )
    except Exception as exc:
        logger.exception("Error al crear SL (ALGO) para %s", symbol, exc_info=exc)
        await _send_telegram_message(
            "⚠️ ERROR al crear SL/TP (ALGO) "
            f"{symbol}. La posición quedó ABIERTA sin SL/TP.\n{exc}"
        )
        return None, None, None, None

    if tp_quantity is None:
        msg = (
            "No se pudo determinar la cantidad real para TP; se deja la posición abierta"
        )
        logger.error(msg)
        await _send_telegram_message(
            "⚠️ ERROR al crear SL/TP (ALGO) " f"{symbol}. {msg}"
        )
        return sl_order, stop_algo_id, None, None

    try:
        tp_order, tp_algo_id = await futures_create_algo_conditional(
            client,
            symbol=symbol,
            side=side,
            order_type="TAKE_PROFIT_MARKET",
            trigger_price=str(tp_price),
            quantity=tp_quantity,
            reduce_only=True,
        )
    except Exception as exc:
        logger.exception("Error al crear TP (ALGO) para %s", symbol, exc_info=exc)
        await _send_telegram_message(
            "⚠️ ERROR al crear SL/TP (ALGO) "
            f"{symbol}. La posición quedó ABIERTA con SL, sin TP.\n{exc}"
        )
        return sl_order, stop_algo_id, None, None

    return sl_order, stop_algo_id, tp_order, tp_algo_id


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

    Se envía una orden ``MARKET`` para abrir la posición, junto con órdenes
    ``STOP_MARKET`` y ``TAKE_PROFIT_MARKET`` basadas en niveles de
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
    sl_str = f"{sl:.6f}"
    tp1_str = f"{tp1:.6f}"
    close1m_str = entry_str

    symbol_debug = None
    last_debug = getattr(bot, "_last_debug", None)
    if last_debug and hasattr(last_debug, "get"):
        candidate_debug = last_debug.get(sym, {})
        if isinstance(candidate_debug, dict):
            symbol_debug = candidate_debug

    price_line = f"Entry: {entry_str}  SL: {sl_str}  TP: {tp1_str}\n"

    metrics_line = " | ".join(
        [
            f"Close1m: {close1m_str}",
            f"ATR5m: {atr_5m_str}",
            f"ATR1m: {atr1m_str}",
        ]
    )

    ml_features = {}
    if isinstance(symbol_debug, dict):
        stored_features = symbol_debug.get("ml_features")
        if isinstance(stored_features, dict):
            ml_features = stored_features
    features_line = _format_ml_features_line(sym, ml_features)

    telegram_text = (f"🔔 {signal.upper()} {sym}\n" + price_line + metrics_line) + f"\n{features_line}"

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
                await _send_telegram_message(
                    f"⚠️ No se pudo abrir posición {signal.upper()} {sym}\nMotivo: {e}"
                )
                return False
        except Exception as e2:
            print(
                now_str,
                "– ERROR al obtener o ajustar apalancamiento máximo (",
                sym,
                "):",
                e2,
            )
            await _send_telegram_message(
                f"⚠️ No se pudo abrir posición {signal.upper()} {sym}\nMotivo: {e2}"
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
        error_msg = f"[ERROR] Filtros no encontrados para {sym}"
        await _send_telegram_message(
            f"⚠️ No se pudo abrir posición {signal.upper()} {sym}\nMotivo: {error_msg}"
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

    # 11) Cantidad real para TP basada en la posición abierta
    async def _real_tp_quantity():
        delays = [0, 0.2, 0.4, 0.6]
        position_amt = 0.0
        for delay in delays:
            if delay:
                await asyncio.sleep(delay)
            try:
                pos = await client.futures_position_information(symbol=sym)
            except Exception as exc:
                logger.exception(
                    "Error al obtener la posición real para %s", sym, exc_info=exc
                )
                continue

            if isinstance(pos, list) and pos:
                entry = next(
                    (p for p in pos if abs(float(p.get("positionAmt", 0))) > 0), None
                )
            else:
                entry = pos if pos else None
            if entry is None:
                continue

            try:
                position_amt = abs(float(entry.get("positionAmt", 0)))
            except (TypeError, ValueError):
                position_amt = 0.0

            if position_amt > 0:
                break

        tp_qty_num = math.floor(position_amt / step_size) * step_size
        if tp_qty_num < min_qty:
            return None

        tp_qty_str = f"{tp_qty_num:.{precision_qty}f}"
        if float(tp_qty_str) <= 0:
            return None

        return tp_qty_str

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
        tp_quantity = await _real_tp_quantity()
    except BinanceAPIException as e:
        print(
            datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
            "– ERROR ORDEN MARKET (",
            sym,
            "):",
            e,
        )
        await _send_telegram_message(
            f"⚠️ No se pudo abrir posición {signal.upper()} {sym}\nError MARKET: {e}"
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
        await _send_telegram_message(
            f"⚠️ No se pudo abrir posición {signal.upper()} {sym}\nExcepción: {e}"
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
        sl_order, stop_algo_id, tp_order1, tp_algo_id = await create_algo_sl_tp_orders(
            client, sym, opposite, sl_price, tp1_price, tp_quantity
        )

        trade_info = {
            "close_side": opposite,
            "stop_algo_id": stop_algo_id,
            "tp_algo_id": tp_algo_id,
            "entry_price": float(f"{entry:.{precision_price}f}"),
            "precision_price": precision_price,
        }
        bot.active_trades[sym] = trade_info
    except Exception as e:
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")
        print(now_str, "– ERROR al crear SL/TP (ALGO) (", sym, "):", e)
        logger.error("Fallo al programar SL/TP (ALGO) para %s", sym, exc_info=e)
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
        self.close_history = self.closes_history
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
        self.prev_ema50_5m = {}
        self.ema9_5m_hist = {}
        self.ema26_5m_slope = {}

        # Historial de True Range para el ATR de 5 minutos
        self.tr_history_5m = {}
        self.prev_close_5m = {}
        self.atr5m_history = defaultdict(lambda: deque(maxlen=300))

        # Historial de True Range para ATR de 1 minuto
        self.tr_history_1m = {}
        self.prev_close_1m = {}

        # Historial de microestructura
        self.body_pct_history = {}
        self.wick_balance_history = {}
        self.body_dir_history = {}

        # Historial de volumen y CVD
        self.volume_history = {}
        self.cvd_history = {}
        self.cvd_cumulative = {}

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
        self.ml_model_short = _load_trained_model(SHORT_MODEL_PATH)
        self.struct_short_model = _load_trained_model(STRUCT_MODEL_PATH)
        self.struct_feature_names = []
        if self.struct_short_model is not None:
            try:
                feature_names = getattr(self.struct_short_model, "feature_name", None)
                if callable(feature_names):
                    self.struct_feature_names = list(feature_names())
            except Exception as exc:  # pragma: no cover - logging/handling
                logger.exception(
                    "No se pudieron obtener las features del modelo estructural",
                    exc_info=exc,
                )

        # Buffers de features por símbolo
        self.ml_feature_state = {}

        # Historial para el modelo estructural SHORT
        self.struct_history = {}

        # Registro para controlar la impresión de features en consola
        self.last_feature_log = {}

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
        print_output: bool = True,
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

        if print_output:
            log_parts = [
                f"[DEBUG_reader] Close1m: {close_str}",
                f"ATR5m: {atr_5m_str}",
            ]

            now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")
            print(now_str, " ".join(log_parts))

            ml_features = last.get("ml_features")
            if isinstance(ml_features, dict):
                features_report = _format_ml_features_line(sym, ml_features)
                for line in features_report.splitlines():
                    print(now_str, line)

    def _log_features_if_new(
        self,
        sym: str,
        feature_snapshot: dict,
        is_warmup: bool = False,
        force_print: bool = False,
        print_features: bool = True,
    ):
        """Imprime los *features* en consola solo cuando cambian.

        Durante el warmup solo se cachean; una vez en vivo se imprime una
        línea por minuto siguiendo el mismo formato que Telegram.
        """

        if not isinstance(feature_snapshot, dict):
            return

        self._last_debug.setdefault(sym, {})["ml_features"] = feature_snapshot

        close_time = feature_snapshot.get("close_time")
        last_logged = self.last_feature_log.get(sym)

        if is_warmup:
            if close_time is not None:
                self.last_feature_log[sym] = close_time
            return

        if not force_print and close_time is not None and close_time == last_logged:
            return

        if close_time is not None:
            self.last_feature_log[sym] = close_time

        if not print_features:
            return

        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")
        features_report = _format_ml_features_line(sym, feature_snapshot)
        for line in features_report.splitlines():
            print(now_str, line)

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

    def _get_struct_history(self, sym):
        hist = self.struct_history.get(sym)
        if hist is None:
            hist = deque(maxlen=500)
            self.struct_history[sym] = hist
        return hist

    def _build_struct_feature_vector(self, sym):
        history = list(self._get_struct_history(sym))
        if len(history) < 2:
            return None

        effective_history = history[:-1]
        if not effective_history:
            return None

        eps = STRUCT_EPS
        windows = STRUCT_WINDOWS

        ema26_hist = list(self.ema26_5m_hist.get(sym, deque()))
        ema26_now = self.ema26_5m.get(sym)
        ema26_prev_15 = ema26_hist[-16] if len(ema26_hist) >= 16 else None

        base_series = {
            "range_to_atr5m": [],
            "body_pct": [],
            "wick_balance": [],
            "vol_ratio": [],
            "CVD_z": [],
            "atr_ratio_1m_5m": [],
            "body_to_atr5m": [],
            "dist_slow_5m": [],
            "slope_slow_5m": [],
        }
        body_dirs = []
        highs = []
        lows = []
        closes = []
        atrs = []

        volumes = [float(candle.get("volume", 0.0)) for candle in effective_history]
        cvd_deltas = []
        for idx, candle in enumerate(effective_history):
            open_val = float(candle.get("open", 0.0))
            high_val = float(candle.get("high", 0.0))
            low_val = float(candle.get("low", 0.0))
            close_val = float(candle.get("close", 0.0))
            volume_val = float(candle.get("volume", 0.0))
            buy_val = float(candle.get("taker_buy_base_volume", 0.0))
            atr5m_val = float(candle.get("atr5m", 0.0))
            atr1m_val = float(candle.get("atr1m", 0.0))
            ema26_val = candle.get("ema26_5m") if candle.get("ema26_5m") is not None else ema26_now

            range_val = high_val - low_val
            range_to_atr5m = range_val / max(atr5m_val, eps)
            body_abs = abs(close_val - open_val)
            body_pct = body_abs / max(range_val, eps)
            lower_wick = min(open_val, close_val) - low_val
            upper_wick = high_val - max(open_val, close_val)
            wick_balance = (lower_wick - upper_wick) / max(range_val, eps)

            vol_window = volumes[max(0, idx - 50) : idx]
            if len(vol_window) >= 50:
                vol_ma = sum(vol_window) / len(vol_window)
                vol_ratio = volume_val / vol_ma if vol_ma else 0.0
            else:
                vol_ratio = 0.0

            sell_val = max(volume_val - buy_val, 0.0)
            cvd_delta = buy_val - sell_val
            cvd_deltas.append(cvd_delta)
            if len(cvd_deltas) >= 200:
                window_cvd = cvd_deltas[-200:]
                mean_cvd = sum(window_cvd) / len(window_cvd)
                std_cvd = math.sqrt(
                    sum((v - mean_cvd) ** 2 for v in window_cvd) / len(window_cvd)
                )
                cvd_z = (cvd_delta - mean_cvd) / std_cvd if std_cvd > 0 else 0.0
            else:
                cvd_z = 0.0

            atr_ratio = atr1m_val / max(atr5m_val, eps)
            body_to_atr5m = body_abs / max(atr5m_val, eps)
            dist_slow_5m = (
                (close_val - ema26_val) / max(atr5m_val, eps) if ema26_val is not None else 0.0
            )

            if ema26_val is not None and ema26_prev_15 is not None:
                slope_slow_5m = (ema26_val - ema26_prev_15) / (3.0 * max(atr5m_val, eps))
            else:
                slope_slow_5m = 0.0

            base_series["range_to_atr5m"].append(range_to_atr5m)
            base_series["body_pct"].append(body_pct)
            body_dir = 1 if close_val > open_val else -1 if close_val < open_val else 0
            body_dirs.append(body_dir)
            base_series["wick_balance"].append(wick_balance)
            base_series["vol_ratio"].append(vol_ratio)
            base_series["CVD_z"].append(cvd_z)
            base_series["atr_ratio_1m_5m"].append(atr_ratio)
            base_series["body_to_atr5m"].append(body_to_atr5m)
            base_series["dist_slow_5m"].append(dist_slow_5m)
            base_series["slope_slow_5m"].append(slope_slow_5m)

            highs.append(high_val)
            lows.append(low_val)
            closes.append(close_val)
            atrs.append(atr5m_val)

        def _rolling_stats(values, window):
            if len(values) < window:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            segment = values[-window:]
            mean_val = sum(segment) / len(segment)
            std_val = math.sqrt(sum((v - mean_val) ** 2 for v in segment) / len(segment))
            min_val = min(segment)
            max_val = max(segment)

            t = [i for i in range(len(segment))]
            t_mean = sum(t) / len(t)
            x_mean = mean_val
            numerator = sum((ti - t_mean) * (xi - x_mean) for ti, xi in zip(t, segment))
            denominator = sum((ti - t_mean) ** 2 for ti in t) or 1.0
            slope = numerator / denominator
            return mean_val, std_val, min_val, max_val, segment[-1], slope

        struct_feat_dict = {}

        for window in windows:
            for col, series in base_series.items():
                mean_val, std_val, min_val, max_val, last_val, slope_val = _rolling_stats(
                    series, window
                )
                struct_feat_dict[f"w{window}_{col}_mean"] = mean_val
                struct_feat_dict[f"w{window}_{col}_std"] = std_val
                struct_feat_dict[f"w{window}_{col}_min"] = min_val
                struct_feat_dict[f"w{window}_{col}_max"] = max_val
                struct_feat_dict[f"w{window}_{col}_last"] = last_val
                struct_feat_dict[f"w{window}_{col}_slope"] = slope_val

        def _body_dir_features(series, window):
            if len(series) < window:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            segment = series[-window:]
            total = float(len(segment))
            pct_up = sum(1 for v in segment if v == 1) / total
            pct_down = sum(1 for v in segment if v == -1) / total
            run_up = run_dn = max_run_up = max_run_dn = 0
            for val in segment:
                if val == 1:
                    run_up += 1
                    run_dn = 0
                elif val == -1:
                    run_dn += 1
                    run_up = 0
                else:
                    run_up = run_dn = 0
                max_run_up = max(max_run_up, run_up)
                max_run_dn = max(max_run_dn, run_dn)
            return sum(segment), pct_up, pct_down, float(max_run_up), float(max_run_dn)

        for window in windows:
            bd_sum, pct_up, pct_down, run_up, run_dn = _body_dir_features(body_dirs, window)
            struct_feat_dict[f"w{window}_bodydir_sum"] = bd_sum
            struct_feat_dict[f"w{window}_pct_up"] = pct_up
            struct_feat_dict[f"w{window}_pct_down"] = pct_down
            struct_feat_dict[f"w{window}_max_run_up"] = run_up
            struct_feat_dict[f"w{window}_max_run_dn"] = run_dn

        def _swing_features(window):
            if len(highs) < window or len(lows) < window or len(closes) < 1:
                return 0.0, 0.0, 0.0
            high_n = max(highs[-window:])
            low_n = min(lows[-window:])
            close_last = closes[-1]
            atr_last = atrs[-1] if atrs else 0.0
            dist_high = (high_n - close_last) / max(atr_last, eps)
            dist_low = (close_last - low_n) / max(atr_last, eps)
            pos_range = (close_last - low_n) / max(high_n - low_n, eps)
            return dist_high, dist_low, pos_range

        for window in windows:
            dist_high, dist_low, pos_range = _swing_features(window)
            struct_feat_dict[f"w{window}_dist_to_high_atr"] = dist_high
            struct_feat_dict[f"w{window}_dist_to_low_atr"] = dist_low
            struct_feat_dict[f"w{window}_pos_in_range"] = pos_range

        last_atr = atrs[-1] if atrs else 0.0
        struct_feat_dict["atr5m"] = last_atr

        return struct_feat_dict

    def _predict_struct_short_probability(self, sym):
        if self.struct_short_model is None:
            return None

        struct_feat_dict = self._build_struct_feature_vector(sym)
        if struct_feat_dict is None:
            return None

        feature_names = self.struct_feature_names or []
        names = feature_names or list(struct_feat_dict.keys())
        provided_count = sum(1 for name in names if name in struct_feat_dict)
        print(f"[STRUCT] features_model={len(names)} | provided={provided_count}")

        if names:
            print("[STRUCT] ------------------------------")
            chunk = []
            for idx, name in enumerate(names, start=1):
                value = struct_feat_dict.get(name, 0.0)
                try:
                    formatted = f"{float(value):.6f}"
                except (TypeError, ValueError):
                    formatted = "nan"
                chunk.append(f"{name}={formatted}")
                if idx % 6 == 0:
                    print("[STRUCT] " + ", ".join(chunk))
                    chunk = []
            if chunk:
                print("[STRUCT] " + ", ".join(chunk))
            print("[STRUCT] ==============================")

        try:
            X = [[struct_feat_dict.get(name, 0.0) for name in names]]
            dtype = getattr(_np, "float32", float)
            X_struct = _np.array(X, dtype=dtype)
            num_iter = getattr(self.struct_short_model, "best_iteration", None)
            if num_iter is not None:
                proba = self.struct_short_model.predict(
                    X_struct, num_iteration=num_iter
                )
            else:
                proba = self.struct_short_model.predict(X_struct)
            return float(proba[0]) if proba is not None else None
        except Exception as exc:  # pragma: no cover - logging/handling
            logger.exception(
                "Error al obtener probabilidad estructural SHORT para %s", sym, exc_info=exc
            )
            return None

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


    def _build_feature_context(
        self,
        sym,
        bar,
        tr_value,
        ema_fast,
        ema_slow,
        prev_ema_fast,
        prev_ema_slow,
        is_warmup=False,
    ):
        if tr_value is None:
            return None

        tiny = TINY_VALUE

        atr5m = float(bar.get("atr5m") or 0.0)
        atr1m = float(self.atr_values_1m.get(sym) or 0.0)

        atr5m_history = self.atr5m_history[sym]
        if is_warmup:
            atr_window = list(atr5m_history) + [atr5m]
        else:
            atr5m_history.append(atr5m)
            atr_window = list(atr5m_history)

        if len(atr_window) >= FEATURE_ATR5M_Z_WINDOW:
            arr = _np.array(atr_window[-FEATURE_ATR5M_Z_WINDOW:])
            atr5m_mean = arr.mean()
            atr5m_std = arr.std()
            if atr5m_std > 0:
                atr5m_z = (atr5m - atr5m_mean) / atr5m_std
            else:
                atr5m_z = 0.0
        else:
            atr5m_z = 0.0

        volume = float(bar.get("volume", 0.0))
        taker_buy = float(bar.get("taker_buy_base_volume", 0.0))
        taker_sell = max(volume - taker_buy, 0.0)
        close_price = float(bar.get("close", 0.0))
        open_val = float(bar.get("open", 0.0))
        high_val = float(bar.get("high", 0.0))
        low_val = float(bar.get("low", 0.0))

        range_val = high_val - low_val
        range_den = max(range_val, tiny)
        body_pct = (close_price - open_val) / range_den
        mid_body = (close_price + open_val) / 2
        mid_range = (high_val + low_val) / 2
        wick_balance = (mid_body - mid_range) / range_den
        body_to_atr5m = abs(close_price - open_val) / max(atr5m, tiny)
        range_to_atr5m = range_val / max(atr5m, tiny)
        body_dir = 1 if close_price > open_val else -1 if close_price < open_val else 0

        body_hist = self.body_pct_history.setdefault(sym, deque(maxlen=FEATURE_BODY_WINDOW))
        wick_hist = self.wick_balance_history.setdefault(
            sym, deque(maxlen=FEATURE_BODY_WINDOW)
        )
        body_dir_hist = self.body_dir_history.setdefault(
            sym, deque(maxlen=FEATURE_BODY_WINDOW)
        )

        body_pct_lags = list(body_hist)[-3:]
        wick_lags = list(wick_hist)[-3:]
        body_dir_lags = list(body_dir_hist)[-3:]

        body_hist.append(body_pct)
        wick_hist.append(wick_balance)
        body_dir_hist.append(body_dir)

        close_hist = self.closes_history.setdefault(sym, deque(maxlen=FEATURE_CLOSE_WINDOW))
        close_hist_list = list(close_hist)
        if close_hist_list and close_hist_list[-1] == close_price:
            close_hist_list = close_hist_list[:-1]
        close_lag1 = close_hist_list[-1] if len(close_hist_list) >= 1 else close_price
        close_lag2 = close_hist_list[-2] if len(close_hist_list) >= 2 else close_price
        close_lag3 = close_hist_list[-3] if len(close_hist_list) >= 3 else close_price
        if not close_hist or close_hist[-1] != close_price:
            close_hist.append(close_price)

        high_hist = self.high_history.setdefault(sym, deque(maxlen=FEATURE_CLOSE_WINDOW))
        low_hist = self.low_history.setdefault(sym, deque(maxlen=FEATURE_CLOSE_WINDOW))
        if not high_hist or high_hist[-1] != high_val:
            high_hist.append(high_val)
        if not low_hist or low_hist[-1] != low_val:
            low_hist.append(low_val)

        last_highs = list(high_hist)[-10:]
        last_lows = list(low_hist)[-10:]

        mom1_to_atr5m = (close_price - close_lag1) / max(atr5m, tiny)
        mom2_to_atr5m = (close_price - close_lag2) / max(atr5m, tiny)
        mom3_to_atr5m = (close_price - close_lag3) / max(atr5m, tiny)
        ret_log1 = (
            math.log(close_price / close_lag1)
            if close_price > 0 and close_lag1 > 0
            else 0.0
        )
        ret_log3 = (
            math.log(close_price / close_lag3)
            if close_price > 0 and close_lag3 > 0
            else 0.0
        )

        close_rel_high10 = (
            (close_price - max(last_highs)) / max(atr5m, tiny) if last_highs else 0.0
        )
        close_rel_low10 = (
            (close_price - min(last_lows)) / max(atr5m, tiny) if last_lows else 0.0
        )

        dist_fast_1m = (
            (close_price - ema_fast) / max(atr5m, tiny)
            if ema_fast is not None
            else 0.0
        )
        dist_slow_1m = (
            (close_price - ema_slow) / max(atr5m, tiny)
            if ema_slow is not None
            else 0.0
        )
        slope_fast_1m = (
            (ema_fast - prev_ema_fast) / max(atr5m, tiny)
            if prev_ema_fast is not None and ema_fast is not None
            else 0.0
        )
        slope_slow_1m = (
            (ema_slow - prev_ema_slow) / max(atr5m, tiny)
            if prev_ema_slow is not None and ema_slow is not None
            else 0.0
        )

        ema_slow_5m = self.ema50_5m.get(sym)
        prev_ema_slow_5m = self.prev_ema50_5m.get(sym)
        dist_slow_5m = (
            (close_price - ema_slow_5m) / max(atr5m, tiny)
            if ema_slow_5m is not None
            else 0.0
        )
        slope_slow_5m = (
            (ema_slow_5m - prev_ema_slow_5m) / max(atr5m, tiny)
            if ema_slow_5m is not None and prev_ema_slow_5m is not None
            else 0.0
        )

        vol_hist = self.volume_history.setdefault(sym, deque(maxlen=FEATURE_VOLUME_WINDOW))
        vol_hist.append(volume)
        if len(vol_hist) < FEATURE_VOLUME_WINDOW:
            vol_ratio = 0.0
        else:
            vol_ma = sum(vol_hist) / FEATURE_VOLUME_WINDOW
            vol_ratio = volume / vol_ma if vol_ma else 0.0

        cvd_delta = taker_buy - taker_sell
        cumulative = self.cvd_cumulative.get(sym, 0.0) + cvd_delta
        self.cvd_cumulative[sym] = cumulative
        cvd_hist = self.cvd_history.setdefault(sym, deque(maxlen=FEATURE_CVD_WINDOW))
        cvd_hist.append(cumulative)
        cvd_z = _rolling_zscore(cvd_hist, FEATURE_CVD_WINDOW)

        taker_buy_ratio = taker_buy / max(volume, tiny)
        taker_buy_imbalance = (taker_buy - taker_sell) / max(volume, tiny)

        close_time = bar.get("close_time")
        ts = (
            datetime.fromtimestamp(close_time / 1000, tz=LOCAL_TZ)
            if close_time
            else datetime.now(LOCAL_TZ)
        )
        hour = ts.hour
        dow = ts.weekday()
        hour_sin = math.sin(2 * math.pi * hour / 24)
        hour_cos = math.cos(2 * math.pi * hour / 24)
        dow_sin = math.sin(2 * math.pi * dow / 7)
        dow_cos = math.cos(2 * math.pi * dow / 7)

        features = {
            "atr5m": atr5m,
            "ATR1m": atr1m,
            "ATR5m_z": atr5m_z,
            "atr_ratio_1m_5m": atr1m / atr5m if atr5m > 0 else 0.0,
            "body_pct": body_pct,
            "wick_balance": wick_balance,
            "body_to_atr5m": body_to_atr5m,
            "range_to_atr5m": range_to_atr5m,
            "body_pct_lag1": body_pct_lags[-1] if len(body_pct_lags) >= 1 else 0.0,
            "body_pct_lag2": body_pct_lags[-2] if len(body_pct_lags) >= 2 else 0.0,
            "body_pct_lag3": body_pct_lags[-3] if len(body_pct_lags) >= 3 else 0.0,
            "wick_balance_lag1": wick_lags[-1] if len(wick_lags) >= 1 else 0.0,
            "wick_balance_lag2": wick_lags[-2] if len(wick_lags) >= 2 else 0.0,
            "wick_balance_lag3": wick_lags[-3] if len(wick_lags) >= 3 else 0.0,
            "body_dir": body_dir,
            "body_dir_lag1": body_dir_lags[-1] if len(body_dir_lags) >= 1 else 0.0,
            "body_dir_lag2": body_dir_lags[-2] if len(body_dir_lags) >= 2 else 0.0,
            "body_dir_lag3": body_dir_lags[-3] if len(body_dir_lags) >= 3 else 0.0,
            "close_lag1": close_lag1,
            "close_lag2": close_lag2,
            "close_lag3": close_lag3,
            "mom1_to_atr5m": mom1_to_atr5m,
            "mom2_to_atr5m": mom2_to_atr5m,
            "mom3_to_atr5m": mom3_to_atr5m,
            "ret_log1": ret_log1,
            "ret_log3": ret_log3,
            "close_rel_high10": close_rel_high10,
            "close_rel_low10": close_rel_low10,
            "dist_fast_1m": dist_fast_1m,
            "dist_slow_1m": dist_slow_1m,
            "slope_fast_1m": slope_fast_1m,
            "slope_slow_1m": slope_slow_1m,
            "dist_slow_5m": dist_slow_5m,
            "slope_slow_5m": slope_slow_5m,
            "vol_ratio": vol_ratio,
            "CVD_z": cvd_z,
            "taker_buy_ratio": taker_buy_ratio,
            "taker_buy_imbalance": taker_buy_imbalance,
            "hour": hour,
            "dayofweek": dow,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "close_price": close_price,
        }

        for key in FEATURE_COLS:
            features.setdefault(key, 0.0)

        return features


    def _predict_probability(self, model, features, columns=None):
        if model is None:
            return None

        try:
            # Algunos modelos se guardan envueltos en un diccionario, por
            # ejemplo {"model": clf, "metadata": {...}}. Extraemos el primer
            # candidato que exponga predict_proba para evitar AttributeError.
            if isinstance(model, dict):
                for key in ("model", "estimator", "classifier", "clf"):
                    candidate = model.get(key)
                    if hasattr(candidate, "predict_proba"):
                        model = candidate
                        break
                else:
                    for candidate in model.values():
                        if hasattr(candidate, "predict_proba"):
                            model = candidate
                            break

            if not hasattr(model, "predict_proba"):
                return None

            if not isinstance(features, dict):
                columns = columns or FEATURE_COLS
                try:
                    features = {name: value for name, value in zip(columns, features)}
                except Exception:
                    return None

            for key in FEATURE_COLS:
                features.setdefault(key, 0.0)

            # Construimos un DataFrame con nombres de columnas para evitar el warning
            row_dict = {name: features[name] for name in FEATURE_COLS}
            x_df = _pd.DataFrame([row_dict], columns=FEATURE_COLS)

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
        proba = self._predict_probability(self.ml_model_long, features)
        return proba if proba is not None else 0.0

    def _predict_short_probability(self, features):
        proba = self._predict_probability(self.ml_model_short, features)
        return proba if proba is not None else 0.0

    def get_ml_signal_for_latest_bar(self, sym, bar, tr_value, is_warmup=False):
        if tr_value is None or self.ml_model_long is None:
            return None

        ema_fast = self.ema9.get(sym)
        ema_slow = self.ema26.get(sym)
        prev_fast = self._last_debug.get(sym, {}).get("ema9_prev")
        prev_slow = self._last_debug.get(sym, {}).get("ema26_prev")
        features = self._build_feature_context(
            sym,
            bar,
            tr_value,
            ema_fast,
            ema_slow,
            prev_fast,
            prev_slow,
            is_warmup=is_warmup,
        )
        if features is None:
            return None

        p_long = self._predict_long_probability(features)
        p_short = self._predict_short_probability(features)
        feature_snapshot = {
            **features,
            "p_long": p_long,
            "p_short": p_short,
            "close_time": bar.get("close_time"),
        }
        self._log_features_if_new(
            sym, feature_snapshot, is_warmup=is_warmup, print_features=False
        )

        if is_warmup:
            return None

        now_ts = time.time()
        last_ts = self.last_signal_time.get(sym, 0)
        if now_ts - last_ts < 300:
            return None

        # Solo bloqueamos si ya existe una posición abierta en este símbolo;
        # otros pares pueden operar en paralelo.
        if sym in self.active_trades:
            return None

        if p_long is None or p_long < LONG_PROBA_THRESHOLD:
            return None

        entry_price = features["close_price"]
        atr5m = features["atr5m"]
        tp_price = entry_price + LONG_TP_ATR_MULT * atr5m
        sl_price = entry_price - LONG_SL_ATR_MULT * atr5m

        entry_time = bar.get("open_time_local")
        if isinstance(entry_time, datetime):
            entry_time = entry_time.isoformat()

        return {
            "symbol": sym,
            "side": "LONG",
            "entry_price": entry_price,
            "tp_price": tp_price,
            "sl_price": sl_price,
            "entry_time": entry_time,
            "p_long": p_long,
            "atr5m": atr5m,
        }

    def get_ml_short_signal_for_latest_bar(self, sym, bar, features, is_warmup=False):
        if self.ml_model_short is None:
            return None

        if not isinstance(features, dict):
            return None

        p_short = self._predict_short_probability(features)

        p_struct = self._predict_struct_short_probability(sym)

        snapshot = None
        if isinstance(features, dict):
            snapshot = {**features, "p_short": p_short, "p_struct": p_struct}
            snapshot["close_time"] = snapshot.get("close_time") or bar.get("close_time")
            self._log_features_if_new(
                sym, snapshot, is_warmup=is_warmup, print_features=False
            )

        if is_warmup:
            return None

        now_ts = time.time()
        last_ts = self.last_signal_time.get(sym, 0)
        if now_ts - last_ts < SHORT_COOLDOWN_SECONDS:
            return None

        # Solo bloqueamos si ya existe una posición abierta en este símbolo;
        # otros pares pueden operar en paralelo.
        if sym in self.active_trades:
            return None

        if p_struct is None or p_struct < STRUCT_PROBA_THRESHOLD:
            return None

        # Única condición de entrada: probabilidad SHORT suficiente
        if p_short < SHORT_PROBA_BASE:
            return None

        entry_price = features.get("close_price")
        atr5m = features.get("atr5m")

        if entry_price is None or atr5m is None:
            return None

        tp_price = entry_price - SHORT_TP_ATR_MULT * atr5m
        sl_price = entry_price + SHORT_SL_ATR_MULT * atr5m

        entry_time = bar.get("open_time_local")
        if isinstance(entry_time, datetime):
            entry_time = entry_time.isoformat()

        return {
            "symbol": sym,
            "side": "SHORT",
            "entry_price": entry_price,
            "tp_price": tp_price,
            "sl_price": sl_price,
            "entry_time": entry_time,
            "p_short": p_short,
            "p_struct": p_struct,
            "atr5m": atr5m,
        }

    async def _monitor_trade(self, sym):
        """Monitorea la posición y cancela las órdenes de cierre cuando se cierra."""
        while sym in self.active_trades:
            trade = self.active_trades.get(sym)
            await asyncio.sleep(ORDER_CHECK_INTERVAL)
            if trade is None:
                continue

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
                try:
                    await self.client._request_futures_api(
                        "delete",
                        "algoOpenOrders",
                        signed=True,
                        data={"symbol": sym, "timestamp": int(time.time() * 1000)},
                    )
                    print(
                        datetime.now(LOCAL_TZ).strftime("%H:%M:%S"),
                        f"[INFO] Algo orders canceladas para {sym}",
                    )
                except Exception as e:
                    logger.exception(
                        "Error al cancelar algo orders para %s", sym, exc_info=e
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
        self.close_history = self.closes_history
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


    async def _warmup_history(self):
        if not self.symbols:
            return
        print("[WARMUP] Iniciando precarga histórica para símbolos...")
        for sym in self.symbols:
            try:
                candles_1m = await self.client.futures_klines(
                    symbol=sym, interval="1m", limit=INIT_CANDLES
                )
                candles_5m = await self.client.futures_klines(
                    symbol=sym, interval="5m", limit=INIT_CANDLES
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

            atr5m_history = self.atr5m_history[sym]
            atr5m_history.clear()
            tr_buffer = deque(maxlen=ATR_PERIOD)
            prev_close_5m = None
            for bar5 in parsed_candles_5m:
                high_5m = float(bar5.get("high", 0))
                low_5m = float(bar5.get("low", 0))
                close_5m = float(bar5.get("close", 0))
                if prev_close_5m is not None:
                    tr_val = max(
                        high_5m - low_5m,
                        abs(high_5m - prev_close_5m),
                        abs(low_5m - prev_close_5m),
                    )
                else:
                    tr_val = high_5m - low_5m
                tr_buffer.append(tr_val)
                atr5m_value = sum(tr_buffer) / len(tr_buffer)
                atr5m_history.append(atr5m_value)
                prev_close_5m = close_5m

            for candle in candles_1m:
                bar1 = self._parse_rest_kline(candle)
                if bar1 is None:
                    continue
                await self._handle_kline_1m(sym, bar1, is_warmup=True)


        for sym in self.symbols:
            snapshot = self._last_debug.get(sym, {}).get("ml_features")
            if isinstance(snapshot, dict):
                self._log_features_if_new(sym, snapshot, force_print=True)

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
        previous_closes = list(closes_hist)
        history_with_current = previous_closes + [close_price]
        if len(history_with_current) >= required:
            prev_ema9 = self.ema9.get(sym)
            prev_ema26 = self.ema26.get(sym)
            prev_ema50 = self.ema50.get(sym)
            if prev_ema9 is None:
                prev_ema9 = sum(history_with_current[-EMA_PERIOD:]) / EMA_PERIOD
            if prev_ema26 is None and len(history_with_current) >= 26:
                prev_ema26 = sum(history_with_current[-26:]) / 26
            ema9_tmp = close_price * (2 / 10) + prev_ema9 * (1 - 2 / 10)
            if prev_ema26 is not None:
                ema26_tmp = close_price * (2 / 27) + prev_ema26 * (1 - 2 / 27)
            ema50_tmp = (
                close_price
                if prev_ema50 is None
                else close_price * (2 / 51) + prev_ema50 * (1 - 2 / 51)
            )

        closes_hist.append(close_price)

        if len(history_with_current) < required:
            return

        now_ts = time.time()

        if is_closed:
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
            debug_entry.update({"ema9_prev": self.ema9.get(sym), "ema26_prev": self.ema26.get(sym)})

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
                "close_time": close_time,
                "open_time_local": open_time_local,
            }

            signal = self.get_ml_signal_for_latest_bar(
                sym, bar_payload, tr, is_warmup=is_warmup
            )

            features_snapshot = self._last_debug.get(sym, {}).get("ml_features")

            short_signal = self.get_ml_short_signal_for_latest_bar(
                sym, bar_payload, features_snapshot, is_warmup=is_warmup
            )

            features_snapshot = self._last_debug.get(sym, {}).get("ml_features")

            if not is_warmup:
                self._debug_state(
                    sym,
                    close_price=close_price,
                    open_price=open_val,
                    high_val=high_val,
                    low_val=low_val,
                    ema9_1m=ema9_tmp,
                    ema26_1m=ema26_tmp,
                    print_output=False,
                )
            if signal:
                debug_entry.update(
                    {
                        "p_long": signal.get("p_long"),
                    }
                )
            if features_snapshot:
                debug_entry.update(
                    {
                        "p_short": features_snapshot.get("p_short"),
                        "p_struct": features_snapshot.get("p_struct"),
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

            if (
                not is_warmup
                and short_signal
                and short_signal.get("atr5m", 0) > 0
                and short_signal.get("side", "").upper() == "SHORT"
            ):
                direction = short_signal["side"].lower()
                task = asyncio.create_task(
                    place_futures_order_async(
                        self.client,
                        self,
                        sym,
                        direction,
                        short_signal["entry_price"],
                        short_signal["sl_price"],
                        short_signal["tp_price"],
                        atr1m=atr_1m,
                    )
                )
                self._track_order_task(task, sym, now_ts)

            struct_hist = self._get_struct_history(sym)
            struct_hist.append(
                {
                    "open": open_val,
                    "high": high_val,
                    "low": low_val,
                    "close": close_price,
                    "volume": volume,
                    "taker_buy_base_volume": taker_buy_volume,
                    "atr5m": bar_payload.get("atr5m"),
                    "atr1m": atr_1m,
                    "ema26_5m": self.ema26_5m.get(sym),
                }
            )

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
            self._debug_state(sym, print_output=False)
        prev9_5 = self.ema9_5m.get(sym)
        prev26_5 = self.ema26_5m.get(sym)
        prev50_5 = self.ema50_5m.get(sym)
        self.prev_ema50_5m[sym] = prev50_5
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
        self.ema26_5m_slope[sym] = ema26_new - prev26_5 if prev26_5 is not None else 0.0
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
                    f"TPAlgo: {t.get('tp_algo_id')} "
                    f"StopAlgo: {t.get('stop_algo_id')} "
                )
            print("\nPress Ctrl+C to exit")
            await asyncio.sleep(1)

    async def _reader(self, ws):
        """
        Lee los mensajes del WebSocket de velas y procesa cada vela de 1 minuto
        cerrada para decidir si dispara una entrada.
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

            # Imprime siempre los últimos valores conocidos para el símbolo
            self._debug_state(sym)


if __name__ == "__main__":
    enable_dash = os.getenv("DASHBOARD") == "1" or "--dashboard" in sys.argv
    try:
        bot = ImbalanceBot(API_KEY, API_SECRET, enable_dashboard=enable_dash)
        asyncio.run(bot.start())
    except KeyboardInterrupt:
        pass
