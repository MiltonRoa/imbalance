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

pd = _pd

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

LONG_FEATURE_COLS = [
    "dist_slow_5m",
    "slope_slow_5m",
    "atr_ratio_1m_5m",
    "ATR5m_z",
    "body_to_atr5m",
    "wick_balance",
    "mom1_to_atr5m",
    "taker_buy_imbalance",
]

SHORT_FEATURE_COLS = [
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

FEATURE_COLS = LONG_FEATURE_COLS

LONG_PROBA_THRESHOLD = 0.90

LONG_TP_ATR_MULT = 1.5
LONG_SL_ATR_MULT = 2.0

ENABLE_STRUCT_LONG = True
TH_STRUCT_LONG = 0.57
MODEL_STRUCT_LONG_PATH = "struct_long_1m_v1_lgbm.pkl"

ENABLE_STRUCT_SHORT = True
TH_STRUCT_SHORT = 0.70
MODEL_STRUCT_SHORT_PATH = "struct_short_1m_v1_lgbm.pkl"

STRUCT_LONG_MODEL = None
STRUCT_LONG_FEATURES = None
STRUCT_SHORT_MODEL = None
STRUCT_SHORT_FEATURES = None

SHORT_MODEL_PATH = Path(__file__).with_name("model_short_1m_v3_lgbm.pkl")

# Umbral único para SHORT v3 (sin filtros extra)
SHORT_PROBA_BASE = 0.90

SHORT_TP_ATR_MULT = 2.0
SHORT_SL_ATR_MULT = 2.0

SHORT_COOLDOWN_SECONDS = 300

FEATURE_ATR5M_Z_WINDOW = 1000
FEATURE_ATR5M_Z_MIN_PERIODS = 200
FEATURE_CVD_WINDOW = 200
FEATURE_VOLUME_WINDOW = 20
FEATURE_BODY_WINDOW = 10
FEATURE_CLOSE_WINDOW = 120
FEATURE_ATR_WINDOW = 200
LONG_MODEL_PATH = Path(__file__).with_name("model_long_1m_v4_lgbm.pkl")
TINY_VALUE = 1e-8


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


def _format_struct_features_lines(features: dict | None, include_title: bool = True) -> str:
    def _fmt(value):
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return "nan"

    if not isinstance(features, dict) or not features:
        return "-- ESTRUCTURA --\nSin datos" if include_title else "Sin datos"

    lines = []
    if include_title:
        lines.append("-- ESTRUCTURA --")

    p_struct_long = features.get("p_struct_long")
    if p_struct_long is not None:
        lines.append(f"p_struct_long={_fmt(p_struct_long)}")

    p_struct_short = features.get("p_struct_short")
    if p_struct_short is not None:
        lines.append(f"p_struct_short={_fmt(p_struct_short)}")

    names = STRUCT_LONG_FEATURES or STRUCT_SHORT_FEATURES or []
    if not names:
        names = [
            key
            for key in features.keys()
            if key not in {"p_struct_long", "p_struct_short", "close_time"}
        ]

    for name in names:
        if name in {"p_struct_long", "p_struct_short"}:
            continue
        lines.append(f"{name}={_fmt(features.get(name))}")

    return "\n".join(lines)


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


def extract_side_probabilities(model, proba_row, target_side) -> tuple[float, float]:
    """
    Retorna ``(p_long, p_short)`` mapeando correctamente ``model.classes_``.
    """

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

    def _is_lightgbm_booster(obj) -> bool:
        cls = getattr(obj, "__class__", None)
        if cls is None:
            return False
        name = getattr(cls, "__name__", "")
        module = getattr(cls, "__module__", "")
        return name == "Booster" and module.startswith("lightgbm")

    if classes is None and _is_lightgbm_booster(model):
        positive = _value_at(1)
        if positive is None:
            positive = 0.0
        target = _normalize_class_label(target_side)
        if target == "LONG":
            return positive, None
        return None, positive

    if p_long is None or p_short is None:
        normalized_classes = None
        if classes is not None:
            normalized_classes = [_normalize_class_label(c) for c in classes]

        if normalized_classes and {"0", "1"}.issuperset(set(normalized_classes)) and total > 1:
            # Binario [0, 1] donde proba[1] es la clase positiva del modelo.
            positive = _value_at(1)
            if positive is None:
                positive = 0.0
            target = _normalize_class_label(target_side)
            if target == "LONG":
                p_long = positive
                p_short = 1.0 - positive
            else:
                p_long = 1.0 - positive
                p_short = positive
        else:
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
INIT_CANDLES = 400

# Periodo de la EMA de 1 minuto usada en el filtro de proximidad al precio
EMA_PERIOD = 9

# Número de períodos para el cálculo del ATR en 5 minutos
ATR_PERIOD = 14

# Longitud máxima para el historial de ATR de 5 minutos (para z-score)
ATR5M_HISTORY_MAXLEN = 1000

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


def _ema_adjust_false(values, span: int, prev: float | None = None) -> float:
    """Compute EMA with adjust=False semantics (alpha = 2 / (span + 1))."""

    if span <= 0:
        return prev if prev is not None else 0.0

    alpha = 2.0 / (span + 1.0)
    seq = [float(v) for v in values if v is not None]
    if not seq:
        return prev if prev is not None else 0.0

    if prev is None or math.isnan(prev):
        ema = seq[0]
        start_idx = 1
    else:
        ema = prev
        start_idx = 0

    for val in seq[start_idx:]:
        ema = alpha * val + (1 - alpha) * ema
    return ema


def _mean_std(values):
    """Return mean and sample std (ddof=1) ignoring non-finite values."""

    cleaned = [float(v) for v in values if math.isfinite(float(v))]
    n = len(cleaned)
    if n == 0:
        return 0.0, 0.0
    mean = sum(cleaned) / n
    if n == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in cleaned) / (n - 1)
    std = math.sqrt(variance)
    return mean, std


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


def _load_struct_long_model():
    global STRUCT_LONG_MODEL, STRUCT_LONG_FEATURES

    if STRUCT_LONG_MODEL is not None:
        return STRUCT_LONG_MODEL

    model_path = Path(__file__).with_name(MODEL_STRUCT_LONG_PATH)
    loaded = _load_trained_model(model_path)
    if not isinstance(loaded, dict):
        return None

    model = loaded.get("model")
    features = loaded.get("features")

    if model is None:
        return None

    if not isinstance(features, (list, tuple)) or len(features) != 9:
        return None

    STRUCT_LONG_MODEL = model
    STRUCT_LONG_FEATURES = [str(f) for f in features]
    return STRUCT_LONG_MODEL


def _load_struct_short_model():
    global STRUCT_SHORT_MODEL, STRUCT_SHORT_FEATURES

    if STRUCT_SHORT_MODEL is not None:
        return STRUCT_SHORT_MODEL

    model_path = Path(__file__).with_name(MODEL_STRUCT_SHORT_PATH)
    loaded = _load_trained_model(model_path)
    if not isinstance(loaded, dict):
        return None

    model = loaded.get("model")
    features = loaded.get("features")

    if model is None:
        return None

    if not isinstance(features, (list, tuple)) or len(features) != 9:
        return None

    STRUCT_SHORT_MODEL = model
    STRUCT_SHORT_FEATURES = [str(f) for f in features]

    if STRUCT_LONG_FEATURES is not None and STRUCT_SHORT_FEATURES != STRUCT_LONG_FEATURES:
        print(
            "[STRUCT][WARN] Features del modelo SHORT no coinciden con LONG:",
            STRUCT_SHORT_FEATURES,
        )

    return STRUCT_SHORT_MODEL


def compute_struct_long_features(df_1m: pd.DataFrame):
    """
    Devuelve dict con 9 features estructurales para la última vela cerrada
    o None si no se puede calcular.
    """

    required_columns = {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_base_volume",
        "ema26_5m",
        "atr5m",
    }

    if df_1m is None or not isinstance(df_1m, pd.DataFrame) or df_1m.empty:
        return None

    if not required_columns.issubset(df_1m.columns):
        return None

    df = df_1m.copy()

    STRUCT_WIN = 30
    CTX_WIN = 300

    atr_clean = df["atr5m"].replace(0, pd.NA)
    atr_clean = atr_clean.fillna(atr_clean.rolling(100, min_periods=1).median())
    atr_clean = atr_clean.ffill().bfill()
    df["atr5m_clean"] = atr_clean

    if len(df) <= 6:
        return None

    i = len(df) - 1
    atr_i = float(df["atr5m_clean"].iloc[i])
    if atr_i <= 0 or math.isnan(atr_i):
        return None

    ema26_series = df["ema26_5m"]
    ema26_curr_raw = ema26_series.iloc[i]
    ema26_prev_raw = ema26_series.iloc[i - 6]
    if pd.isna(ema26_curr_raw) or pd.isna(ema26_prev_raw):
        return None

    ema26_curr = float(ema26_curr_raw)
    ema26_prev = float(ema26_prev_raw)

    trend_slope_5m_norm = (ema26_curr - ema26_prev) / (6.0 * atr_i)

    close_i = float(df["close"].iloc[i])
    dist_ema26_5m_norm = (close_i - ema26_curr) / atr_i

    rolling_max_30 = df["high"].rolling(STRUCT_WIN, min_periods=STRUCT_WIN).max()
    rolling_min_30 = df["low"].rolling(STRUCT_WIN, min_periods=STRUCT_WIN).min()

    range_max = float(rolling_max_30.iloc[i]) if not math.isnan(rolling_max_30.iloc[i]) else math.nan
    range_min = float(rolling_min_30.iloc[i]) if not math.isnan(rolling_min_30.iloc[i]) else math.nan

    if math.isnan(range_max) or math.isnan(range_min):
        return None

    range_span = range_max - range_min
    if range_span == 0 or math.isnan(range_span):
        return None

    range_30m_to_atr5m = (range_max - range_min) / atr_i
    pos_in_range_30m = (close_i - range_min) / range_span

    breakout_up_pressure = (close_i - range_max) / atr_i
    breakout_dn_pressure = (range_min - close_i) / atr_i

    rolling_median_ctx = df["atr5m_clean"].rolling(CTX_WIN, min_periods=CTX_WIN).median()
    median_ctx_val = float(rolling_median_ctx.iloc[i]) if not math.isnan(rolling_median_ctx.iloc[i]) else math.nan
    if math.isnan(median_ctx_val) or median_ctx_val == 0:
        return None

    volatility_state = atr_i / median_ctx_val

    rolling_abs_body = (df["close"] - df["open"]).abs().rolling(STRUCT_WIN, min_periods=STRUCT_WIN).sum()
    rolling_range = (df["high"] - df["low"]).rolling(STRUCT_WIN, min_periods=STRUCT_WIN).sum()

    abs_body_sum = float(rolling_abs_body.iloc[i]) if not math.isnan(rolling_abs_body.iloc[i]) else math.nan
    range_sum = float(rolling_range.iloc[i]) if not math.isnan(rolling_range.iloc[i]) else math.nan
    if range_sum == 0 or math.isnan(abs_body_sum) or math.isnan(range_sum):
        return None

    candle_efficiency_30m = abs_body_sum / range_sum

    volume_series = df["volume"]
    taker_buy_series = df["taker_buy_base_volume"]
    tbi = (2 * taker_buy_series - volume_series) / volume_series
    tbi = tbi.where(volume_series > 0)
    orderflow_imbalance_30m_series = tbi.rolling(STRUCT_WIN, min_periods=STRUCT_WIN).mean()
    orderflow_imbalance_30m = orderflow_imbalance_30m_series.iloc[i]
    if pd.isna(orderflow_imbalance_30m):
        return None

    computed = {
        "trend_slope_5m_norm": trend_slope_5m_norm,
        "dist_ema26_5m_norm": dist_ema26_5m_norm,
        "range_30m_to_atr5m": range_30m_to_atr5m,
        "pos_in_range_30m": pos_in_range_30m,
        "breakout_up_pressure": breakout_up_pressure,
        "breakout_dn_pressure": breakout_dn_pressure,
        "volatility_state": volatility_state,
        "candle_efficiency_30m": candle_efficiency_30m,
        "orderflow_imbalance_30m": orderflow_imbalance_30m,
    }

    names = STRUCT_LONG_FEATURES or list(computed.keys())
    features = {}
    for name in names:
        value = computed.get(name)
        if value is None or not math.isfinite(float(value)):
            return None
        features[name] = float(_np.float32(value))

    if any((not math.isfinite(v) for v in features.values())):
        return None

    return features


def predict_p_struct_long(struct_feats: dict) -> float:
    if STRUCT_LONG_MODEL is None:
        raise RuntimeError("Modelo estructural LONG no cargado")

    if not STRUCT_LONG_FEATURES:
        raise RuntimeError("No hay features configuradas para el modelo estructural LONG")

    x_struct = [[struct_feats.get(name, 0.0) for name in STRUCT_LONG_FEATURES]]

    model = STRUCT_LONG_MODEL
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_struct)
        row = proba[0]
        return float(row[1] if len(row) > 1 else row[0])

    if hasattr(model, "predict"):
        pred = model.predict(x_struct)
        return float(pred[0])

    raise RuntimeError("El modelo estructural LONG no expone predict ni predict_proba")


def predict_p_struct_short(struct_feats: dict) -> float:
    if STRUCT_SHORT_MODEL is None:
        raise RuntimeError("Modelo estructural SHORT no cargado")

    if not STRUCT_SHORT_FEATURES:
        raise RuntimeError("No hay features configuradas para el modelo estructural SHORT")

    x_struct = [[struct_feats.get(name, 0.0) for name in STRUCT_SHORT_FEATURES]]

    model = STRUCT_SHORT_MODEL
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_struct)
        p_long, p_short = extract_side_probabilities(model, proba[0], "SHORT")
        return float(p_short or 0.0)

    if hasattr(model, "predict"):
        pred = model.predict(x_struct)
        return float(pred[0])

    raise RuntimeError("El modelo estructural SHORT no expone predict ni predict_proba")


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

    if hasattr(bot, "_ensure_struct_debug_defaults"):
        try:
            bot._ensure_struct_debug_defaults(sym)
        except Exception:
            pass

    price_line = f"Entry: {entry_str}  SL: {sl_str}  TP: {tp1_str}\n"

    metrics_line = " | ".join(
        [
            f"Close1m: {close1m_str}",
            f"ATR5m: {atr_5m_str}",
            f"ATR1m: {atr1m_str}",
        ]
    )

    ml_features = {}
    struct_features = {}
    if isinstance(symbol_debug, dict):
        stored_features = symbol_debug.get("ml_features")
        if isinstance(stored_features, dict):
            ml_features = stored_features
        stored_struct = symbol_debug.get("struct_long_features")
        if isinstance(stored_struct, dict):
            struct_features = stored_struct
    features_line = _format_ml_features_line(sym, ml_features)
    struct_features_line = _format_struct_features_lines(struct_features)

    telegram_text = (f"🔔 {signal.upper()} {sym}\n" + price_line + metrics_line) + f"\n{features_line}"
    telegram_text += f"\n{struct_features_line}"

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

        # Historial para features estructurales
        self.struct_history_1m = defaultdict(lambda: deque(maxlen=INIT_CANDLES))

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
        self.ema26_5m_hist_1m = defaultdict(lambda: deque(maxlen=40))

        # Historial de True Range para el ATR de 5 minutos
        self.tr_history_5m = {}
        self.prev_close_5m = {}
        self.atr5m_history = defaultdict(lambda: deque(maxlen=ATR5M_HISTORY_MAXLEN))

        # Historial de True Range para ATR de 1 minuto
        self.tr_history_1m = {}
        self.prev_close_1m = {}

        # Historial de microestructura
        self.body_pct_history = {}
        self.wick_balance_history = {}
        self.body_dir_history = {}

        # Historial de EMAs (1m) para pendientes
        self.ema_fast_history = defaultdict(lambda: deque(maxlen=20))
        self.ema_slow_history = defaultdict(lambda: deque(maxlen=25))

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
        self.long_model_features = None
        if isinstance(self.ml_model_long, dict):
            self.long_model_features = self.ml_model_long.get("features")
        self.ml_model_short = _load_trained_model(SHORT_MODEL_PATH)
        self.short_model_features = None
        if isinstance(self.ml_model_short, dict):
            self.short_model_features = self.ml_model_short.get("features")

        if ENABLE_STRUCT_LONG:
            _load_struct_long_model()
        if ENABLE_STRUCT_SHORT:
            _load_struct_short_model()

        # Buffers de features por símbolo
        self.ml_feature_state = {}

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
        self._ensure_struct_debug_defaults(sym)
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

            struct_pack = last.get("struct_long_features", {})

            def _fmt(value):
                try:
                    return f"{float(value):.6f}"
                except (TypeError, ValueError):
                    return "nan"

            print(now_str, "-------------------- ESTRUCTURA --------------------")

            print(now_str, f"p_struct_long={_fmt(struct_pack.get('p_struct_long'))}")
            print(now_str, f"p_struct_short={_fmt(struct_pack.get('p_struct_short'))}")

            names = STRUCT_LONG_FEATURES or [
                key
                for key in struct_pack.keys()
                if key not in {"p_struct_long", "p_struct_short", "close_time"}
            ]
            for name in names:
                if name in {"p_struct_long", "p_struct_short", "close_time"}:
                    continue
                print(now_str, f"{name}={_fmt(struct_pack.get(name))}")

            print(now_str, "----------------------------------------------------")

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

    def _append_struct_history(self, sym, bar_data: dict):
        history = self.struct_history_1m.setdefault(sym, deque(maxlen=INIT_CANDLES))
        history.append(bar_data)

    def _get_struct_history_df(self, sym):
        history = self.struct_history_1m.get(sym)
        if not history:
            return None
        try:
            df = pd.DataFrame(list(history))
        except Exception:
            return None
        if df.empty:
            return None
        if "close_time" in df.columns:
            df = df.sort_values("close_time")
        return df.reset_index(drop=True)

    def _default_struct_long_features(self) -> dict:
        names = STRUCT_LONG_FEATURES or STRUCT_SHORT_FEATURES or []
        defaults = {name: 0.0 for name in names}
        defaults.update({"p_struct_long": 0.0, "p_struct_short": 0.0, "close_time": 0.0})
        return defaults

    def _ensure_struct_debug_defaults(self, sym: str):
        defaults = self._default_struct_long_features()
        entry = self._last_debug.setdefault(sym, {})
        struct_pack = entry.get("struct_long_features")

        if not isinstance(struct_pack, dict):
            entry["struct_long_features"] = defaults.copy()
            return

        for key, value in defaults.items():
            struct_pack.setdefault(key, value)

        entry["struct_long_features"] = struct_pack

    def _log_struct_features(self, sym, struct_feats: dict | None, p_struct_long: float | None):
        lines = _format_struct_features_lines(
            {**(struct_feats or {}), **({"p_struct_long": p_struct_long} if p_struct_long is not None else {})}
        )
        now_str = datetime.now(LOCAL_TZ).strftime("%H:%M:%S")
        for line in lines.splitlines():
            print(now_str, line)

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
        atr5m_safe = max(atr5m, tiny)

        atr5m_history = self.atr5m_history[sym]
        if is_warmup:
            atr_window = list(atr5m_history) + [atr5m]
        else:
            atr5m_history.append(atr5m)
            atr_window = list(atr5m_history)
        atr_window = atr_window[-FEATURE_ATR5M_Z_WINDOW :]

        if len(atr_window) >= FEATURE_ATR5M_Z_MIN_PERIODS:
            atr5m_mean, atr5m_std = _mean_std(atr_window)
            atr5m_z = (atr5m - atr5m_mean) / atr5m_std if atr5m_std > 0 else 0.0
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
        body_abs = abs(close_price - open_val)
        body_pct = body_abs / range_den
        upper_wick = high_val - max(open_val, close_price)
        lower_wick = min(open_val, close_price) - low_val
        upper_wick_pct = upper_wick / range_den
        lower_wick_pct = lower_wick / range_den
        wick_balance = lower_wick_pct - upper_wick_pct
        body_to_atr5m = body_abs / atr5m_safe
        range_to_atr5m = range_val / atr5m_safe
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

        mom1_to_atr5m = (close_price - close_lag1) / atr5m_safe
        mom2_to_atr5m = (close_price - close_lag2) / atr5m_safe
        mom3_to_atr5m = (close_price - close_lag3) / atr5m_safe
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
            (close_price - max(last_highs)) / atr5m_safe if last_highs else 0.0
        )
        close_rel_low10 = (
            (close_price - min(last_lows)) / atr5m_safe if last_lows else 0.0
        )

        dist_fast_1m = (
            (close_price - ema_fast) / atr5m_safe
            if ema_fast is not None
            else 0.0
        )
        dist_slow_1m = (
            (close_price - ema_slow) / atr5m_safe
            if ema_slow is not None
            else 0.0
        )
        ema_fast_hist = self.ema_fast_history.get(sym, deque())
        ema_fast_lag3 = ema_fast_hist[-4] if len(ema_fast_hist) >= 4 else None
        slope_fast_1m = (
            (ema_fast - ema_fast_lag3) / (3.0 * atr5m_safe)
            if ema_fast is not None and ema_fast_lag3 is not None
            else 0.0
        )
        ema_slow_hist = self.ema_slow_history.get(sym, deque())
        ema_slow_lag10 = ema_slow_hist[-11] if len(ema_slow_hist) >= 11 else None
        slope_slow_1m = (
            (ema_slow - ema_slow_lag10) / (10.0 * atr5m_safe)
            if ema_slow is not None and ema_slow_lag10 is not None
            else 0.0
        )

        ema26_5m_val = bar.get("ema26_5m")
        if ema26_5m_val is None:
            ema26_5m_val = self.ema26_5m.get(sym)
        ema26_5m_val = float(ema26_5m_val) if ema26_5m_val is not None else None

        dist_slow_5m = (
            (close_price - ema26_5m_val) / atr5m_safe
            if ema26_5m_val is not None and math.isfinite(ema26_5m_val)
            else 0.0
        )

        hist = self.ema26_5m_hist_1m.get(sym, deque())
        ema26_5m_lag15 = hist[-16] if len(hist) >= 16 else None
        slope_slow_5m = (
            (ema26_5m_val - ema26_5m_lag15) / (15.0 * atr5m_safe)
            if (
                ema26_5m_val is not None
                and ema26_5m_lag15 is not None
                and math.isfinite(ema26_5m_val)
                and math.isfinite(ema26_5m_lag15)
            )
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
        taker_buy_imbalance = (2.0 * taker_buy - volume) / max(volume, tiny)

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
            "atr_ratio_1m_5m": atr1m / atr5m_safe,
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


    def _predict_probability(self, model_packed, features_dict, feature_list_override=None, target_side="LONG"):
        if model_packed is None:
            return None, None

        try:
            feat_list = feature_list_override

            # Unwrap dict {"model": ..., "features": [...]} y
            # priorizar la lista de features almacenada.
            if isinstance(model_packed, dict):
                if feat_list is None:
                    feat_list = model_packed.get("features")
                model = model_packed.get("model", None)
            else:
                model = model_packed

            if model is None or not hasattr(model, "predict_proba"):
                return None, None

            if feat_list is None:
                feat_list = FEATURE_COLS  # fallback de seguridad

            if not isinstance(features_dict, dict):
                if isinstance(features_dict, (list, tuple)) and len(features_dict) == len(feat_list):
                    features_dict = {name: features_dict[idx] for idx, name in enumerate(feat_list)}
                else:
                    return None, None

            row = {f: float(features_dict.get(f, 0.0)) for f in feat_list}
            x_df = pd.DataFrame([row], columns=feat_list)

            proba_row = model.predict_proba(x_df)[0]
            p_long, p_short = extract_side_probabilities(model, proba_row, target_side)

            target = _normalize_class_label(target_side) if target_side is not None else None
            if target == "SHORT":
                return p_short
            if target == "LONG":
                return p_long
            return p_long, p_short

        except Exception:
            logger.exception("Error en predict_proba LONG")
            return None, None

    def _predict_long_probability(self, features):
        result = self._predict_probability(
            self.ml_model_long, features, self.long_model_features, target_side="LONG"
        )
        if isinstance(result, tuple):
            p_long = result[0]
        else:
            p_long = result
        return p_long if p_long is not None else 0.0

    def _predict_short_probability(self, features):
        result = self._predict_probability(
            self.ml_model_short, features, self.short_model_features, target_side="SHORT"
        )
        if isinstance(result, tuple):
            p_short = result[1] if len(result) > 1 else result[0]
        else:
            p_short = result
        return p_short if p_short is not None else 0.0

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

        if not is_warmup and isinstance(self.long_model_features, (list, tuple)):
            missing = [f for f in self.long_model_features if f not in features]
            if missing:
                print(f"[LONG][WARN] faltan {len(missing)} features del modelo: {missing[:10]}")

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

        struct_features = None
        p_struct_long = None
        if ENABLE_STRUCT_LONG and STRUCT_LONG_MODEL is not None:
            struct_pack = self._last_debug.get(sym, {}).get("struct_long_features")
            if not isinstance(struct_pack, dict) or "p_struct_long" not in struct_pack:
                return None
            p_struct_long = struct_pack.get("p_struct_long")
            if p_struct_long is None or p_struct_long < TH_STRUCT_LONG:
                return None
            struct_features = {
                k: v
                for k, v in struct_pack.items()
                if k not in ("p_struct_long", "p_struct_short", "close_time")
            }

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
            "struct_features": struct_features,
            "p_struct_long": p_struct_long,
        }

    def get_ml_short_signal_for_latest_bar(self, sym, bar, features, is_warmup=False):
        if self.ml_model_short is None:
            return None

        if not isinstance(features, dict):
            return None

        p_short = self._predict_short_probability(features)

        snapshot = None
        if isinstance(features, dict):
            snapshot = {**features, "p_short": p_short}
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

        # Única condición de entrada: probabilidad SHORT suficiente
        if p_short < SHORT_PROBA_BASE:
            return None

        struct_features = None
        p_struct_short = None
        if ENABLE_STRUCT_SHORT and STRUCT_SHORT_MODEL is not None:
            struct_pack = self._last_debug.get(sym, {}).get("struct_long_features")
            if not isinstance(struct_pack, dict) or "p_struct_short" not in struct_pack:
                return None
            p_struct_short = struct_pack.get("p_struct_short")
            if p_struct_short is None or p_struct_short < TH_STRUCT_SHORT:
                return None
            struct_features = {
                k: v
                for k, v in struct_pack.items()
                if k not in {"p_struct_long", "p_struct_short", "close_time"}
            }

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
            "atr5m": atr5m,
            "struct_features": struct_features,
            "p_struct_short": p_struct_short,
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
                atr_1m_tmp[s] = _ema_adjust_false(trs_1m, ATR_PERIOD)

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

        for sym in self.symbols:
            self._ensure_struct_debug_defaults(sym)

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

            self._ensure_struct_debug_defaults(sym)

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

            df_struct = self._get_struct_history_df(sym)
            struct_feats = compute_struct_long_features(df_struct)
            if struct_feats is not None:
                p_struct_long = predict_p_struct_long(struct_feats)
                p_struct_short = None
                if ENABLE_STRUCT_SHORT and STRUCT_SHORT_MODEL is not None:
                    p_struct_short = predict_p_struct_short(struct_feats)
                close_time_struct = None
                if isinstance(df_struct, pd.DataFrame) and not df_struct.empty:
                    close_time_struct = df_struct.get("close_time")
                    if close_time_struct is not None:
                        close_time_struct = close_time_struct.iloc[-1]

                struct_snapshot = self._default_struct_long_features()
                struct_snapshot.update(struct_feats)
                struct_snapshot.update(
                    {
                        "p_struct_long": p_struct_long,
                        "p_struct_short": p_struct_short,
                        "close_time": close_time_struct,
                    }
                )

                debug_entry = self._last_debug.setdefault(sym, {})
                debug_entry["struct_long_features"] = struct_snapshot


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
        is_closed = bool(bar.get("is_closed", False))
        if not is_closed:
            return
        close_price = float(bar.get("close", 0))
        open_val = float(bar.get("open", 0))
        high_val = float(bar.get("high", 0))
        low_val = float(bar.get("low", 0))
        volume = float(bar.get("volume", 0))
        taker_buy_volume = float(bar.get("taker_buy_base_volume", 0))
        close_time = int(bar.get("close_time") or 0)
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
            if is_closed:
                self._append_struct_history(
                    sym,
                    {
                        "open": open_val,
                        "high": high_val,
                        "low": low_val,
                        "close": close_price,
                        "volume": volume,
                        "taker_buy_base_volume": taker_buy_volume,
                        "ema26_5m": self.ema26_5m.get(sym),
                        "atr5m": self.atr_values.get(sym),
                        "close_time": close_time,
                    },
                )
            return

        now_ts = time.time()

        if is_closed:
            self._ensure_struct_debug_defaults(sym)
            high_hist = self.high_history.setdefault(sym, deque(maxlen=INIT_CANDLES))
            low_hist = self.low_history.setdefault(sym, deque(maxlen=INIT_CANDLES))
            high_hist.append(high_val)
            low_hist.append(low_val)

            self._append_struct_history(
                sym,
                {
                    "open": open_val,
                    "high": high_val,
                    "low": low_val,
                    "close": close_price,
                    "volume": volume,
                    "taker_buy_base_volume": taker_buy_volume,
                    "ema26_5m": self.ema26_5m.get(sym),
                    "atr5m": self.atr_values.get(sym),
                    "close_time": close_time,
                },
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
                sym, deque(maxlen=TR_HISTORY_1M_MAXLEN)
            )
            hist1m.append(tr)

            prev_atr1m = self.atr_values_1m.get(sym)
            if prev_atr1m is None:
                atr_1m = _ema_adjust_false(list(hist1m), ATR_PERIOD)
            else:
                atr_1m = _ema_adjust_false([tr], ATR_PERIOD, prev_atr1m)
            self.atr_values_1m[sym] = atr_1m
            self.prev_close_1m[sym] = close_price

            debug_entry = self._last_debug.setdefault(sym, {})
            debug_entry.update({"ema9_prev": self.ema9.get(sym), "ema26_prev": self.ema26.get(sym)})

            self.ema9[sym] = ema9_tmp
            self.ema26[sym] = ema26_tmp
            self.ema50[sym] = ema50_tmp
            ema_fast_hist = self.ema_fast_history.setdefault(sym, deque(maxlen=20))
            ema_slow_hist = self.ema_slow_history.setdefault(sym, deque(maxlen=25))
            ema_fast_hist.append(ema9_tmp)
            ema_slow_hist.append(ema26_tmp)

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

            df_struct = self._get_struct_history_df(sym)
            struct_feats = compute_struct_long_features(df_struct)
            if struct_feats is not None:
                p_struct_long = predict_p_struct_long(struct_feats)
                p_struct_short = None
                if ENABLE_STRUCT_SHORT and STRUCT_SHORT_MODEL is not None:
                    p_struct_short = predict_p_struct_short(struct_feats)
                debug_entry = self._last_debug.setdefault(sym, {})
                struct_snapshot = self._default_struct_long_features()
                struct_snapshot.update(struct_feats)
                struct_snapshot.update(
                    {
                        "p_struct_long": p_struct_long,
                        "p_struct_short": p_struct_short,
                        "close_time": close_time,
                    }
                )
                debug_entry["struct_long_features"] = struct_snapshot

            ema26_5m_now = self.ema26_5m.get(sym)
            if ema26_5m_now is not None:
                self.ema26_5m_hist_1m[sym].append(float(ema26_5m_now))
            else:
                self.ema26_5m_hist_1m[sym].append(float("nan"))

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
                if bar and bar.get("is_closed"):
                    await self._handle_kline_1m(sym, bar, is_warmup=False)

            elif f"@kline_5m" in stream:
                bar5 = self._parse_ws_kline(data.get("k", {}))
                if bar5 and bar5.get("is_closed"):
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
