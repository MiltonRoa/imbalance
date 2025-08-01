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

# ---- Credenciales ----
# Las credenciales se obtienen de las variables de entorno:
#   API_KEY, API_SECRET, TELEGRAM_BOT_TOKEN y TELEGRAM_CHAT_ID
API_KEY = os.getenv('API_KEY')
API_SECRET = os.getenv('API_SECRET')
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID')

# ---- Parámetros Permanentes ----
LEVERAGE            = 30
RISK_PER_TRADE      = Decimal('2')

# Cada cuánto enviamos ping al WebSocket
WS_PING_INTERVAL   = 10
WS_PING_TIMEOUT    = 60

# Cada cuánto re-filtramos símbolos (en segundos)
REFILTER_INTERVAL  = 3600  # 1 hora

# Después de una señal, esperamos para no volver a entrar en el mismo par
COOLDOWN           = 30 * 60  # 30 minutos

# Zona horaria local
LOCAL_TZ           = ZoneInfo('America/Asuncion')

# Parámetros para seleccionar pares
TOP_VOLUME         = 70
TOP_VOLATILITY     = 25    # Número de pares a seleccionar por volatilidad

# Número de velas iniciales para precargar datos
INIT_CANDLES       = 30

# Factor para la distancia mínima entre EMA9 y EMA26 en 5 minutos
# antes de permitir una entrada (Diff5 > ATR5 × DIFF_FACTOR)
DIFF_FACTOR       = Decimal('0.6')

# Periodo de la EMA utilizada para el PAE de 1 minuto
EMA_PERIOD        = 9

# Número de períodos para el cálculo del ATR en 5 minutos
ATR_PERIOD       = 14

# Número de velas para el cálculo de la asimetría
ASYMMETRY_N     = 5

# Factor aplicado al ATR(1m) para definir el umbral de asimetría
ASYMMETRY_FACTOR = Decimal('0.3')

# Número de valores del PAE en 1 minuto y 5 minutos
# (cantidad de resultados consecutivos requeridos)
PAE_COUNT_1M     = 3
PAE_COUNT_5M     = 2

# Cantidad de valores de la primera derivada a considerar
FIRST_DERIV_COUNT_1M = 3

# Número de velas consecutivas para el filtro direccional
# (se usaba para el filtro direccional, pero se eliminó)

# Factor multiplicador para la distancia permitida respecto a la EMA50
DIST_EMA_FACTOR = Decimal('2')

# Factor multiplicador para validar el volumen respecto al promedio
VOLUME_FACTOR = Decimal('1.2')

# Cantidad de velas previas a considerar para la ruptura
MICROBREAK_LOOKBACK = 2

# Cantidad de velas para buscar swings estructurales
STRUCTURE_LOOKBACK = 30


# Porcentaje del ATR utilizado como buffer para el SL
SL_BUFFER_ATR = Decimal('0.05')

# Relación riesgo/recompensa por defecto para calcular el TP
RR_FACTOR = Decimal('1.5')

# Intervalo de chequeo para monitorear las órdenes de cierre
ORDER_CHECK_INTERVAL = 1  # Segundos


async def place_futures_order_async(client, bot, sym, signal, entry, sl, tp):
    """
    Envía una orden de mercado y programa el `STOP_MARKET` y el
    `TAKE_PROFIT_MARKET` utilizando el SL calculado a partir de la vela
    de señal con un buffer del ATR y el TP definido por la relación
    riesgo/recompensa configurada. No se utiliza trailing stop. Cuando la
    posición se cierra, las órdenes pendientes se cancelan. Cumple además
    con:
      • stepSize y minQty  (LOT_SIZE)
      • tickSize           (PRICE_FILTER)
      • minNotional (si existe; en caso contrario se omite)
    """
    now_str = datetime.now(LOCAL_TZ).strftime('%H:%M:%S')

    # 1) Notificar a Telegram (si falla, se ignora)
    try:
        async with aiohttp.ClientSession() as session:
            await session.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                data={
                    'chat_id': TELEGRAM_CHAT_ID,
                    'text': (
                        f"🔔 {signal.upper()} {sym}\n"
                        f"Entry: {entry:.6f}  SL: {sl:.6f}  TP: {tp:.6f}"
                    )
                }
            )
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "[ERROR Telegram] No se pudo enviar mensaje, error:", e)

    # 2) Intentar margen aislado (si falla, seguimos en cross)
    try:
        await client.futures_change_margin_type(symbol=sym, marginType='ISOLATED')
    except BinanceAPIException as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "[INFO] No se pudo cambiar a margen aislado para", sym, "error:", e)

    # 3) Ajustar apalancamiento; si falla, intentamos con el máximo disponible
    leverage_to_use = LEVERAGE
    try:
        await client.futures_change_leverage(symbol=sym, leverage=LEVERAGE)
    except BinanceAPIException as e:
        print(now_str, "– ERROR AL AJUSTAR APALANCAMIENTO (", sym, "):", e)
        # Intentar obtener el apalancamiento máximo permitido para el símbolo
        try:
            brackets = await client.futures_leverage_bracket(symbol=sym)
            max_leverage = brackets[0]['brackets'][0]['initialLeverage']
            if LEVERAGE > max_leverage:
                print(now_str,
                      f"– Ajustando al apalancamiento máximo {max_leverage} para {sym}")
                await client.futures_change_leverage(symbol=sym, leverage=max_leverage)
                leverage_to_use = max_leverage
            else:
                # Si el error no es por apalancamiento, abortamos
                return
        except Exception as e2:
            print(now_str,
                  "– ERROR al obtener o ajustar apalancamiento máximo (",
                  sym, "):", e2)
            return

    # 4) Calcular notional y raw_qty
    notional = float(RISK_PER_TRADE * leverage_to_use)   # p.ej. 5 USDT × 40 = 200 USDT nominal
    raw_qty  = notional / float(entry)
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– Cálculo notional:", notional, "raw_qty:", raw_qty)

    # 5) Obtener filtros del símbolo desde la caché precargada
    filter_info = getattr(bot, 'symbol_filters', {}).get(sym)
    if filter_info is None:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              f"[ERROR] Filtros no encontrados para {sym}")
        return

    step_size       = filter_info['step_size']
    min_qty         = filter_info['min_qty']
    precision_qty   = filter_info['precision_qty']
    tick_size       = filter_info['tick_size']
    precision_price = filter_info['precision_price']
    min_notional    = filter_info['min_notional']

    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– step_size:", step_size, "min_qty:", min_qty, "precision_qty:", precision_qty)
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– tick_size:", tick_size, "precision_price:", precision_price)
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'), "– min_notional:", min_notional)

    # 8) Calcular quantity base y ajustarla a stepSize
    qty      = math.floor(raw_qty / step_size) * step_size
    quantity = float(f"{qty:.{precision_qty}f}")
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– Cantidad inicial formateada (quantity):", quantity)

    # 9) Asegurar que quantity >= minQty
    if quantity < min_qty:
        quantity = min_qty
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– Ajuste quantity a min_qty:", quantity)

    # 10) Asegurar que (quantity × entry) >= minNotional
    if min_notional > 0:
        nominal = quantity * float(entry)
        if nominal < min_notional:
            needed_qty = min_notional / float(entry)
            qty2       = math.floor(needed_qty / step_size) * step_size
            if qty2 < min_qty:
                qty2 = min_qty
            quantity = float(f"{qty2:.{precision_qty}f}")
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "– Ajuste quantity por minNotional:", quantity)

    # 11) Formatear SL y TP al tickSize correspondiente
    sl_price = float(f"{sl:.{precision_price}f}")
    tp_price = float(f"{tp:.{precision_price}f}")
    print(
        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
        "– SL formateado:", sl_price,
        "TP:", tp_price,
    )

    # 12) Enviar orden de mercado (MARKET)
    side_order = Client.SIDE_BUY if signal == 'long' else Client.SIDE_SELL
    try:
        await client.futures_create_order(
            symbol   = sym,
            side     = side_order,
            type     = 'MARKET',
            quantity = quantity
        )
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– MERCADO:", signal.upper(), sym, ", qty=", quantity)
    except BinanceAPIException as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR ORDEN MARKET (", sym, "):", e)
        return
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR GENÉRICO MARKET (", sym, "):", e)
        return

    # 13) Programar SL (STOP_MARKET)
    opposite = Client.SIDE_SELL if signal == 'long' else Client.SIDE_BUY
    try:
        sl_order = await client.futures_create_order(
            symbol        = sym,
            side          = opposite,
            type          = 'STOP_MARKET',
            stopPrice     = f"{sl_price}",
            closePosition = True
        )
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– SL programado a", sl_price)
    except BinanceAPIException as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR SL (", sym, "):", e)
        return
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR GENÉRICO SL (", sym, "):", e)
        return

    # 14) Programar TAKE_PROFIT_MARKET
    trade_info = None
    try:
        tp_order = await client.futures_create_order(
            symbol        = sym,
            side          = opposite,
            type          = 'TAKE_PROFIT_MARKET',
            stopPrice     = f"{tp_price}",
            closePosition = True,
        )
        print(
            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
            f"– TP programado a {tp_price}",
        )
        if hasattr(bot, 'active_trades'):
            trade_info = {
                'close_side': opposite,
                'stop_order_id': sl_order['orderId'],
                'tp_order_id': tp_order['orderId'],
            }
            bot.active_trades[sym] = trade_info
    except BinanceAPIException as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR TP (", sym, "):", e)
        return
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR GENÉRICO TP (", sym, "):", e)
        return

    if trade_info is not None:
        asyncio.create_task(bot._monitor_trade(sym))




class ImbalanceBot:
    def __init__(self, api_key, api_secret, enable_dashboard=False):
        self.api_key            = api_key
        self.api_secret         = api_secret
        self.symbols            = []

        # Bandera para mostrar dashboard
        self.enable_dashboard   = enable_dashboard
        self.dashboard_task     = None

        # Registro de trades activos por símbolo
        self.active_trades      = {}

        # Timestamp de última señal por símbolo
        self.last_signal_time   = {}

        # Valores de ATR por símbolo
        self.atr_values         = {}

        # Volatilidad relativa (ATR % del precio)
        self.atr_pct_values     = {}

        # ATR(1m) por símbolo
        self.atr_values_1m     = {}

        # Historial de cierres de velas 1m por símbolo
        self.closes_history     = {}
        self.high_history       = {}
        self.low_history        = {}
        self.asymmetry          = {}
        self.volume_history     = {}
        self.last_volume        = {}

        # EMAs para las señales por cruce
        self.ema9               = {}
        self.ema26              = {}
        self.ema50              = {}
        # EMAs en marco temporal de 5 minutos
        self.ema9_5m           = {}
        self.ema26_5m          = {}
        self.ema50_5m          = {}

        # Historial de True Range para el ATR de 5 minutos
        self.tr_history_5m     = {}
        self.prev_close_5m     = {}

        # Historial de True Range para ATR de 1 minuto
        self.tr_history_1m     = {}
        self.prev_close_1m     = {}

        # Historial de EMA9 para el cálculo del PAE de 1m
        self.ema_history       = {}
        self.pae_history       = {}
        self.first_deriv_history = {}
        # Historial de EMA9 y PAE (1ᵐ derivada) para velas de 5 minutos
        self.ema_history_5m    = {}
        self.pae_5m            = {}
        self.pae_history_5m    = {}

        # últimos máximos y mínimos de vela cerrada
        self.last_candle_high   = {}
        self.last_candle_low    = {}

        # Filtros de tamaño y precio por símbolo
        self.symbol_filters     = {}

        # Referencia al WebSocket para cerrar en el refilter
        self.ws                 = None

        # Contadores de condiciones para depurar señales
        self.contadores = {
            'diff': 0,
            'asymmetry': 0,
            'pae1': 0,
            'pae': 0,
            'pae5m': 0,
            'strong': 0,
            'volume': 0,
            'distance': 0,
            'microbreak': 0,
            'structure': 0,
        }

        # Modo depuración para imprimir detalles de órdenes
        self.debug_order_info = False

        # Últimos valores mostrados en _debug_state por símbolo
        self._last_debug = {}

    def _log_counters(self, sym):
        """Imprime los contadores actuales separados por una línea."""
        c = self.contadores
        print("-" * 40)
        print(
            f"{sym} – Contadores | Diff: {c['diff']} | "
            f"Asym: {c['asymmetry']} | PAE1: {c['pae1']} | PAE2: {c['pae']} | "
            f"PAE5m: {c['pae5m']} | "
            f"Strong: {c['strong']} | Vol: {c['volume']} | Dist: {c['distance']} | "
            f"MB: {c['microbreak']} | Struct: {c['structure']}"
        )
        print("-" * 40)



    def _should_trigger_signal(self, pae_hist):
        """Devuelve True para long o short si el PAE cumple el patrón."""
        pae_vals = list(pae_hist)[-PAE_COUNT_1M:]
        if len(pae_vals) < PAE_COUNT_1M:
            return False, False

        increasing = all(pae_vals[i] < pae_vals[i + 1] for i in range(len(pae_vals) - 1))
        decreasing = all(pae_vals[i] > pae_vals[i + 1] for i in range(len(pae_vals) - 1))

        trigger_long = increasing and all(v > 0 for v in pae_vals)
        trigger_short = decreasing and all(v < 0 for v in pae_vals)
        return trigger_long, trigger_short

    def _should_trigger_first_deriv(self, d1_hist):
        """Devuelve True para long o short si la primera derivada cumple el patrón."""
        d_vals = list(d1_hist)[-FIRST_DERIV_COUNT_1M:]
        if len(d_vals) < FIRST_DERIV_COUNT_1M:
            return False, False

        inc = all(d_vals[i] < d_vals[i + 1] for i in range(len(d_vals) - 1))
        dec = all(d_vals[i] > d_vals[i + 1] for i in range(len(d_vals) - 1))

        trigger_long = inc and all(v > 0 for v in d_vals)
        trigger_short = dec and all(v < 0 for v in d_vals)
        return trigger_long, trigger_short

    def _passes_pae5m_filter(self, pae_hist, trigger_long, trigger_short):
        """Valida el filtro de PAE en 5m usando la primera derivada."""
        vals = list(pae_hist)[-PAE_COUNT_5M:]
        if len(vals) < PAE_COUNT_5M:
            return False

        inc = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
        dec = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))

        if trigger_long:
            return inc and all(v > 0 for v in vals)
        elif trigger_short:
            return dec and all(v < 0 for v in vals)
        return False

    def _last_swings(self, highs, lows, lookback):
        """Obtiene el último swing high y swing low con dos velas a cada lado.

        Cuando no se detecta un swing claro se usan los extremos del periodo.
        """
        swing_high = None
        swing_low = None
        if len(highs) < 5 or len(lows) < 5:
            return None, None
        if highs and lows:
            h_list = list(highs)[-lookback:]
            l_list = list(lows)[-lookback:]
            for i in range(len(h_list) - 3, 1, -1):
                if (
                    h_list[i] > h_list[i - 1]
                    and h_list[i] > h_list[i - 2]
                    and h_list[i] > h_list[i + 1]
                    and h_list[i] > h_list[i + 2]
                ):
                    swing_high = h_list[i]
                    break
            for i in range(len(l_list) - 3, 1, -1):
                if (
                    l_list[i] < l_list[i - 1]
                    and l_list[i] < l_list[i - 2]
                    and l_list[i] < l_list[i + 1]
                    and l_list[i] < l_list[i + 2]
                ):
                    swing_low = l_list[i]
                    break
            if swing_high is None:
                swing_high = max(h_list)
            if swing_low is None:
                swing_low = min(l_list)
        return swing_high, swing_low

    def _find_last_swings(self, sym):
        """Wrapper para obtener los últimos swings desde el historial."""
        highs = self.high_history.get(sym, [])
        lows = self.low_history.get(sym, [])
        return self._last_swings(highs, lows, STRUCTURE_LOOKBACK)

    def _passes_structure_filter(self, sym, close_price, trigger_long, trigger_short):
        """Aplica un filtro estructural basado en swings recientes."""
        highs = self.high_history.get(sym, [])
        lows = self.low_history.get(sym, [])
        swing_high, swing_low = self._last_swings(highs, lows, STRUCTURE_LOOKBACK)
        if swing_high is None or swing_low is None:
            return True, swing_high, swing_low, None

        rango_total = swing_high - swing_low
        recorrido = None
        passed = True
        if trigger_long:
            recorrido = close_price - swing_low
            if recorrido > 0.7 * rango_total:
                passed = False
        elif trigger_short:
            recorrido = swing_high - close_price
            if recorrido > 0.7 * rango_total:
                passed = False
        return passed, swing_high, swing_low, recorrido

    def _passes_microbreak(self, sym, close_price, trigger_long, trigger_short):
        """Verifica si el cierre supera máximos o mínimos recientes."""
        highs = self.high_history.get(sym, [])
        lows = self.low_history.get(sym, [])
        lb = MICROBREAK_LOOKBACK
        ref_high = None
        ref_low = None
        if len(highs) >= lb + 1:
            ref_high = max(list(highs)[-(lb + 1):-1])
        if len(lows) >= lb + 1:
            ref_low = min(list(lows)[-(lb + 1):-1])

        passed = False
        if trigger_long and ref_high is not None:
            passed = close_price > ref_high
        elif trigger_short and ref_low is not None:
            passed = close_price < ref_low

        return passed, ref_high, ref_low

    def _debug_state(self, sym, close_price=None, open_price=None, high_val=None, low_val=None):
        """Imprime los valores actuales de los indicadores principales."""
        last = self._last_debug.get(sym, {})
        if close_price is None:
            close_price = last.get('close_price')
        if open_price is None:
            open_price = last.get('open_price')
        if high_val is None:
            high_val = last.get('high_val')
        if low_val is None:
            low_val = last.get('low_val')

        pae_hist = self.pae_history.get(sym)
        if pae_hist:
            pae_str = ", ".join(f"{v:.6f}" for v in list(pae_hist)[-PAE_COUNT_1M:])
        else:
            pae_str = "None"
        fd_hist = self.first_deriv_history.get(sym)
        if fd_hist:
            fd_str = ", ".join(f"{v:.6f}" for v in list(fd_hist)[-FIRST_DERIV_COUNT_1M:])
        else:
            fd_str = "None"
        pae5_hist = self.pae_history_5m.get(sym)
        if pae5_hist:
            pae5_str = ", ".join(f"{v:.6f}" for v in list(pae5_hist)[-PAE_COUNT_5M:])
        else:
            pae5_str = "None"
        closes = self.closes_history.get(sym, [])
        # Mostrar los últimos 3 cierres (incluyendo el actual)
        closes_str = ", ".join(f"{c:.6f}" for c in list(closes)[-3:])
        asym = self.asymmetry.get(sym, 0)
        asym_th = self.atr_values_1m.get(sym, 0) * float(ASYMMETRY_FACTOR)
        ema9_5 = self.ema9_5m.get(sym)
        ema26_5 = self.ema26_5m.get(sym)
        diff5 = (
            abs(ema9_5 - ema26_5)
            if ema9_5 is not None and ema26_5 is not None
            else None
        )
        diff5_str = f"{diff5:.6f}" if diff5 is not None else "None"
        atr_factor = self.atr_values.get(sym, 0) * float(DIFF_FACTOR)

        vol_hist = self.volume_history.get(sym, [])
        avg_vol = sum(vol_hist) / len(vol_hist) if vol_hist else 0
        vol_limit = avg_vol * float(VOLUME_FACTOR)
        last_vol = self.last_volume.get(sym)
        vol_str = f"{last_vol:.6f}" if last_vol is not None else "None"
        vol_lim_str = f"{vol_limit:.6f}"

        ema50 = self.ema50.get(sym)
        atr1 = self.atr_values_1m.get(sym, 0)
        dist_limit = atr1 * float(DIST_EMA_FACTOR)
        dist_val = None
        if ema50 is not None and close_price is not None:
            dist_val = abs(close_price - ema50)
        dist_val_str = f"{dist_val:.6f}" if dist_val is not None else "None"
        dist_lim_str = f"{dist_limit:.6f}"

        highs = self.high_history.get(sym, [])
        lows = self.low_history.get(sym, [])
        lb = MICROBREAK_LOOKBACK
        br_high = None
        br_low = None
        if len(highs) >= lb + 1:
            br_high = max(list(highs)[-(lb + 1):-1])
        if len(lows) >= lb + 1:
            br_low = min(list(lows)[-(lb + 1):-1])
        br_high_str = f"{br_high:.6f}" if br_high is not None else "None"
        br_low_str = f"{br_low:.6f}" if br_low is not None else "None"

        # Swings estructurales recientes
        swing_high, swing_low = self._find_last_swings(sym)
        swing_high_str = f"{swing_high:.6f}" if swing_high is not None else "None"
        swing_low_str = f"{swing_low:.6f}" if swing_low is not None else "None"

        # ---- Expansión eliminada ----

        body = last.get('body')
        body_limit = last.get('body_limit')
        if (
            close_price is not None
            and open_price is not None
            and high_val is not None
            and low_val is not None
        ):
            atr = self.atr_values_1m.get(sym, 0)
            body = close_price - open_price
            body_limit = 0.4 * atr
            self._last_debug[sym] = {
                'close_price': close_price,
                'open_price': open_price,
                'high_val': high_val,
                'low_val': low_val,
                'body': body,
                'body_limit': body_limit,
            }

        body_str = f"{body:.6f}" if body is not None else "None"
        body_lim_str = f"{body_limit:.6f}" if body_limit is not None else "None"

        print(
            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
            f"[DEBUG_reader] FD1m: {fd_str} PAE1m: {pae_str} "
            f"PAE5m: {pae5_str} Asym: {asym:.6f} "
            f"T_Asym: {asym_th:.6f} Closes: {closes_str} "
            f"Diff5: {diff5_str} T_Diff: {atr_factor:.6f} "
            f"Body: {body_str} T_Body: {body_lim_str} "
            f"Dist50: {dist_val_str} T_Dist: {dist_lim_str} "
            f"Close: {close_price if close_price is not None else 'None'} "
            f"SH: {swing_high_str} SL: {swing_low_str} "
            f"Vol: {vol_str} T_Vol: {vol_lim_str} "
            f"BHi: {br_high_str} BLo: {br_low_str}"
        )

    def _calc_asymmetry(self, closes, highs, lows):
        """Calcula la asimetría de las últimas ASYMMETRY_N velas."""
        if (
            len(closes) >= ASYMMETRY_N
            and len(highs) >= ASYMMETRY_N
            and len(lows) >= ASYMMETRY_N
        ):
            window_c = list(closes)[-ASYMMETRY_N:]
            window_h = list(highs)[-ASYMMETRY_N:]
            window_l = list(lows)[-ASYMMETRY_N:]
            return sum((c - l) - (h - c) for c, l, h in zip(window_c, window_l, window_h))
        return 0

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
                        (p for p in pos_info if float(p.get('positionAmt', 0)) != 0),
                        None,
                    )
                else:
                    pos_entry = pos_info if float(pos_info.get('positionAmt', 0)) != 0 else None
                position_amt = float(pos_entry['positionAmt']) if pos_entry else 0.0
            except Exception as e:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      f"[ERROR monitor] No se pudo obtener posicion de {sym}:", e)
                continue

            if position_amt == 0:
                # Cancelar las órdenes reduce-only que pudieran quedar activas
                stop_id = trade.get('stop_order_id')
                if stop_id:
                    try:
                        await self.client.futures_cancel_order(
                            symbol=sym,
                            orderId=stop_id,
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[INFO] Orden STOP {stop_id} cancelada para {sym}",
                        )
                    except Exception as e:
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[ERROR monitor] Cancelando STOP restante de {sym}:",
                            e,
                        )

                tp_id = trade.get('tp_order_id')
                if tp_id:
                    try:
                        await self.client.futures_cancel_order(
                            symbol=sym,
                            orderId=tp_id,
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[INFO] Orden TP {tp_id} cancelada para {sym}",
                        )
                    except Exception as e:
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[ERROR monitor] Cancelando TP restante de {sym}:",
                            e,
                        )

                self.active_trades.pop(sym, None)
                print(
                    datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                    f"[INFO] Trade cerrado para {sym}"
                )
                break



    async def _cache_symbol_filters(self):
        """Carga en memoria los filtros de lote y precio para cada símbolo."""
        try:
            info = await self.client.futures_exchange_info()
        except Exception as e:
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[ERROR] No se pudo obtener exchange_info:", e)
            return

        for s in info.get('symbols', []):
            try:
                filters = s.get('filters', [])
                lot = next(f for f in filters if f['filterType'] == 'LOT_SIZE')
                price = next(f for f in filters if f['filterType'] == 'PRICE_FILTER')
                min_notional_filter = next(
                    (f for f in filters if f['filterType'] == 'MIN_NOTIONAL'),
                    None,
                )
                if min_notional_filter:
                    min_notional = float(
                        min_notional_filter.get('minNotional')
                        or min_notional_filter.get('notional')
                        or 0
                    )
                else:
                    min_notional = 0.0

                step = float(lot['stepSize'])
                tick = float(price['tickSize'])
                self.symbol_filters[s['symbol']] = {
                    'step_size': step,
                    'min_qty': float(lot['minQty']),
                    'precision_qty': int(round(-math.log(step, 10), 0)),
                    'tick_size': tick,
                    'precision_price': int(round(-math.log(tick, 10), 0)),
                    'min_notional': min_notional,
                }
            except Exception as e:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      f"[ERROR] Procesando filtros de {s.get('symbol')}:", e)

        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              f"[INIT] Filtros cargados: {len(self.symbol_filters)} símbolos")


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
            uri = 'wss://fstream.binance.com/stream?streams=' + '/'.join(streams)
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG] URI:", uri, "Symbols:", self.symbols)

            try:
                async with websockets.connect(
                    uri,
                    ping_interval = WS_PING_INTERVAL,
                    ping_timeout  = WS_PING_TIMEOUT
                ) as ws:
                    # ⚡ ADDED: almacenar la referencia al WebSocket
                    self.ws = ws  # ⚡ ADDED

                    await self._reader(ws)

            except (asyncio.CancelledError, websockets.exceptions.ConnectionClosedError) as e:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[INFO] Conexión cerrada o tarea cancelada; reintentando en 5 segundos. Error:", e)
                await asyncio.sleep(5)
            except KeyboardInterrupt:
                print("\n", datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[INFO] Detenido por el usuario (Ctrl+C).")
                break
            except Exception as e:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[ERROR] WebSocket u otro error:", e)
                await asyncio.sleep(5)

        try:
            await self.client.close_connection()
        except Exception as e:
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[INFO] Error al cerrar conexión:", e)
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'), "[INFO] Bot finalizado.")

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
            'diff': 0,
            'asymmetry': 0,
            'pae1': 0,
            'pae': 0,
            'pae5m': 0,
            'strong': 0,
            'volume': 0,
            'distance': 0,
            'microbreak': 0,
            'structure': 0,
        }
        # 1) Obtener todos los tickers USDT y su volumen negociado en las
        #    últimas 24 horas. Se llama una sola vez a futures_ticker() y
        #    se reutiliza la respuesta para el listado y el diccionario de
        #    volúmenes negociados.
        ticker_info = await self.client.futures_ticker()
        vol_dict = {
            t['symbol']: float(t['quoteVolume'])
            for t in ticker_info if t['symbol'].endswith('USDT')
        }
        usdt_tickers = [
            t['symbol'] for t in ticker_info if t['symbol'].endswith('USDT')
        ]
        # Excluir explícitamente BTCUSDT, ETHUSDT y algunos adicionales
        usdt_tickers = [
            s for s in usdt_tickers
            if s not in ('BTCUSDT', 'ETHUSDT', 'PAXGUSDT', 'BNBUSDT', 'BCHUSDT')
        ]
        # Ordenar por volumen y quedarnos con los TOP_VOLUME
        usdt_tickers = sorted(
            usdt_tickers,
            key=lambda s: vol_dict.get(s, 0),
            reverse=True
        )[:TOP_VOLUME]
        print(
            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
            "[INIT] Total tickers USDT:", len(usdt_tickers)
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
        last_volume_tmp = {}
        for sym in usdt_tickers:
            klines = await self.client.futures_klines(
                symbol=sym, interval='5m', limit=60
            )
            trs = []
            for candle, prev in zip(klines[1:], klines[:-1]):
                high = float(candle[2])
                low = float(candle[3])
                prev_close = float(prev[4])
                tr = max(
                    high - low,
                    abs(high - prev_close),
                    abs(low - prev_close)
                )
                trs.append(tr)
            atr_abs = (sum(trs[-ATR_PERIOD:]) / ATR_PERIOD) if len(trs) >= ATR_PERIOD else 0.0
            close_price = float(klines[-1][4])
            atr_pct = atr_abs / close_price if close_price else 0.0
            atr_dict[sym] = atr_pct
            self.atr_values[sym] = atr_abs
            self.atr_pct_values[sym] = atr_pct
            tr_history_tmp[sym] = deque(trs[-ATR_PERIOD:], maxlen=ATR_PERIOD)
            prev_close_tmp[sym] = close_price

            # Calcular EMAs de 5 minutos y PAE (1ᵐ derivada) basado en EMA9
            closes5 = [float(c[4]) for c in klines]
            ema9_5m = None
            ema26_5m = None
            ema26_tmp = None
            ema50_5m = None
            ema50_tmp = None
            ema_hist5 = deque(maxlen=PAE_COUNT_5M + 1)
            pae_hist5 = deque(maxlen=PAE_COUNT_5M)
            pae5_val = None
            if len(closes5) >= 9:
                ema9_tmp = sum(closes5[:9]) / 9
                ema_hist5.append(ema9_tmp)
                start_idx = 9
                if len(closes5) >= 26:
                    for price in closes5[9:26]:
                        ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                        ema_hist5.append(ema9_tmp)
                    ema26_tmp = sum(closes5[:26]) / 26
                    start_idx = 26
                    if len(closes5) >= 50:
                        for price in closes5[26:50]:
                            ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                            ema_hist5.append(ema9_tmp)
                            ema26_tmp = price * (2/27) + ema26_tmp * (1 - 2/27)
                        ema50_tmp = sum(closes5[:50]) / 50
                        start_idx = 50
                for price in closes5[start_idx:]:
                    ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                    ema_hist5.append(ema9_tmp)
                    if ema26_tmp is not None:
                        ema26_tmp = price * (2/27) + ema26_tmp * (1 - 2/27)
                    if ema50_tmp is not None:
                        ema50_tmp = price * (2/51) + ema50_tmp * (1 - 2/51)
                ema9_5m = ema9_tmp
                ema26_5m = ema26_tmp
                ema50_5m = ema50_tmp
                for i in range(1, len(ema_hist5)):
                    pae_val = ema_hist5[i] - ema_hist5[i-1]
                    pae_hist5.append(pae_val)
                pae5_val = pae_hist5[-1] if pae_hist5 else None
            self.ema9_5m[sym] = ema9_5m
            self.ema26_5m[sym] = ema26_5m
            self.ema50_5m[sym] = ema50_5m
            self.ema_history_5m[sym] = ema_hist5
            self.pae_5m[sym] = pae5_val
            self.pae_history_5m[sym] = pae_hist5


        # 3) Quedarnos con los top TOP_VOLATILITY por ATR relativo
        sorted_by_atr = sorted(
            atr_dict.keys(), key=lambda s: atr_dict[s], reverse=True
        )
        self.symbols = sorted_by_atr[:TOP_VOLATILITY]
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'), "[INIT] TOP_VOLATILITY symbols:", self.symbols)



        # Guardar historial de TR y último cierre de 5m solo para los símbolos seleccionados
        self.tr_history_5m = {s: tr_history_tmp.get(s, deque(maxlen=ATR_PERIOD)) for s in self.symbols}
        self.prev_close_5m = {s: prev_close_tmp.get(s) for s in self.symbols}
        self.ema_history_5m = {s: self.ema_history_5m.get(s, deque(maxlen=PAE_COUNT_5M + 1)) for s in self.symbols}
        self.ema50_5m = {s: self.ema50_5m.get(s) for s in self.symbols}
        self.pae_5m = {s: self.pae_5m.get(s) for s in self.symbols}
        self.pae_history_5m = {s: self.pae_history_5m.get(s, deque(maxlen=PAE_COUNT_5M)) for s in self.symbols}
        self.first_deriv_history = {s: self.first_deriv_history.get(s, deque(maxlen=FIRST_DERIV_COUNT_1M)) for s in self.symbols}
        self.ema50 = {s: self.ema50.get(s) for s in self.symbols}

        # 4) Inicializar estructuras por símbolo
        for s in self.symbols:
            self.last_signal_time[s] = 0
            self.closes_history[s]   = deque(maxlen=INIT_CANDLES)
            self.high_history[s]     = deque(maxlen=INIT_CANDLES)
            self.low_history[s]      = deque(maxlen=INIT_CANDLES)
            self.volume_history[s]   = deque(maxlen=20)
            self.last_volume[s]      = None
            self.ema9[s]            = None
            self.ema26[s]           = None
            self.ema50[s]           = None
            self.last_candle_high[s]= None
            self.last_candle_low[s] = None

        # 5) Precargar historiales, EMAs y ATR(1m)
        valid_symbols = []
        for s in self.symbols:
            try:
                success = False
                trs_1m = []
                prev_close1m = None
                vols_1m = []
                for attempt in range(2):
                    klines = await self.client.futures_klines(
                        symbol=s, interval='1m', limit=INIT_CANDLES
                    )
                    # Reiniciar listas para cada intento
                    self.closes_history[s].clear()
                    self.high_history[s].clear()
                    self.low_history[s].clear()
                    trs_1m = []
                    prev_close1m = None
                    vols_1m = []
                    for candle in klines:
                        high_v  = float(candle[2])
                        low_v   = float(candle[3])
                        close_v = float(candle[4])
                        vol_v   = float(candle[5])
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

                    if len(self.high_history[s]) >= 5 and len(self.low_history[s]) >= 5:
                        success = True
                        break

                if not success:
                    print(
                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                        f"[INIT] Datos insuficientes para {s}, descartando",
                    )
                    continue

                if klines:
                    last = klines[-1]
                    self.last_candle_high[s] = float(last[2])
                    self.last_candle_low[s]  = float(last[3])
                    last_volume_tmp[s] = float(last[5])

                hist1m = deque(trs_1m[-ATR_PERIOD:], maxlen=ATR_PERIOD)
                tr_history_1m_tmp[s] = hist1m
                prev_close_1m_tmp[s] = prev_close1m
                atr_1m_tmp[s] = sum(hist1m) / len(hist1m) if hist1m else 0.0

                closes = list(self.closes_history[s])

                # Historial de EMA9 para el cálculo del PAE basado en cierres
                ema_hist = deque(maxlen=PAE_COUNT_1M + 2)
                pae_hist  = deque(maxlen=PAE_COUNT_1M)

                ema9_tmp = None
                ema26_tmp = None
                ema50_tmp = None
                if len(closes) >= EMA_PERIOD:
                    ema9_tmp = sum(closes[:EMA_PERIOD]) / EMA_PERIOD
                    ema_hist.append(ema9_tmp)

                    start_idx = EMA_PERIOD
                    if len(closes) >= 26:
                        for price in closes[EMA_PERIOD:26]:
                            ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                            ema_hist.append(ema9_tmp)
                        ema26_tmp = sum(closes[:26]) / 26
                        start_idx = 26
                        if len(closes) >= 50:
                            for price in closes[26:50]:
                                ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                                ema_hist.append(ema9_tmp)
                                ema26_tmp = price * (2/27) + ema26_tmp * (1 - 2/27)
                            ema50_tmp = sum(closes[:50]) / 50
                            start_idx = 50
                    for price in closes[start_idx:]:
                        ema9_tmp = price * (2/10) + ema9_tmp * (1 - 2/10)
                        ema_hist.append(ema9_tmp)
                        if ema26_tmp is not None:
                            ema26_tmp = price * (2/27) + ema26_tmp * (1 - 2/27)
                        if ema50_tmp is not None:
                            ema50_tmp = price * (2/51) + ema50_tmp * (1 - 2/51)

                    # Calcular PAE2 a partir del historial de EMA9
                    for i in range(2, len(ema_hist)):
                        pae_val = ema_hist[i] - 2 * ema_hist[i-1] + ema_hist[i-2]
                        pae_hist.append(pae_val)

                # Calcular primera derivada a partir del historial de EMA9
                fd_hist = deque(maxlen=FIRST_DERIV_COUNT_1M)
                for i in range(1, len(ema_hist)):
                    fd_hist.append(ema_hist[i] - ema_hist[i-1])

                self.ema9[s] = ema9_tmp
                self.ema26[s] = ema26_tmp
                self.ema50[s] = ema50_tmp
                self.ema_history[s] = ema_hist
                self.pae_history[s]  = pae_hist
                self.first_deriv_history[s] = fd_hist
                volume_history_tmp[s] = deque(vols_1m[-20:], maxlen=20)
                valid_symbols.append(s)

            except Exception as e:
                print(
                    datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                    f"[ERROR] Al precargar datos de {s}:", e,
                )

        # Actualizar la lista de símbolos válidos y limpiar estructuras
        self.symbols = valid_symbols
        self.last_signal_time = {s: self.last_signal_time.get(s, 0) for s in self.symbols}
        self.closes_history  = {s: self.closes_history.get(s, deque(maxlen=INIT_CANDLES)) for s in self.symbols}
        self.high_history    = {s: self.high_history.get(s, deque(maxlen=INIT_CANDLES)) for s in self.symbols}
        self.low_history     = {s: self.low_history.get(s, deque(maxlen=INIT_CANDLES)) for s in self.symbols}
        self.ema9            = {s: self.ema9.get(s) for s in self.symbols}
        self.ema26           = {s: self.ema26.get(s) for s in self.symbols}
        self.ema50           = {s: self.ema50.get(s) for s in self.symbols}
        self.last_candle_high = {s: self.last_candle_high.get(s) for s in self.symbols}
        self.last_candle_low  = {s: self.last_candle_low.get(s) for s in self.symbols}
        self.ema_history     = {s: self.ema_history.get(s, deque(maxlen=PAE_COUNT_1M + 2)) for s in self.symbols}
        self.pae_history     = {s: self.pae_history.get(s, deque(maxlen=PAE_COUNT_1M)) for s in self.symbols}
        self.first_deriv_history = {
            s: self.first_deriv_history.get(s, deque(maxlen=FIRST_DERIV_COUNT_1M))
            for s in self.symbols
        }

        self.tr_history_1m = {s: tr_history_1m_tmp.get(s, deque(maxlen=ATR_PERIOD)) for s in self.symbols}
        self.prev_close_1m = {s: prev_close_1m_tmp.get(s) for s in self.symbols}
        self.atr_values_1m = {s: atr_1m_tmp.get(s, 0.0) for s in self.symbols}
        self.volume_history = {s: volume_history_tmp.get(s, deque(maxlen=20)) for s in self.symbols}
        self.last_volume = {s: last_volume_tmp.get(s) for s in self.symbols}

        # Calcular asimetría inicial para cada símbolo
        self.asymmetry = {}
        for s in self.symbols:
            self.asymmetry[s] = self._calc_asymmetry(
                self.closes_history.get(s, []),
                self.high_history.get(s, []),
                self.low_history.get(s, []),
            )

        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'), "– Pares seleccionados:", self.symbols)

    async def _periodic_refilter(self):
        """
        Cada REFILTER_INTERVAL segundos, vuelve a correr _init_symbols()
        y cierra el WebSocket activo para reconectar con nuevos símbolos.
        """
        while True:
            await asyncio.sleep(REFILTER_INTERVAL)
            ts_str = datetime.now(LOCAL_TZ).strftime('%H:%M:%S')
            print(ts_str, "– Refiltrando pares... Símbolos actuales:", self.symbols)
            await self._init_symbols()
            # ⚡ ADDED: cerrar el WebSocket para reconectar
            if self.ws:
                await self.ws.close()  # ⚡ ADDED

    async def _dashboard_loop(self):
        """Muestra un resumen en consola de los trades activos."""
        while True:
            # Limpiar pantalla
            os.system('cls' if os.name == 'nt' else 'clear')
            print('Active Trades')
            print('-' * 60)
            for sym, t in self.active_trades.items():
                print(
                    f"{sym:<10} "
                    f"TPID: {t.get('tp_order_id')} "
                    f"StopID: {t.get('stop_order_id')} "
                )
            print('\nPress Ctrl+C to exit')
            await asyncio.sleep(1)

    async def _reader(self, ws):
        """
        Lee todos los mensajes del WebSocket de velas y genera señales
        cuando el PAE de 1 minuto produce un patrón válido. Las señales se
        confirman con la tendencia de las EMAs de 5 minutos.
        """
        async for msg_str in ws:
            msg    = json.loads(msg_str)
            stream = msg.get('stream', '')
            data   = msg.get('data', {})
            sym    = stream.split('@')[0].upper()

            # ——— Impresión de depuración cada vez que llega un paquete ———
            print(
                datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                "[DEBUG_reader] Stream recibido:",
                stream,
            )

            if f"@kline_1m" in stream:
                k = data.get('k', {})
                close_price = float(k.get('c', 0))
                open_val    = float(k.get('o', 0))
                high_val    = float(k.get('h', 0))
                low_val     = float(k.get('l', 0))
                volume      = float(k.get('v', 0))
                is_closed   = k.get('x', False)

                self._debug_state(
                    sym,
                    close_price=close_price,
                    open_price=open_val,
                    high_val=high_val,
                    low_val=low_val,
                )

                required = EMA_PERIOD + PAE_COUNT_1M + 2
                if len(self.closes_history[sym]) >= required:
                    prev_ema9  = self.ema9.get(sym)
                    prev_ema26 = self.ema26.get(sym)
                    if prev_ema9 is None:
                        prev_ema9 = sum(list(self.closes_history[sym])[-EMA_PERIOD:]) / EMA_PERIOD
                    if prev_ema26 is None and len(self.closes_history[sym]) >= 26:
                        prev_ema26 = sum(list(self.closes_history[sym])[-26:]) / 26

                    ema9_tmp  = close_price * (2/10) + prev_ema9 * (1 - 2/10)
                    ema26_tmp = None
                    prev_ema50 = self.ema50.get(sym)
                    if prev_ema26 is not None:
                        ema26_tmp = close_price * (2/27) + prev_ema26 * (1 - 2/27)
                    ema50_tmp = close_price if prev_ema50 is None else close_price * (2/51) + prev_ema50 * (1 - 2/51)

                    now_ts = time.time()

                    if is_closed:
                        self.closes_history[sym].append(close_price)
                        self.high_history[sym].append(high_val)
                        self.low_history[sym].append(low_val)
                        self.last_candle_high[sym] = high_val
                        self.last_candle_low[sym] = low_val

                        self.ema9[sym] = ema9_tmp
                        self.ema26[sym] = ema26_tmp
                        self.ema50[sym] = ema50_tmp

                        ema_hist = self.ema_history.setdefault(sym, deque(maxlen=PAE_COUNT_1M + 2))
                        pae_hist = self.pae_history.setdefault(sym, deque(maxlen=PAE_COUNT_1M))
                        fd_hist = self.first_deriv_history.setdefault(sym, deque(maxlen=FIRST_DERIV_COUNT_1M))
                        ema_hist.append(ema9_tmp)
                        if len(ema_hist) >= 2:
                            fd_val = ema_hist[-1] - ema_hist[-2]
                            fd_hist.append(fd_val)
                        pae_val = None
                        if len(ema_hist) >= PAE_COUNT_1M + 2:
                            pae_val = ema_hist[-1] - 2 * ema_hist[-2] + ema_hist[-3]
                            pae_hist.append(pae_val)
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[DEBUG_PAE] {sym} FD: " + ", ".join(f"{v:.6f}" for v in list(fd_hist)[-FIRST_DERIV_COUNT_1M:])
                        )
                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[DEBUG_PAE] {sym} PAEs: " + ", ".join(f"{v:.6f}" for v in list(pae_hist)[-PAE_COUNT_1M:])
                        )

                        prev_close1m = self.prev_close_1m.get(sym)
                        if prev_close1m is not None:
                            tr = max(
                                high_val - low_val,
                                abs(high_val - prev_close1m),
                                abs(low_val - prev_close1m)
                            )
                        else:
                            tr = high_val - low_val
                        hist1m = self.tr_history_1m.setdefault(sym, deque(maxlen=ATR_PERIOD))
                        hist1m.append(tr)
                        self.atr_values_1m[sym] = sum(hist1m) / len(hist1m)
                        self.prev_close_1m[sym] = close_price

                        self.asymmetry[sym] = self._calc_asymmetry(
                            self.closes_history[sym],
                            self.high_history[sym],
                            self.low_history[sym],
                        )

                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            "[DEBUG_reader]   → Vela 1m cerrada para", sym,
                            ", close:", close_price,
                            ", high:", high_val,
                            ", low:", low_val,
                            ", asym:", f"{self.asymmetry[sym]:.6f}",
                          )

                        atr = self.atr_values_1m.get(sym, 0)
                        open_val = float(k.get('o', 0))
                        body = close_price - open_val
                        body_limit = 0.4 * atr

                        print(
                            datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                            f"[DEBUG_strong] Body: {body:.6f} Lim: {body_limit:.6f}"
                        )

                        fd_long, fd_short = self._should_trigger_first_deriv(fd_hist)
                        pae_vals = list(pae_hist)[-PAE_COUNT_1M:]

                        if fd_long or fd_short:
                            self.contadores['pae1'] += 1

                            trigger_long, trigger_short = self._should_trigger_signal(pae_hist)
                            if trigger_long or trigger_short:
                                self.contadores['pae'] += 1

                                atr = self.atr_values.get(sym, 0)
                                ema9_5 = self.ema9_5m.get(sym)
                                ema26_5 = self.ema26_5m.get(sym)
                                diff5 = (
                                    abs(ema9_5 - ema26_5)
                                    if ema9_5 is not None and ema26_5 is not None
                                    else 0
                                )
                                atr_factor = atr * float(DIFF_FACTOR)

                                if (
                                    now_ts - self.last_signal_time.get(sym, 0) >= COOLDOWN
                                    and atr > 0
                                    and ema9_5 is not None and ema26_5 is not None
                                ):

                                    asymmetry = self.asymmetry.get(sym, 0)

                                    pae5_hist = self.pae_history_5m.get(sym, [])
                                    pae5_str = ", ".join(
                                        f"{v:.6f}" for v in list(pae5_hist)[-PAE_COUNT_5M:]
                                    ) or "None"
                                    asym_threshold = (
                                        self.atr_values_1m.get(sym, 0)
                                        * float(ASYMMETRY_FACTOR)
                                    )
                                    last_closes = list(self.closes_history[sym])[-3:]
                                    pae_str = ", ".join(f"{v:.6f}" for v in pae_vals)
                                    closes_str = ", ".join(f"{c:.6f}" for c in last_closes)

                                # ---- Expansión eliminada ----
                                    fd_str = ", ".join(
                                        f"{v:.6f}" for v in list(fd_hist)[-FIRST_DERIV_COUNT_1M:]
                                    )
                                    print(
                                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                                        f"[DEBUG_reader] FD1m: {fd_str} PAE1m: {pae_str} "
                                        f"PAE5m: {pae5_str} "
                                        f"Asym: {asymmetry:.6f} T_Asym: {asym_threshold:.6f} "
                                        f"Closes: {closes_str} Diff5: {diff5:.6f} "
                                        f"T_Diff: {atr_factor:.6f}"
                                    )
                                    self._log_counters(sym)


                                    passed_diff = diff5 > atr_factor
                                    passed_asym = (
                                        (asymmetry > asym_threshold and trigger_long)
                                        or (asymmetry < -asym_threshold and trigger_short)
                                    )
                                    passed_pae5m = False
                                    if pae5_hist:
                                        passed_pae5m = self._passes_pae5m_filter(
                                            pae5_hist, trigger_long, trigger_short
                                        )

                                # ---- Vela fuerte ----
                                    if trigger_long:
                                        passed_strong = body > 0 and abs(body) > body_limit
                                    elif trigger_short:
                                        passed_strong = body < 0 and abs(body) > body_limit
                                    else:
                                        passed_strong = abs(body) > body_limit

                                    if passed_strong:
                                        self.contadores['strong'] += 1

                                    if passed_diff:
                                        self.contadores['diff'] += 1
                                    if passed_asym:
                                        self.contadores['asymmetry'] += 1
                                    if passed_pae5m:
                                        self.contadores['pae5m'] += 1

                                    # ---- Filtro de volumen ----
                                    avg_vol_prev = sum(self.volume_history.get(sym, [])) / len(self.volume_history.get(sym, [])) if self.volume_history.get(sym) else 0
                                    passed_volume = volume >= avg_vol_prev * float(VOLUME_FACTOR)
                                    if passed_volume:
                                        self.contadores['volume'] += 1

                                    print(
                                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                                        f"[DEBUG_volume] {sym} Vol: {volume:.6f} Lim: {(avg_vol_prev * float(VOLUME_FACTOR)):.6f}"
                                    )

                                    self.volume_history[sym].append(volume)
                                    self.last_volume[sym] = volume

                                    ema50_val = self.ema50.get(sym)
                                    atr1 = self.atr_values_1m.get(sym, 0)
                                    dist_limit_price = atr1 * float(DIST_EMA_FACTOR)
                                    passed_distance = True
                                    limit_price = None
                                    if ema50_val is not None:
                                        if trigger_long:
                                            limit_price = ema50_val + dist_limit_price
                                            if close_price > limit_price:
                                                passed_distance = False
                                        elif trigger_short:
                                            limit_price = ema50_val - dist_limit_price
                                            if close_price < limit_price:
                                                passed_distance = False
                                    if passed_distance:
                                        self.contadores['distance'] += 1

                                    limit_price_str = f"{limit_price:.6f}" if limit_price is not None else "None"
                                    print(
                                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                                        f"[DEBUG_distance] {sym} Close: {close_price:.6f} Lim: {limit_price_str}"
                                    )

                                    passed_structure, swing_high, swing_low, recorrido = self._passes_structure_filter(
                                        sym,
                                        close_price,
                                        trigger_long,
                                        trigger_short,
                                    )
                                    if passed_structure:
                                        self.contadores['structure'] += 1

                                    rango70 = None
                                    if swing_high is not None and swing_low is not None:
                                        rango70 = 0.7 * (swing_high - swing_low)
                                    sh_str = f"{swing_high:.6f}" if swing_high is not None else "None"
                                    sl_str = f"{swing_low:.6f}" if swing_low is not None else "None"
                                    rec_str = f"{recorrido:.6f}" if recorrido is not None else "None"
                                    r70_str = f"{rango70:.6f}" if rango70 is not None else "None"
                                    print(
                                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                                        f"[DEBUG_structure] {sym} SH: {sh_str} SL: {sl_str} Rec: {rec_str} 70%: {r70_str}"
                                    )

                                    passed_micro, br_high, br_low = self._passes_microbreak(
                                        sym,
                                        close_price,
                                        trigger_long,
                                        trigger_short,
                                    )
                                    if passed_micro:
                                        self.contadores['microbreak'] += 1

                                    br_high_str = f"{br_high:.6f}" if br_high is not None else "None"
                                    br_low_str = f"{br_low:.6f}" if br_low is not None else "None"
                                    print(
                                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                                        f"[DEBUG_microbreak] {sym} Close: {close_price:.6f} Hi: {br_high_str} Lo: {br_low_str}"
                                    )

                                    print(
                                        f"{sym} – diff ok? {passed_diff} (total diff: {self.contadores['diff']})"
                                    )
                                    print(
                                        f"{sym} – asym ok? {passed_asym} (total asym: {self.contadores['asymmetry']})"
                                    )
                                    print(
                                        f"{sym} – pae5m ok? {passed_pae5m} (total pae5m: {self.contadores['pae5m']})"
                                    )
                                    print(
                                        f"{sym} – strong ok? {passed_strong} (total strong: {self.contadores['strong']})"
                                    )
                                    print(
                                        f"{sym} – volume ok? {passed_volume} (total vol: {self.contadores['volume']})"
                                    )
                                    print(
                                        f"{sym} – distance ok? {passed_distance} (total dist: {self.contadores['distance']})"
                                    )
                                    print(
                                        f"{sym} – structure ok? {passed_structure} (total structure: {self.contadores['structure']})"
                                    )
                                    print(
                                        f"{sym} – micro ok? {passed_micro} (total micro: {self.contadores['microbreak']})"
                                    )
                                    self._log_counters(sym)

                                    if (
                                        passed_diff
                                        and passed_asym
                                        and passed_pae5m
                                        and passed_strong
                                        and passed_volume
                                        and passed_distance
                                        and passed_structure
                                        and passed_micro
                                        and (fd_long or fd_short)
                                        and (
                                            (trigger_long and fd_long) or (trigger_short and fd_short)
                                        )
                                    ):
                                        if trigger_long and ema9_5 > ema26_5:
                                            buffer = atr * float(SL_BUFFER_ATR)
                                            lows = self.low_history.get(sym, [])
                                            if len(lows) >= 2:
                                                low_level = min(lows[-1], lows[-2])
                                            else:
                                                low_level = low_val
                                            sl = low_level - buffer
                                            risk = close_price - sl
                                            tp = close_price + risk * float(RR_FACTOR)
                                            asyncio.create_task(
                                                place_futures_order_async(
                                                    self.client,
                                                    self,
                                                    sym,
                                                    'long',
                                                    close_price,
                                                    sl,
                                                    tp,
                                                )
                                            )
                                            self.last_signal_time[sym] = now_ts
                                        elif trigger_short and ema9_5 < ema26_5:
                                            buffer = atr * float(SL_BUFFER_ATR)
                                            highs = self.high_history.get(sym, [])
                                            if len(highs) >= 2:
                                                high_level = max(highs[-1], highs[-2])
                                            else:
                                                high_level = high_val
                                            sl = high_level + buffer
                                            risk = sl - close_price
                                            tp = close_price - risk * float(RR_FACTOR)
                                            asyncio.create_task(
                                                place_futures_order_async(
                                                    self.client,
                                                    self,
                                                    sym,
                                                    'short',
                                                    close_price,
                                                    sl,
                                                    tp,
                                                )
                                            )
                                            self.last_signal_time[sym] = now_ts

            elif f"@kline_5m" in stream:
                k5 = data.get('k', {})
                self._debug_state(sym)
                close_5m = float(k5.get('c', 0))
                high_5m = float(k5.get('h', 0))
                low_5m = float(k5.get('l', 0))
                is_closed_5m = k5.get('x', False)
                if is_closed_5m:
                    prev9_5 = self.ema9_5m.get(sym)
                    prev26_5 = self.ema26_5m.get(sym)
                    prev50_5 = self.ema50_5m.get(sym)
                    ema9_new = close_5m if prev9_5 is None else close_5m * (2/10) + prev9_5 * (1 - 2/10)
                    ema26_new = close_5m if prev26_5 is None else close_5m * (2/27) + prev26_5 * (1 - 2/27)
                    ema50_new = close_5m if prev50_5 is None else close_5m * (2/51) + prev50_5 * (1 - 2/51)
                    self.ema9_5m[sym] = ema9_new
                    self.ema26_5m[sym] = ema26_new
                    self.ema50_5m[sym] = ema50_new

                    ema_hist5 = self.ema_history_5m.setdefault(sym, deque(maxlen=PAE_COUNT_5M + 1))
                    ema_hist5.append(ema9_new)
                    pae_hist5 = self.pae_history_5m.setdefault(sym, deque(maxlen=PAE_COUNT_5M))
                    if len(ema_hist5) >= 2:
                        pae_val = ema_hist5[-1] - ema_hist5[-2]
                        self.pae_5m[sym] = pae_val
                        pae_hist5.append(pae_val)
                    else:
                        self.pae_5m[sym] = None

                    # Actualizar ATR(14) en 5 minutos
                    prev_close = self.prev_close_5m.get(sym)
                    if prev_close is not None:
                        tr = max(high_5m - low_5m, abs(high_5m - prev_close), abs(low_5m - prev_close))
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
                    pae5_dbg = self.pae_5m.get(sym)
                    pae5_str = f"{pae5_dbg:.6f}" if pae5_dbg is not None else "None"
                    print(
                        datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                        f"[DEBUG_5m] EMA9_5m: {ema9_new:.6f} EMA26_5m: {ema26_new:.6f} "
                        f"EMA50_5m: {ema50_new:.6f} Diff5: {diff5:.6f} ATR5: {atr:.6f} "
                        f"ATRxF: {atr_factor:.6f} PAE5m: {pae5_str}"
                    )
            else:
                self._debug_state(sym)
            
            self._log_counters(sym)

if __name__ == '__main__':
    enable_dash = os.getenv('DASHBOARD') == '1' or '--dashboard' in sys.argv
    try:
        bot = ImbalanceBot(API_KEY, API_SECRET, enable_dashboard=enable_dash)
        asyncio.run(bot.start())
    except KeyboardInterrupt:
        pass

