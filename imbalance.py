import asyncio
import json
import time
import math
from decimal import Decimal
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import deque
import os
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

# Cantidad de niveles que consideramos en cada stream
DEPTH_LEVEL_NARROW  = 5
DEPTH_LEVEL_WIDE    = 20  # Ahora tomamos top 20 niveles (depth20@100ms)

# Pesos para imbalance estrecho (5 niveles)
WEIGHTS_NARROW = [1.0, 0.8, 0.6, 0.4, 0.2]

# Pesos para imbalance amplio (20 niveles, decrecientes de 1.0 a 0.05)
WEIGHTS_WIDE   = [
    1.0 - i * (0.95) / (DEPTH_LEVEL_WIDE - 1)
    for i in range(DEPTH_LEVEL_WIDE)
]

# Ventana de desequilibrio reducida a 500 ms
IMB_NARROW_WINDOW  = 500
IMB_WIDE_WINDOW    = 500

# Umbrales estrictos para anticipar
UMB_NARROW_ANT     = 0.50
UMB_WIDE_ANT       = 0.30
UMB_NARROW_BUFFER  = 0.30
UMB_WIDE_BUFFER    = 0.18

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
TOP_VOLATILITY     = 25    # Solo 1 par para pruebas
CANDIDATE_POOL     = 200

# Ventana para buckets de 1 segundo (para CVD/VWAP si se usa)
TRADE_SECONDS_WINDOW = 5

# Número de muestras consecutivas de imbalance para llegar a 500 ms (400/100 = 4)
RUN_IMB_MS         = 2600
RUN_IMB_TICKS      = int(RUN_IMB_MS / 100)

# Mínimo de flujo neto en 1 s (para filtrar ruido)
CVD_WINDOW_MS      = 500
CVD_LARGO_MIN_USDT = Decimal('300')

async def place_futures_order_async(client, sym, signal, entry, sl, tp):
    """
    Envía orden de mercado + SL + TP asegurándose de cumplir:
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
                    'text': f"🔔 {signal.upper()} {sym}\nEntry: {entry:.6f}  SL: {sl:.6f}  TP: {tp:.6f}"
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

    # 5) Obtener exchange_info y los filtros de este símbolo
    try:
        info     = await client.futures_exchange_info()
        sym_info = next(s for s in info['symbols'] if s['symbol'] == sym)
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR AL OBTENER exchange_info (", sym, "):", e)
        return

    # 6) Extraer filtros LOT_SIZE y PRICE_FILTER
    lot_filter     = next(f for f in sym_info['filters'] if f['filterType'] == 'LOT_SIZE')
    step_size      = float(lot_filter['stepSize'])
    min_qty        = float(lot_filter['minQty'])
    precision_qty  = int(round(-math.log(step_size, 10), 0))
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– step_size:", step_size, "min_qty:", min_qty, "precision_qty:", precision_qty)

    price_filter   = next(f for f in sym_info['filters'] if f['filterType'] == 'PRICE_FILTER')
    tick_size      = float(price_filter['tickSize'])
    precision_price= int(round(-math.log(tick_size, 10), 0))
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– tick_size:", tick_size, "precision_price:", precision_price)

    # 7) Extraer minNotional (si existe; si no, queda 0.0)
    try:
        min_notional = float(
            next(f['minNotional'] for f in sym_info['filters'] if f['filterType'] == 'MIN_NOTIONAL')
        )
    except StopIteration:
        min_notional = 0.0
    except Exception as e:
        min_notional = 0.0
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– Error al extraer minNotional, se usará 0.0, error:", e)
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
    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
          "– SL formateado:", sl_price, "TP formateado:", tp_price)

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
        await client.futures_create_order(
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
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR GENÉRICO SL (", sym, "):", e)

    # 14) Programar TP (TAKE_PROFIT_MARKET)
    try:
        await client.futures_create_order(
            symbol        = sym,
            side          = opposite,
            type          = 'TAKE_PROFIT_MARKET',
            stopPrice     = f"{tp_price}",
            closePosition = True
        )
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– TP programado a", tp_price)
    except BinanceAPIException as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR TP (", sym, "):", e)
    except Exception as e:
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
              "– ERROR GENÉRICO TP (", sym, "):", e)


async def compute_cci(typicals, period=10):
    """Compute Commodity Channel Index (CCI) from typical prices.

    The input ``typicals`` should contain the typical price of each
    candle, calculated as ``(high + low + close) / 3``. This function
    calculates the SMA of the last ``period`` typical prices, their
    mean absolute deviation and finally the CCI using the classic
    ``0.015`` constant.
    """
    if len(typicals) < period:
        return None
    series = typicals[-period:]
    sma = sum(series) / period
    mean_dev = sum(abs(tp - sma) for tp in series) / period
    if mean_dev == 0:
        return 0.0
    return (typicals[-1] - sma) / (0.015 * mean_dev)


class ImbalanceBot:
    def __init__(self, api_key, api_secret):
        self.api_key            = api_key
        self.api_secret         = api_secret
        self.symbols            = []

        # CVD (flujo neto 1s)
        self.trade_flow         = {}
        self.cvd_deque          = {}

        # Colas de imbalance
        self.imb_narrow_deque   = {}
        self.imb_wide_deque     = {}

        # Contadores positivos/negativos
        self.imb_narrow_run     = {}
        self.imb_wide_run       = {}
        self.imb_narrow_run_neg = {}
        self.imb_wide_run_neg   = {}

        # Timestamps y estructuras de book
        self.last_trade_ts      = {}
        self.wide_books_ts      = {}
        self.last_signal_time   = {}

        # Estructura para guardar book amplio
        self.wide_books         = {}

        # Flags para detectar subida del bid y caída del ask
        self.last_best_bid      = {}
        self.bid_rose           = {}
        self.last_best_ask      = {}
        self.ask_fell           = {}

        # Warm-up: saber cuándo ya recibimos al menos un depth estrecho
        self.initialized        = {}

        # Cola para mensajes de depth estrecho (5 niveles)
        self.depth_queue        = asyncio.Queue(maxsize=1000)

        # ATR values
        self.atr_values         = {}

        # Historial de cierres de velas 1m para cada símbolo (hasta 11 cierres)
        self.closes_history     = {}
        # Historial de precios típicos para CCI
        self.typical_history    = {}

        # Almacenar último CCI10 calculado y el previo por símbolo
        self.cci10             = {}
        self.prev_cci          = {}

        # ⚡ ADDED: almacenamiento del último máximo y mínimo de vela 1m
        self.last_candle_high   = {}  # ⚡ ADDED
        self.last_candle_low    = {}  # ⚡ ADDED

        # ⚡ ADDED: guardar la referencia al WebSocket para cerrarlo en el refilter
        self.ws                 = None  # ⚡ ADDED

    async def start(self):
        """
        1) Crea cliente asíncrono de Binance Futures
        2) Inicializa símbolos (por ATR)
        3) Lanza tarea periódica de refiltrado cada REFILTER_INTERVAL
        4) Abre WebSocket con streams:
           - {sym}@depth{DEPTH_LEVEL_NARROW}@100ms
           - {sym}@depth{DEPTH_LEVEL_WIDE}@100ms
           - {sym}@trade
           - {sym}@kline_1m
        5) Ejecuta en paralelo _reader(ws) y _process_queue()
        6) Si el WebSocket cierra, se reconecta con nuevos símbolos
        """
        self.client = await AsyncClient.create(self.api_key, self.api_secret)

        await self._init_symbols()
        asyncio.create_task(self._periodic_refilter())

        while True:
            # Construir URI del WebSocket
            streams = []
            for s in self.symbols:
                sl = s.lower()
                streams.append(f"{sl}@depth{DEPTH_LEVEL_NARROW}@100ms")
                streams.append(f"{sl}@depth{DEPTH_LEVEL_WIDE}@100ms")
                streams.append(f"{sl}@trade")
                streams.append(f"{sl}@kline_1m")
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

                    # Creamos dos tareas separadas: lector y procesador
                    reader_task   = asyncio.create_task(self._reader(ws))
                    processor_task= asyncio.create_task(self._process_queue())

                    # ⚡ ADDED: esperamos a que cualquiera termine
                    done, pending = await asyncio.wait(
                        [reader_task, processor_task],
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    # Cancelamos la(s) tarea(s) que queden pendientes
                    for task in pending:
                        task.cancel()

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

    async def _init_symbols(self):
        """
        1) Tomar todos los tickers USDT de Futures.
        2) Calcular ATR(5 min) para cada símbolo y quedarnos con los más altos.
        3) Inicializar estructuras para cada símbolo final.
        """
        # 1) Obtener todos los tickers USDT y su volumen negociado en las 
        #    últimas 24 horas
        tickers   = await self.client.futures_ticker()
        vol_info  = await self.client.futures_ticker()
        vol_dict  = {
            t['symbol']: float(t['quoteVolume'])
            for t in vol_info if t['symbol'].endswith('USDT')
        }
        usdt_tickers = [t['symbol'] for t in tickers if t['symbol'].endswith('USDT')]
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
        for sym in usdt_tickers:
            klines = await self.client.futures_klines(
                symbol=sym, interval='5m', limit=15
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
            atr_abs = (sum(trs[-14:]) / 14) if len(trs) >= 14 else 0.0
            close_price = float(klines[-1][4])
            atr_pct = atr_abs / close_price if close_price else 0.0
            atr_dict[sym] = atr_pct
            self.atr_values[sym] = atr_abs

        # 3) Quedarnos con los top TOP_VOLATILITY por ATR relativo
        sorted_by_atr = sorted(
            atr_dict.keys(), key=lambda s: atr_dict[s], reverse=True
        )
        self.symbols = sorted_by_atr[:TOP_VOLATILITY]
        print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'), "[INIT] TOP_VOLATILITY symbols:", self.symbols)

        # 4) Inicializar colas, deques y flags para cada símbolo final
        for s in self.symbols:
            self.trade_flow[s]         = Decimal('0')
            self.cvd_deque[s]          = deque()
            self.imb_narrow_deque[s]   = deque(maxlen=int(IMB_NARROW_WINDOW / 100))
            self.imb_wide_deque[s]     = deque(maxlen=int(IMB_WIDE_WINDOW   / 100))

            self.imb_narrow_run[s]     = 0
            self.imb_wide_run[s]       = 0
            self.imb_narrow_run_neg[s] = 0
            self.imb_wide_run_neg[s]   = 0

            self.last_trade_ts[s]      = 0
            self.wide_books_ts[s]      = 0
            self.wide_books[s]         = ([], [])
            self.last_signal_time[s]   = 0

            self.last_best_bid[s]      = Decimal('0')
            self.bid_rose[s]           = False

            self.last_best_ask[s]      = Decimal('0')
            self.ask_fell[s]           = False

            self.initialized[s]        = False

            # Historial de cierres 1m y últimos high/low de vela
            self.closes_history[s]     = deque(maxlen=11)
            self.typical_history[s]    = deque(maxlen=11)
            self.last_candle_high[s]   = None  # ⚡ ADDED
            self.last_candle_low[s]    = None  # ⚡ ADDED
            self.cci10[s]              = None
            self.prev_cci[s]           = None

        # 5) Llenar historial inicial de cierres y CCI con 10 velas 1m previas
        for s in self.symbols:
            klines_1m = await self.client.futures_klines(symbol=s, interval='1m', limit=10)
            for k in klines_1m:
                high = float(k[2])
                low = float(k[3])
                close = float(k[4])
                typical = (high + low + close) / 3
                self.typical_history[s].append(typical)
                self.closes_history[s].append(close)

            if len(self.typical_history[s]) == 10:
                self.cci10[s] = await compute_cci(list(self.typical_history[s]), period=10)
                self.prev_cci[s] = None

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

    async def _reader(self, ws):
        """
        Lee todos los mensajes del WebSocket:
         - {sym}@trade          → actualiza CVD
         - {sym}@depth{DEPTH_LEVEL_WIDE}@100ms → actualiza best_bid/best_ask, bid_rose/ask_fall y guarda wide_books
         - {sym}@depth{DEPTH_LEVEL_NARROW}@100ms → encola (msg, timestamp) en self.depth_queue
         - {sym}@kline_1m       → guarda high/low de velas 1m
        """
        async for msg_str in ws:
            msg    = json.loads(msg_str)
            stream = msg.get('stream', '')
            data   = msg.get('data', {})
            sym    = stream.split('@')[0].upper()
            now_ms = int(time.time() * 1000)

            # ——— Impresión de depuración cada vez que llega un paquete ———
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_reader] Stream recibido:", stream)

            # 1) Procesar trades para CVD
            if '@trade' in stream:
                qty    = Decimal(data['q'])
                signed = qty if not data['m'] else -qty
                self.trade_flow[sym] += signed
                self.last_trade_ts[sym] = now_ms

                dq = self.cvd_deque[sym]
                dq.append((now_ms, signed))
                # Mantener solo los últimos 500 ms
                while dq and now_ms - dq[0][0] > CVD_WINDOW_MS:
                    dq.popleft()

                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_reader]   → Trade procesado para", sym,
                      "qty:", qty, "signed:", signed,
                      "trade_flow:", self.trade_flow[sym])

            # 2) Procesar depth20@100ms: bid_rose / ask_fell + guardar wide_books
            elif f"@depth{DEPTH_LEVEL_WIDE}@100ms" in stream:
                bids = data.get('b', [])
                asks = data.get('a', [])

                new_best_bid = Decimal(bids[0][0]) if bids else Decimal('0')
                prev_bid     = self.last_best_bid[sym]
                if new_best_bid > prev_bid and prev_bid != Decimal('0'):
                    self.bid_rose[sym] = True
                else:
                    self.bid_rose[sym] = False
                self.last_best_bid[sym] = new_best_bid

                new_best_ask = Decimal(asks[0][0]) if asks else Decimal('0')
                prev_ask     = self.last_best_ask[sym]
                if new_best_ask < prev_ask and prev_ask != Decimal('0'):
                    self.ask_fell[sym] = True
                else:
                    self.ask_fell[sym] = False
                self.last_best_ask[sym] = new_best_ask

                self.wide_books[sym]   = (bids, asks)
                self.wide_books_ts[sym] = now_ms
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_reader]   → Depth20 procesado para", sym,
                      "best_bid:", new_best_bid, "best_ask:", new_best_ask,
                      "bid_rose:", self.bid_rose[sym], "ask_fell:", self.ask_fell[sym])

            # 3) Procesar depth5@100ms: encolamos para imbalance estrecho
            elif f"@depth{DEPTH_LEVEL_NARROW}@100ms" in stream:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_reader]   → Encolando DEPTH5 para", sym)
                await self.depth_queue.put((msg, now_ms))

            # 4) Procesar velas 1m para breakout:
            elif f"@kline_1m" in stream:
                k = data.get('k', {})
                if k.get('x', False):  # Vela 1m cerrada
                    close_price = float(k.get('c', 0))
                    high_val    = float(k.get('h', 0))
                    low_val     = float(k.get('l', 0))

                    self.closes_history[sym].append(close_price)
                    typical = (high_val + low_val + close_price) / 3
                    self.typical_history[sym].append(typical)

                    prev = self.cci10.get(sym)
                    cci_val = await compute_cci(list(self.typical_history[sym]), period=10)
                    self.prev_cci[sym] = prev
                    self.cci10[sym] = cci_val

                    # ⚡ ADDED: almacenar high y low de la vela cerrada
                    self.last_candle_high[sym] = high_val  # ⚡ ADDED
                    self.last_candle_low[sym]  = low_val   # ⚡ ADDED
                    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                          "[DEBUG_reader]   → Vela 1m cerrada para", sym,
                          ", close:", close_price,
                          ", high:", high_val,
                          ", low:", low_val,
                          ", cci:", cci_val,
                          ", prev:", prev)

    async def _process_queue(self):
        """
        Toma cada mensaje de depth5 de self.depth_queue, calcula imbalance estrecho y amplio,
        actualiza contadores de runs, comprueba bid_rose/ask_fall, filtra por cooldown,
        aplica filtro de breakout de vela y dispara place_futures_order_async.
        """
        while True:
            msg, depth_ts = await self.depth_queue.get()
            data = msg.get('data', {})
            bids = data.get('b', [])[:DEPTH_LEVEL_NARROW]
            asks = data.get('a', [])[:DEPTH_LEVEL_NARROW]
            sym  = msg['stream'].split('@')[0].upper()
            cci      = self.cci10.get(sym)
            prev_cci = self.prev_cci.get(sym)

            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue] CCI", sym,
                  "prev:", prev_cci, "actual:", cci)

            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue] Procesando DEPTH5 para", sym)

            # Warm-up: hasta procesar al menos 1 depth estrecho por símbolo
            if not self.initialized[sym]:
                self.initialized[sym] = True
                self.cvd_deque[sym].clear()
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_process_queue]   → Warm-up completado para", sym)
                continue

            # Verificamos que bids y asks no estén vacíos
            if not bids or not asks:
                continue

            # 1) Filtrar por CVD corto (500 ms)
            price_lvl1 = Decimal(bids[0][0])
            cvd_short  = sum(val for ts, val in self.cvd_deque[sym])
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue]   → CVD corto para", sym,
                  ":", cvd_short, "precio nivel1:", price_lvl1)
            if price_lvl1 * abs(cvd_short) < CVD_LARGO_MIN_USDT:
                continue

            # 2) Calcular imbalance estrecho (5 niveles)
            num_n = den_n = Decimal('0')
            for w, (bp, bv_str), (ap, av_str) in zip(WEIGHTS_NARROW, bids, asks):
                bv = Decimal(bv_str)
                av = Decimal(av_str)
                num_n += Decimal(str(w)) * (bv - av)
                den_n += Decimal(str(w)) * (bv + av)
            imb_narrow_tick = float(num_n / den_n) if den_n else 0.0

            dq_n = self.imb_narrow_deque[sym]
            dq_n.append(imb_narrow_tick)
            if len(dq_n) > int(IMB_NARROW_WINDOW / 100):
                dq_n.popleft()
            imb_narrow_avg = (sum(x for x in dq_n) / len(dq_n)) if dq_n else 0.0
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue]   → Imbalance estrecho para", sym,
                  ": tick:", imb_narrow_tick, "avg:", imb_narrow_avg)

            # 3) Calcular imbalance amplio (20 niveles)
            wbids, wasks = self.wide_books[sym]
            if len(wbids) < DEPTH_LEVEL_WIDE or len(wasks) < DEPTH_LEVEL_WIDE:
                continue
            num_w = den_w = Decimal('0')
            for w, (bp, bv_str), (ap, av_str) in zip(
                WEIGHTS_WIDE, wbids[:DEPTH_LEVEL_WIDE], wasks[:DEPTH_LEVEL_WIDE]
            ):
                bv = Decimal(bv_str)
                av = Decimal(av_str)
                num_w += Decimal(str(w)) * (bv - av)
                den_w += Decimal(str(w)) * (bv + av)
            imb_wide_tick = float(num_w / den_w) if den_w else 0.0

            dq_w = self.imb_wide_deque[sym]
            dq_w.append(imb_wide_tick)
            if len(dq_w) > int(IMB_WIDE_WINDOW / 100):
                dq_w.popleft()
            imb_wide_avg = (sum(x for x in dq_w) / len(dq_w)) if dq_w else 0.0
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue]   → Imbalance amplio para", sym,
                  ": tick:", imb_wide_tick, "avg:", imb_wide_avg)

            # 4) Actualizar contadores de “runs” para imbalance estrecho y amplio
            #    POSITIVO estrecho
            if imb_narrow_avg >= UMB_NARROW_ANT:
                self.imb_narrow_run[sym] += 1
            elif imb_narrow_avg >= UMB_NARROW_BUFFER:
                self.imb_narrow_run[sym] = max(self.imb_narrow_run[sym] - 1, 0)
            else:
                self.imb_narrow_run[sym] = 0

            #    NEGATIVO estrecho
            if imb_narrow_avg <= -UMB_NARROW_ANT:
                self.imb_narrow_run_neg[sym] += 1
            elif imb_narrow_avg <= -UMB_NARROW_BUFFER:
                self.imb_narrow_run_neg[sym] = max(self.imb_narrow_run_neg[sym] - 1, 0)
            else:
                self.imb_narrow_run_neg[sym] = 0

            #    POSITIVO amplio
            if imb_wide_avg >= UMB_WIDE_ANT:
                self.imb_wide_run[sym] += 1
            elif imb_wide_avg >= UMB_WIDE_BUFFER:
                self.imb_wide_run[sym] = max(self.imb_wide_run[sym] - 1, 0)
            else:
                self.imb_wide_run[sym] = 0

            #    NEGATIVO amplio
            if imb_wide_avg <= -UMB_WIDE_ANT:
                self.imb_wide_run_neg[sym] += 1
            elif imb_wide_avg <= -UMB_WIDE_BUFFER:
                self.imb_wide_run_neg[sym] = max(self.imb_wide_run_neg[sym] - 1, 0)
            else:
                self.imb_wide_run_neg[sym] = 0

            bid_rise = self.bid_rose[sym]
            ask_fall = self.ask_fell[sym]
            print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                  "[DEBUG_process_queue]   → Contadores runs para", sym,
                  ": imb_narrow_run:", self.imb_narrow_run[sym],
                  "imb_narrow_run_neg:", self.imb_narrow_run_neg[sym],
                  "imb_wide_run:", self.imb_wide_run[sym],
                  "imb_wide_run_neg:", self.imb_wide_run_neg[sym],
                  "bid_rise:", bid_rise,
                  "ask_fall:", ask_fall)

            now_ts = time.time()
            if now_ts - self.last_signal_time[sym] < COOLDOWN:
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_process_queue]   → En cooldown para", sym)
                continue

            # 5) SEÑAL LONG: imbalance estrecho+amplio POSITIVOS + bid_rise + breakout
            if (
                self.imb_narrow_run[sym] >= RUN_IMB_TICKS and
                self.imb_wide_run[sym]   >= RUN_IMB_TICKS and
                bid_rise
            ):
                if not (
                    cci is not None and prev_cci is not None and
                    cci > prev_cci and
                    cci > 50
                ):
                    continue
                # ⚡ ADDED: filtro de breakout para LONG
                last_high = self.last_candle_high.get(sym)
                entry     = float(self.last_best_bid[sym])
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_process_queue]   → Último high vela previa para", sym,
                      ":", last_high, ", entrada propuesta:", entry)
                if last_high is not None and entry <= last_high:
                    # Si no rompe el máximo de la vela previa, no entramos
                    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                          "[DEBUG_process_queue]   → No rompe máximo previo para", sym)
                    continue  # ⚡ ADDED

                # — Compruebo que el par aún exista en atr_values —
                if sym not in self.atr_values:
                    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                          "[DEBUG_process_queue]   → ATR no disponible para", sym)
                    continue

                atr   = self.atr_values[sym]
                if atr <= 0:
                    continue
                sl    = entry - atr
                tp    = entry + 2 * atr
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "– SEÑAL ANTIC. LONG", sym,
                      "entrada=", entry,
                      "SL=", sl,
                      "TP=", tp)
                asyncio.create_task(place_futures_order_async(self.client, sym, 'long', entry, sl, tp))
                self.last_signal_time[sym] = now_ts
                self.imb_narrow_run[sym]   = 0
                self.imb_wide_run[sym]     = 0
                self.bid_rose[sym]         = False
                continue

            # 6) SEÑAL SHORT: imbalance estrecho+amplio NEGATIVOS + ask_fall + breakout
            if (
                self.imb_narrow_run_neg[sym] >= RUN_IMB_TICKS and
                self.imb_wide_run_neg[sym]   >= RUN_IMB_TICKS and
                ask_fall
            ):
                if not (
                    cci is not None and prev_cci is not None and
                    cci < prev_cci and
                    cci < -50
                ):
                    continue
                # ⚡ ADDED: filtro de breakout para SHORT
                last_low = self.last_candle_low.get(sym)
                entry    = float(self.last_best_ask[sym])
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "[DEBUG_process_queue]   → Último low vela previa para", sym,
                      ":", last_low, ", entrada propuesta:", entry)
                if last_low is not None and entry >= last_low:
                    # Si no rompe el mínimo de la vela previa, no entramos
                    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                          "[DEBUG_process_queue]   → No rompe mínimo previo para", sym)
                    continue  # ⚡ ADDED

                # — Compruebo que el par aún exista en atr_values —
                if sym not in self.atr_values:
                    print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                          "[DEBUG_process_queue]   → ATR no disponible para", sym)
                    continue

                atr   = self.atr_values[sym]
                if atr <= 0:
                    continue
                sl    = entry + atr
                tp    = entry - 2 * atr
                print(datetime.now(LOCAL_TZ).strftime('%H:%M:%S'),
                      "– SEÑAL ANTIC. SHORT", sym,
                      "entrada=", entry,
                      "SL=", sl,
                      "TP=", tp)
                asyncio.create_task(place_futures_order_async(self.client, sym, 'short', entry, sl, tp))
                self.last_signal_time[sym]       = now_ts
                self.imb_narrow_run_neg[sym]     = 0
                self.imb_wide_run_neg[sym]       = 0
                self.ask_fell[sym]               = False
                continue

if __name__ == '__main__':
    try:
        asyncio.run(ImbalanceBot(API_KEY, API_SECRET).start())
    except KeyboardInterrupt:
        pass

