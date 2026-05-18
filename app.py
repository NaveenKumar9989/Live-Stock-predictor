import time
import pandas as pd
import streamlit as st
from model import fetch_data, train_model, predict_next


st.set_page_config(page_title="Live Stock Predictor", layout="wide")

st.title("Live Stock Prediction (Streamlit)")

# session-state for training logs/status
if 'train_logs' not in st.session_state:
    st.session_state['train_logs'] = []
if 'training' not in st.session_state:
    st.session_state['training'] = False

col1, col2 = st.columns([2, 1])

with col1:
    ticker = st.text_input("Ticker", value="AAPL")
    period = st.selectbox("History period", ["1mo", "3mo", "6mo", "1y", "2y"], index=3)
    interval = st.selectbox("Interval", ["1d", "1h", "30m"], index=0)
    model_type = st.selectbox("Model", ["auto", "lstm", "rf", "linear"], index=0)
    # simple live mode: enter ticker and enable live prediction
    live_mode = st.checkbox("Start Live Prediction (polling)", value=False)
    live_interval = st.number_input("Live poll interval (seconds)", min_value=1, value=10)
    # WebSocket realtime feed (Finnhub)
    st.markdown("**Realtime WebSocket feed (optional)**")
    ws_provider = st.selectbox("WS Provider", ["None", "Finnhub"], index=0)
    ws_api_key = st.text_input("WS API Key (for provider)", value="")
    ws_connect = st.button("Connect WS")
    ws_disconnect = st.button("Disconnect WS")

with col2:
    lookback = st.slider("Lookback window (days)", min_value=5, max_value=60, value=20)
    epochs = st.number_input("LSTM epochs (if used)", min_value=1, max_value=200, value=10)
    retrain_minutes = st.number_input("Retrain every (minutes, 0=only on change)", min_value=0, value=10)
    refresh_seconds = st.number_input("Auto-refresh (seconds, 0=off)", min_value=0, value=10)
    rf_estimators = st.number_input("RF n_estimators", min_value=10, max_value=1000, value=50)
    use_early_stopping = st.checkbox("Use EarlyStopping (LSTM)", value=True)
    show_progress = st.checkbox("Show training progress", value=True)

st.markdown("---")

placeholder_chart = st.empty()
placeholder_metrics = st.empty()
live_table = st.empty()

# persist live predictions
if 'live_predictions' not in st.session_state:
    st.session_state['live_predictions'] = []
if 'last_data_ts' not in st.session_state:
    st.session_state['last_data_ts'] = None
if 'ws_thread' not in st.session_state:
    st.session_state['ws_thread'] = None
if 'ws_running' not in st.session_state:
    st.session_state['ws_running'] = False

def ensure_model_and_data(ticker_symbol, period, interval, lookback, model_type, epochs, retrain_minutes):
    now = time.time()
    meta = st.session_state.get('model_meta')
    model_obj = st.session_state.get('model_obj')

    needs_retrain = False
    if model_obj is None or meta is None:
        needs_retrain = True
    else:
        if meta.get('ticker') != ticker_symbol or meta.get('period') != period or meta.get('interval') != interval or meta.get('lookback') != lookback or meta.get('model_type') != model_type:
            needs_retrain = True
        elif retrain_minutes > 0 and (now - float(st.session_state.get('last_trained', 0)) > retrain_minutes * 60):
            needs_retrain = True

    # always fetch latest data for prediction
    df = fetch_data(ticker_symbol, period=period, interval=interval)

    if needs_retrain:
        # train (may be LSTM or fallback) — record logs and status
        st.session_state['training'] = True
        start = time.time()
        st.session_state['train_logs'].append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - Started training ({model_type}) for {ticker_symbol}")

        # prepare callbacks for LSTM training progress & early stopping
        callbacks = []
        if model_type in ('lstm', 'auto'):
            try:
                import tensorflow as tf
                callbacks_tf = []
                if use_early_stopping:
                    callbacks_tf.append(tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3))

                if show_progress:
                    # progress callback updates session_state keys
                    class StreamlitProgressCallback(tf.keras.callbacks.Callback):
                        def on_epoch_end(self, epoch, logs=None):
                            msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - epoch {epoch+1}: loss={logs.get('loss'):.6f}"
                            st.session_state['train_logs'].append(msg)
                            # store last epoch index for sidebar
                            st.session_state['train_progress'] = epoch + 1

                    callbacks_tf.append(StreamlitProgressCallback())

                callbacks = callbacks_tf
            except Exception:
                callbacks = None

        model_obj = train_model(df, lookback=lookback, model_type=model_type, epochs=int(epochs), rf_estimators=int(rf_estimators), callbacks=callbacks)
        duration = time.time() - start
        st.session_state['train_logs'].append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - Finished training in {duration:.1f}s")
        st.session_state['training'] = False

        st.session_state['model_obj'] = model_obj
        st.session_state['last_trained'] = now
        st.session_state['model_meta'] = {
            'ticker': ticker_symbol,
            'period': period,
            'interval': interval,
            'lookback': lookback,
            'model_type': model_type,
            'rf_estimators': int(rf_estimators),
            'epochs': int(epochs),
            'use_early_stopping': bool(use_early_stopping),
        }

    return df, model_obj


df, model = ensure_model_and_data(ticker, period, interval, lookback, model_type, epochs, retrain_minutes)

def render(df_local, pred):
    with placeholder_metrics.container():
        st.metric("Latest Close", f"${df_local['Close'].iloc[-1]:.2f}")
        st.metric("Predicted Next Close", f"${pred:.2f}")

    chart_df = df_local[['Close']].copy()
    chart_df['Predicted'] = None
    # show predicted as a single marker
    chart_df.iloc[-1, chart_df.columns.get_loc('Predicted')] = float(pred)
    with placeholder_chart.container():
        st.line_chart(chart_df)

poll_interval = live_interval if live_mode else refresh_seconds
if poll_interval > 0:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=poll_interval * 1000, limit=None, key="autorefresh")
    except Exception:
        st.info("Install `streamlit-autorefresh` for automatic polling; use Manual Refresh otherwise.")

if st.button("Manual Refresh"):
    # force retrain on manual refresh (with logs)
    df = fetch_data(ticker, period=period, interval=interval)
    st.session_state['training'] = True
    st.session_state['train_logs'].append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - Manual retrain requested")
    start = time.time()
    # prepare callbacks for manual retrain as well
    callbacks = None
    if model_type in ('lstm', 'auto'):
        try:
            import tensorflow as tf
            callbacks = []
            if use_early_stopping:
                callbacks.append(tf.keras.callbacks.EarlyStopping(monitor='loss', patience=3))
            if show_progress:
                class StreamlitProgressCallback(tf.keras.callbacks.Callback):
                    def on_epoch_end(self, epoch, logs=None):
                        msg = f"{time.strftime('%Y-%m-%d %H:%M:%S')} - epoch {epoch+1}: loss={logs.get('loss'):.6f}"
                        st.session_state['train_logs'].append(msg)
                        st.session_state['train_progress'] = epoch + 1

                callbacks.append(StreamlitProgressCallback())
        except Exception:
            callbacks = None

    model = train_model(df, lookback=lookback, model_type=model_type, epochs=int(epochs), rf_estimators=int(rf_estimators), callbacks=callbacks)
    duration = time.time() - start
    st.session_state['train_logs'].append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - Manual retrain finished in {duration:.1f}s")
    st.session_state['training'] = False

pred = predict_next(model, df, lookback)
render(df, pred)

# Live prediction append: when new data row appears, append actual+pred to session history
try:
    last_ts = str(df.index[-1])
except Exception:
    last_ts = None

if live_mode and last_ts is not None:
    if last_ts != st.session_state.get('last_data_ts'):
        # new data available, compute prediction and append
        pred_live = predict_next(model, df, lookback)
        actual = float(df['Close'].iloc[-1])
        st.session_state['live_predictions'].append({'ts': last_ts, 'actual': actual, 'pred': float(pred_live)})
        st.session_state['last_data_ts'] = last_ts

    # render live table and chart
    lp = pd.DataFrame(st.session_state['live_predictions'])
    if not lp.empty:
        lp['ts'] = pd.to_datetime(lp['ts'])
        lp = lp.set_index('ts')
        live_table.write("### Live History")
        live_table.dataframe(lp.tail(200))
        # show line chart of actual vs pred
        live_chart_df = lp.rename(columns={'actual': 'Actual', 'pred': 'Predicted'})
        try:
            st.line_chart(live_chart_df)
        except Exception:
            pass

# WebSocket realtime integration (Finnhub)
def _start_finnhub_ws(symbol, api_key):
    try:
        import websocket
        import json
    except Exception:
        st.session_state['train_logs'].append("websocket-client not available; install websocket-client")
        return

    url = f"wss://ws.finnhub.io?token={api_key}"

    def on_message(ws, message):
        try:
            data = json.loads(message)
            if data.get('type') == 'trade' and 'data' in data:
                for tr in data['data']:
                    if tr.get('s') == symbol:
                        price = float(tr.get('p'))
                        ts = pd.to_datetime(tr.get('t'), unit='ms')
                        # append to live predictions and compute pred using current model
                        st.session_state['live_predictions'].append({'ts': str(ts), 'actual': price, 'pred': None})
                        # compute prediction based on latest fetched data if possible
                        try:
                            df_latest = fetch_data(symbol, period=period, interval=interval)
                            model_obj = st.session_state.get('model_obj')
                            if model_obj is not None:
                                p = predict_next(model_obj, df_latest, lookback)
                                st.session_state['live_predictions'][-1]['pred'] = float(p)
                        except Exception:
                            pass
        except Exception:
            pass

    def on_open(ws):
        # subscribe
        try:
            ws.send(json.dumps({"type": "subscribe", "symbol": symbol}))
            st.session_state['train_logs'].append(f"Subscribed to {symbol} via Finnhub WS")
        except Exception:
            pass

    def on_error(ws, error):
        st.session_state['train_logs'].append(f"WS error: {error}")

    def on_close(ws, close_status_code, close_msg):
        st.session_state['train_logs'].append(f"WS closed: {close_status_code} {close_msg}")
        st.session_state['ws_running'] = False

    def run():
        st.session_state['ws_running'] = True
        ws = websocket.WebSocketApp(url, on_message=on_message, on_open=on_open, on_error=on_error, on_close=on_close)
        ws.run_forever()

    import threading
    t = threading.Thread(target=run, daemon=True)
    t.start()
    st.session_state['ws_thread'] = t

def _stop_ws():
    # no direct stop via websocket-client without storing app; set running flag and let it close externally
    st.session_state['ws_running'] = False
    st.session_state['train_logs'].append('Requested WS stop (thread will exit when connection closes)')

if ws_provider == 'Finnhub' and ws_api_key:
    if ws_connect:
        if not st.session_state.get('ws_running'):
            _start_finnhub_ws(ticker, ws_api_key)
    if ws_disconnect:
        if st.session_state.get('ws_running'):
            _stop_ws()

if ws_provider == 'Finnhub' and st.session_state.get('ws_running'):
    # render WS-updated live table if available
    lp2 = pd.DataFrame(st.session_state['live_predictions'])
    if not lp2.empty:
        lp2['ts'] = pd.to_datetime(lp2['ts'])
        lp2 = lp2.set_index('ts')
        st.write("### Realtime WS Feed")
        st.dataframe(lp2.tail(200))

st.markdown("---")
st.caption("This demo fits a simple model on recent history. For true low-latency streaming, plug in a dedicated realtime provider/API.")

# Sidebar: show training status and logs
with st.sidebar:
    st.header("Training Status")
    if st.session_state.get('training'):
        st.info("Training in progress...")
    else:
        st.success("Idle")
    # show active model parameters
    st.subheader("Active Model")
    meta = st.session_state.get('model_meta')
    if meta:
        st.write(f"Model: {meta.get('model_type')}")
        st.write(f"Lookback: {meta.get('lookback')}")
        st.write(f"Epochs: {meta.get('epochs', 'N/A')}")
        st.write(f"RF estimators: {meta.get('rf_estimators', 'N/A')}")
        st.write(f"Last trained: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.session_state.get('last_trained', 0)))}")
    else:
        st.write("No model trained yet.")

    # progress bar
    if show_progress:
        prog = st.session_state.get('train_progress', 0)
        # if epochs known, normalize
        epochs_meta = meta.get('epochs') if meta else None
        if epochs_meta and epochs_meta > 0:
            pct = min(1.0, prog / float(epochs_meta))
            bar = st.progress(int(pct * 100))
        else:
            bar = st.progress(0)

    with st.expander("Training Logs"):
        logs = st.session_state.get('train_logs', [])
        if not logs:
            st.write("No logs yet.")
        else:
            for msg in logs[-200:]:
                st.write(msg)

    if st.button("Clear logs"):
        st.session_state['train_logs'] = []
        st.session_state['train_progress'] = 0
