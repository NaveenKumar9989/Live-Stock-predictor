# Live Stock Prediction (Streamlit)

Simple demo that fetches recent stock data with `yfinance`, trains a lightweight model, and shows live predictions in a Streamlit UI.

Quick start

1. Create and activate a virtual environment (recommended).

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the app:

```
streamlit run app.py
```

Notes
- This demo uses polling of `yfinance` for convenience — not a production realtime feed.
- For lower-latency or streaming data use a market data provider (IEX, Polygon, Alpaca, or WebSocket feed) and swap `fetch_data` accordingly.

LSTM model
- The project now includes an optional LSTM-based model for improved short-term predictions. TensorFlow is required to use the LSTM path; if TensorFlow is not available the app falls back to a RandomForest or LinearRegression model.
- Training epochs and lookback are configurable in `model.train_model`.

Installation notes
- Installing `tensorflow` may require extra system dependencies and can be large; if you prefer to avoid TensorFlow, remove it from `requirements.txt` and the app will use the classical model.

Docker
------
Build and run the app in Docker (useful for reproducible environments):

```
docker build -t stock-predictor .
docker run -p 8501:8501 stock-predictor
```

The container exposes Streamlit on port `8501`.

UI: Training status
--------------------
The app sidebar now shows training status and a compact training log. Training is recorded when the model retrains (periodic or manual) so you can track start/finish times and durations.

Realtime WebSocket feed
-----------------------
The app can optionally connect to a WebSocket market data provider (Finnhub) to receive realtime trade updates. To use:

1. Sign up at https://finnhub.io and obtain a free API key.
2. In the app select `Finnhub` under "WS Provider" and paste your API key.
3. Click `Connect WS` to subscribe to the current ticker; incoming trades will be appended to the Live History and shown in a small realtime table.

Notes:
- WebSocket requires `websocket-client` (included in `requirements.txt`).
- The WS implementation runs in a background thread and appends trades to the in-memory live history. It does not persist to disk.
- If you prefer a different provider (Alpaca, Polygon), I can add support — these typically require their own auth and subscribe formats.
