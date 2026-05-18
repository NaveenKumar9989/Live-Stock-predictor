import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


def fetch_data(ticker, period='1y', interval='1d'):
    # Ensure only the first ticker is used if user typed multiple
    ticker = str(ticker).replace(',', ' ').split()[0].strip()
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
        
    # Safeguard against duplicate columns if yfinance returns multiple
    if not df.empty and isinstance(df.get('Close'), pd.DataFrame):
        df = df.loc[:, ~df.columns.duplicated()]
        
    df = df.dropna()
    return df


def prepare_features(df, lookback=20):
    df2 = df.copy()
    for i in range(1, lookback + 1):
        df2[f'lag_{i}'] = df2['Close'].shift(i)
    df2 = df2.dropna()
    feature_cols = [f'lag_{i}' for i in range(1, lookback + 1)]
    X = df2[feature_cols].values
    y = df2['Close'].values
    return X, y, df2


def train_lstm_model(df, lookback=20, epochs=10, batch_size=16, callbacks=None):
    series = df['Close'].values.reshape(-1, 1)
    if len(series) <= lookback:
        raise ValueError('Not enough data for LSTM with given lookback')

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])

    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential()
    model.add(LSTM(64, input_shape=(lookback, 1), return_sequences=False))
    model.add(Dropout(0.1))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')

    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0, callbacks=callbacks)
    return {"lstm_model": model, "scaler": scaler, "lookback": lookback}


def train_model(df, lookback=20, model_type='auto', epochs=10, rf_estimators=50, callbacks=None):
    """Train a model. model_type: 'auto'|'lstm'|'rf'|'linear'. """
    if model_type == 'lstm' or (model_type == 'auto' and TF_AVAILABLE):
        try:
            return train_lstm_model(df, lookback=lookback, epochs=epochs, callbacks=callbacks)
        except Exception:
            # fallback to classical model
            pass

    X, y, df_feat = prepare_features(df, lookback)
    if len(X) == 0:
        raise ValueError("Not enough data to train the model. Try a smaller lookback or a longer history period, or check if the Ticker is valid.")
    elif len(X) < 10:
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=rf_estimators, random_state=42)
    model.fit(X, y)
    return {"model": model, "df_features": df_feat, "lookback": lookback}


def predict_next(model_obj, df, lookback=20):
    # LSTM path
    if model_obj is None:
        return float(df['Close'].iloc[-1])

    if 'lstm_model' in model_obj:
        lstm = model_obj['lstm_model']
        scaler = model_obj['scaler']
        lb = model_obj.get('lookback', lookback)
        series = df['Close'].values.reshape(-1, 1)
        if len(series) < lb:
            return float(series[-1, 0])
        last_seq = series[-lb:]
        last_scaled = scaler.transform(last_seq)
        X_pred = last_scaled.reshape(1, lb, 1)
        pred_scaled = lstm.predict(X_pred, verbose=0)
        pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]
        return float(pred)

    # classical model path
    model = model_obj.get("model")
    df_feat = model_obj.get("df_features")
    lb = model_obj.get("lookback", lookback)
    if df_feat is None or len(df_feat) == 0:
        return float(df['Close'].iloc[-1])

    last_row = df_feat.iloc[-1]
    feature_cols = [f'lag_{i}' for i in range(1, lb + 1)]
    X_pred = last_row[feature_cols].values.reshape(1, -1)
    pred = model.predict(X_pred)[0]
    return float(pred)
