import yfinance as yf
import pandas as pd
df = yf.download("AAPL", period="1mo", interval="1d", progress=False)
print("Original Columns:", df.columns)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.droplevel(1)
print("New Columns:", df.columns)
print("Type of df['Close']:", type(df['Close']))
if isinstance(df['Close'], pd.DataFrame):
    print("df['Close'] columns:", df['Close'].columns)
