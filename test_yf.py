import yfinance as yf
df = yf.download("AAPL", period="1mo", interval="1d", progress=False)
print("Columns:", df.columns)
print("Type of df['Close']:", type(df['Close']))
print("Type of df['Close'].iloc[-1]:", type(df['Close'].iloc[-1]))
