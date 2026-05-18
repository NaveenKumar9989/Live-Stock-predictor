import os
import sys
import time
import json

try:
    import websocket
except Exception:
    print('websocket-client not installed')
    sys.exit(1)

def on_message(ws, message):
    print('MSG:', message)

def on_error(ws, error):
    print('ERR:', error)

def on_close(ws, code, reason):
    print('CLOSED', code, reason)

def on_open(ws, symbol):
    def run():
        sub = {"type": "subscribe", "symbol": symbol}
        ws.send(json.dumps(sub))
        print('Subscribed to', symbol)
    run()

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print('Usage: ws_test.py SYMBOL DURATION_SECONDS')
        sys.exit(1)

    symbol = sys.argv[1]
    duration = int(sys.argv[2])
    api_key = os.environ.get('FINNHUB_API_KEY')
    if not api_key:
        print('FINNHUB_API_KEY not set in environment')
        sys.exit(1)

    url = f"wss://ws.finnhub.io?token={api_key}"
    ws = websocket.WebSocketApp(url, on_message=on_message, on_error=on_error, on_close=on_close, on_open=lambda ws: on_open(ws, symbol))

    # run in a thread-like blocking manner with timeout
    import threading
    t = threading.Thread(target=ws.run_forever, daemon=True)
    t.start()
    start = time.time()
    try:
        while time.time() - start < duration:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    try:
        ws.close()
    except Exception:
        pass
    print('Finished')
