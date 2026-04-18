import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
import tensorflow as tf
from tensorflow.keras import layers, models
import yfinance as yf
import warnings
import base64
import io
import json
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from broker import zerodha

warnings.filterwarnings("ignore")
np.random.seed(42)
tf.random.set_seed(42)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html") as f:
        return f.read()


def fetch_stock_data(ticker, period="2y"):
    stock = yf.Ticker(ticker)
    try:
        df = stock.history(period=period)
    except:
        return pd.DataFrame(), {}
    if df is None or df.empty:
        return pd.DataFrame(), {}
    info = stock.info or {}
    fundamentals = {
        "pe_ratio": info.get("trailingPE", 15),
        "roe": info.get("returnOnEquity", 0.15) * 100 if info.get("returnOnEquity") else 15,
        "debt_to_equity": info.get("debtToEquity", 50),
        "current_ratio": info.get("currentRatio", 1.5),
        "profit_margin": info.get("profitMargins", 0.1) * 100 if info.get("profitMargins") else 10
    }
    return df, fundamentals


def calculate_rsi(df, period=14):
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))


def calculate_ema(df, period=20):
    return df["Close"].ewm(span=period, adjust=False).mean()


def prepare_lstm_features(df, seq_len=30):
    df = df.copy()
    df["RSI"] = calculate_rsi(df)
    df["EMA"] = calculate_ema(df)
    df["RET"] = df["Close"].pct_change()
    df.dropna(inplace=True)
    features = df[["RSI", "RET", "EMA"]].values
    scaler = MinMaxScaler()
    features = scaler.fit_transform(features)
    X, y = [], []
    for i in range(seq_len, len(df) - 5):
        X.append(features[i - seq_len:i])
        future_ret = (df["Close"].iloc[i + 5] - df["Close"].iloc[i]) / df["Close"].iloc[i]
        y.append(1 if future_ret > 0.01 else 0)
    return np.array(X), np.array(y), df


def create_chart_image(df, idx, lookback=60):
    price = df["Close"].iloc[idx-lookback:idx].values
    volume = df["Volume"].iloc[idx-lookback:idx].values
    price = (price - price.min()) / (price.max() - price.min() + 1e-8)
    volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
    img = np.zeros((32, 32, 1))
    for i, (p, v) in enumerate(zip(price, volume)):
        x = int(i * 32 / lookback)
        y = int(p * 28) + 2
        if x < 32 and y < 32:
            img[31-y, x, 0] = 1
            img[31:31-int(v*10):-1, x, 0] = 0.5
    return img


def prepare_cnn_features(df, lookback=60):
    return np.array([create_chart_image(df, i, lookback) for i in range(lookback, len(df) - 5)])


def prepare_mlp_features(f):
    return np.array([
        min(f["pe_ratio"] / 50, 1),
        f["roe"] / 100,
        1 - min(f["debt_to_equity"] / 200, 1),
        min(f["current_ratio"] / 3, 1),
        f["profit_margin"] / 100
    ])


def build_lstm():
    m = models.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(30, 3)),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(1, activation="sigmoid")
    ])
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return m


def build_cnn():
    m = models.Sequential([
        layers.Conv2D(32, (3,3), activation="relu", input_shape=(32,32,1)),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3,3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return m


def build_meta():
    m = models.Sequential([
        layers.Dense(16, activation="relu", input_shape=(3,)),
        layers.Dense(1, activation="sigmoid")
    ])
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return m


def decision_from_score(score):
    if score >= 0.7:
        return "BUY"
    elif score >= 0.4:
        return "WATCHLIST"
    else:
        return "AVOID"


def generate_price_chart(dfp, ticker):
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    prices = dfp["Close"].iloc[-200:]
    ax.plot(prices.values, color="#00d4ff", linewidth=1.5)
    ax.fill_between(range(len(prices)), prices.values, alpha=0.15, color="#00d4ff")
    ax.set_title(f"{ticker} — Last 200 Days", color="#e0e0e0", fontsize=13)
    ax.tick_params(colors="#888")
    ax.spines[:].set_color("#333")
    ax.grid(True, color="#1e2530", linewidth=0.5)
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=120, facecolor="#0d1117")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


@app.get("/predict/{ticker}")
async def predict(ticker: str):
    try:
        df, fundamentals = fetch_stock_data(ticker.upper())
        if df.empty:
            return JSONResponse({"error": f"No data found for ticker '{ticker}'"}, status_code=404)

        X_lstm, y, dfp = prepare_lstm_features(df)
        X_cnn = prepare_cnn_features(dfp)
        m = min(len(X_lstm), len(X_cnn))
        X_lstm, X_cnn, y = X_lstm[:m], X_cnn[:m], y[:m]
        split = int(0.8 * m)

        lstm = build_lstm()
        cnn = build_cnn()
        lstm.fit(X_lstm[:split], y[:split], epochs=10, batch_size=32, verbose=0)
        cnn.fit(X_cnn[:split], y[:split], epochs=10, batch_size=32, verbose=0)

        lp = lstm.predict(X_lstm[split:], verbose=0)
        cp = cnn.predict(X_cnn[split:], verbose=0)

        f_score = prepare_mlp_features(fundamentals).mean()
        fp = np.full((len(lp), 1), f_score)

        meta = build_meta()
        Xm = np.hstack([lp * 1.1, cp * 1.15, fp])
        meta.fit(Xm, y[split:], epochs=15, batch_size=16, verbose=0)
        meta_pred = meta.predict(Xm, verbose=0)

        final_score = float(meta_pred[-1])
        decision = decision_from_score(final_score)

        acc = round(accuracy_score(y[split:], meta_pred > 0.52) * 100, 2)
        prec = round(precision_score(y[split:], meta_pred > 0.52, zero_division=0) * 100, 2)
        rec = round(recall_score(y[split:], meta_pred > 0.52, zero_division=0) * 100, 2)

        chart_b64 = generate_price_chart(dfp, ticker.upper())

        return {
            "ticker": ticker.upper(),
            "final_score": round(final_score, 4),
            "decision": decision,
            "model_scores": {
                "lstm": round(float(lp[-1][0]), 4),
                "cnn": round(float(cp[-1][0]), 4),
                "fundamental": round(float(f_score), 4),
                "meta": round(final_score, 4)
            },
            "metrics": {
                "accuracy": acc,
                "precision": prec,
                "recall": rec
            },
            "chart": chart_b64
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── BROKER MODELS ──────────────────────────────────────────────
class ConnectRequest(BaseModel):
    api_key: str
    api_secret: str

class OrderRequest(BaseModel):
    ticker: str
    quantity: int


# ── BROKER ROUTES ───────────────────────────────────────────────

@app.post("/broker/connect")
async def broker_connect(req: ConnectRequest):
    """Initialize Zerodha and return login URL."""
    try:
        login_url = zerodha.init_kite(req.api_key.strip(), req.api_secret.strip())
        return {"login_url": login_url}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/broker/callback")
async def broker_callback(request: Request):
    """Zerodha redirects here after login with request_token."""
    request_token = request.query_params.get("request_token")
    status = request.query_params.get("status", "")

    if status != "success" or not request_token:
        return HTMLResponse("""
        <html><body style='background:#070b10;color:#ff3b5c;font-family:monospace;
        display:flex;align-items:center;justify-content:center;height:100vh;margin:0;'>
        <div style='text-align:center'>
          <h2>❌ Login Failed</h2>
          <p>Please close this tab and try again.</p>
        </div></body></html>
        """)

    try:
        zerodha.generate_token(request_token)
        return HTMLResponse("""
        <html><body style='background:#070b10;color:#00ff88;font-family:monospace;
        display:flex;align-items:center;justify-content:center;height:100vh;margin:0;'>
        <div style='text-align:center'>
          <h2>✅ Connected to Zerodha!</h2>
          <p>You can close this tab and return to iX Learners.</p>
          <script>
            setTimeout(() => {
              window.opener && window.opener.postMessage('zerodha_connected', '*');
              window.close();
            }, 1500);
          </script>
        </div></body></html>
        """)
    except Exception as e:
        return HTMLResponse(f"""
        <html><body style='background:#070b10;color:#ff3b5c;font-family:monospace;
        display:flex;align-items:center;justify-content:center;height:100vh;margin:0;'>
        <div style='text-align:center'>
          <h2>❌ Token Error</h2><p>{str(e)}</p>
        </div></body></html>
        """)


@app.get("/broker/status")
async def broker_status():
    """Check if Zerodha is connected."""
    if zerodha.is_connected():
        try:
            profile = zerodha.get_profile()
            return {"connected": True, "name": profile.get("user_name", "Trader")}
        except:
            return {"connected": False}
    return {"connected": False}


@app.post("/broker/order")
async def place_order(req: OrderRequest):
    """Place a BUY market order."""
    try:
        result = zerodha.place_order(req.ticker, req.quantity, "BUY")
        return result
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/broker/disconnect")
async def broker_disconnect():
    zerodha.disconnect()
    return {"success": True}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)