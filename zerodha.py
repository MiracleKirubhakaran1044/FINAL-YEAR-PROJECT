_session = {"api_key": None, "api_secret": None, "access_token": None, "kite": None}

def _get_kite_class():
    try:
        from kiteconnect import KiteConnect
        return KiteConnect
    except Exception as e:
        raise Exception(f"KiteConnect could not be loaded: {e}")

def init_kite(api_key, api_secret):
    KiteConnect = _get_kite_class()
    _session["api_key"] = api_key
    _session["api_secret"] = api_secret
    _session["kite"] = KiteConnect(api_key=api_key)
    return _session["kite"].login_url()

def generate_token(request_token):
    kite = _session["kite"]
    if not kite:
        raise Exception("Kite not initialized.")
    data = kite.generate_session(request_token, api_secret=_session["api_secret"])
    _session["access_token"] = data["access_token"]
    kite.set_access_token(_session["access_token"])
    return _session["access_token"]

def is_connected():
    return _session["access_token"] is not None and _session["kite"] is not None

def get_profile():
    if not is_connected():
        raise Exception("Not connected.")
    return _session["kite"].profile()

def get_ltp_via_yfinance(ticker):
    """Fetch last price using yfinance (free, no Kite subscription needed)."""
    import yfinance as yf
    symbol = ticker + ".NS"
    data = yf.Ticker(symbol).history(period="1d")
    if data.empty:
        raise Exception(f"Could not get price for {ticker} from yfinance.")
    return float(data["Close"].iloc[-1])

def place_order(ticker, quantity, order_type="BUY"):
    if not is_connected():
        raise Exception("Not connected to Zerodha.")
    kite = _session["kite"]
    clean_ticker = ticker.replace(".NS", "").replace(".BO", "").upper()
    transaction = kite.TRANSACTION_TYPE_BUY if order_type == "BUY" else kite.TRANSACTION_TYPE_SELL

    # Get price via yfinance (free)
    try:
        ltp = get_ltp_via_yfinance(clean_ticker)
        # Add 2% buffer to ensure limit order fills
        limit_price = round(ltp * 1.02, 1)
    except Exception as e:
        raise Exception(f"Could not get price for {clean_ticker}: {e}")

    order_id = kite.place_order(
        variety=kite.VARIETY_AMO,          # After Market Order — works 24/7
        exchange=kite.EXCHANGE_NSE,
        tradingsymbol=clean_ticker,
        transaction_type=transaction,
        quantity=quantity,
        product=kite.PRODUCT_CNC,
        order_type=kite.ORDER_TYPE_LIMIT,
        price=limit_price
    )
    return {
        "success": True,
        "order_id": order_id,
        "ticker": clean_ticker,
        "quantity": quantity,
        "type": order_type,
        "limit_price": limit_price
    }

def disconnect():
    _session["api_key"] = None
    _session["api_secret"] = None
    _session["access_token"] = None
    _session["kite"] = None