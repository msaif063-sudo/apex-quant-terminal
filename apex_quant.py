import os
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))

# Top-6 High-Liquidity Institutional Pairs (Removed noisy meme/high-beta traps)
PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "TRX-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

# Real-World CoinDCX Futures Cost & Leverage Model
LEVERAGE = 5
FEE_RATE = 0.0004
TDS_RATE = 0.0
SLIPPAGE_RATE = 0.0001


def get_usd_inr():
    try:
        fx = yf.download("USDINR=X", period="2d", interval="1h", progress=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.get_level_values(0)
        if not fx.empty:
            return float(fx["Close"].squeeze().iloc[-1])
    except Exception:
        pass
    return 92.95


def get_realtime_prices_usd():
    price_map = {}
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT", "TRXUSDT"]
    try:
        url = "https://api.binance.com/api/v3/ticker/price?symbols=" + urllib.request.quote(json.dumps(symbols, separators=(",", ":")))
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            arr = json.loads(resp.read().decode("utf-8"))
            for item in arr:
                s = item.get("symbol", "").replace("USDT", "")
                p = float(item.get("price", 0))
                if s and p > 0:
                    price_map[s] = p
    except Exception:
        pass
    return price_map


def get_global_crypto_news():
    headlines = []
    rss_urls = [
        ("CoinTelegraph", "https://cointelegraph.com/rss"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/")
    ]
    for source_name, url in rss_urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                xml_data = resp.read()
                root = ET.fromstring(xml_data)
                for item in root.findall(".//item")[:4]:
                    title_el = item.find("title")
                    link_el = item.find("link")
                    if title_el is not None and title_el.text:
                        title = title_el.text.strip()
                        link = link_el.text.strip() if (link_el is not None and link_el.text) else "#"
                        headlines.append({"source": source_name, "title": title, "link": link})
        except Exception:
            continue
    return headlines[:8]


def load_state():
    now_ist = datetime.now(IST)
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("version") == "v11_0_quantum_pro":
                    return data
        except Exception:
            pass
    if os.path.exists(CSV_FILE):
        try:
            os.remove(CSV_FILE)
        except Exception:
            pass
    return {
        "version": "v11_0_quantum_pro",
        "currency": "INR",
        "capital": 100000.0,
        "peak_equity": 100000.0,
        "positions": {},
        "daily_pnl": 0.0,
        "last_day": now_ist.strftime("%Y-%m-%d"),
        "cooldown": {},
        "wins": 0,
        "total_trades": 0,
        "gross_profit": 0.0,
        "gross_loss": 0.0,
        "total_fees_paid": 0.0,
        "equity_history": [100000.0],
        "loss_streak": 0,
        "global_pause_until": 0
    }


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def clean_df(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def compute_indicators(df, live_price_usd=None):
    close = df["Close"].squeeze().copy()
    high = df["High"].squeeze().copy()
    low = df["Low"].squeeze().copy()
    open_s = df["Open"].squeeze().copy()
    if live_price_usd and live_price_usd > 0:
        close.iloc[-1] = live_price_usd
        high.iloc[-1] = max(float(high.iloc[-1]), live_price_usd)
        low.iloc[-1] = min(float(low.iloc[-1]), live_price_usd)

    vol = df["Volume"].squeeze() if "Volume" in df.columns else pd.Series([1.0] * len(close), index=close.index)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, 1e-9)
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    last_range = float((high.iloc[-1] - low.iloc[-1]))
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else last_range
    spike_ratio = last_range / max(atr_val, 1e-9)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9))
    adx = dx.rolling(14).mean()

    vol_avg = vol.rolling(20).mean().replace(0, 1e-9)
    vol_ratio = float(vol.iloc[-1] / vol_avg.iloc[-1]) if not pd.isna(vol_avg.iloc[-1]) else 1.0
    pct_1h = ((float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2])) * 100 if len(close) >= 2 else 0.0
    ema21_dist_pct = ((float(close.iloc[-1]) - float(ema21.iloc[-1])) / float(ema21.iloc[-1])) * 100

    c0, c1, c2 = float(close.iloc[-1]), float(close.iloc[-2]), float(close.iloc[-3])
    o0 = float(open_s.iloc[-1])
    candle_bull = c0 > o0
    candle_bear = c0 < o0

    if c0 > float(ema21.iloc[-1]) and c1 <= float(ema21.iloc[-2]) and candle_bull:
        pattern = "EMA21 Bullish Reclaim"
    elif c0 < float(ema21.iloc[-1]) and c1 >= float(ema21.iloc[-2]) and candle_bear:
        pattern = "EMA21 Bearish Rejection"
    elif c0 > c1 > c2 and float(macd_hist.iloc[-1]) > float(macd_hist.iloc[-2]) and candle_bull:
        pattern = "Higher-Low Breakout"
    elif c0 < c1 < c2 and float(macd_hist.iloc[-1]) < float(macd_hist.iloc[-2]) and candle_bear:
        pattern = "Lower-High Breakdown"
    else:
        pattern = "EMA Trend Continuation"

    return {
        "price": c0, "ema9": float(ema9.iloc[-1]), "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]), "ema200": float(ema200.iloc[-1]),
        "rsi": float(rsi.iloc[-1]), "atr": atr_val,
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": float(macd_hist.iloc[-1]), "vol_ratio": vol_ratio,
        "spike_ratio": spike_ratio, "pct_change": pct_1h,
        "ema21_dist_pct": ema21_dist_pct, "pattern": pattern,
        "candle_bull": candle_bull, "candle_bear": candle_bear
    }


class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confluence score 0 to 100")
    news_impact: str = Field(description="Max 6 words news summary")
    chart_reason: str = Field(description="Max 8 words exact chart pattern trigger")


def get_ai_verdict(pair, m15, h1, h4, global_news, btc_regime):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "HOLD", 0, "No API Key", "Missing Gemini Key"
    news_txt = " | ".join([f"[{n['source']}] {n['title']}" for n in global_news[:5]]) if global_news else "Neutral market headlines"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Saif's v11.0 Quantum Institutional Desk for {pair} (5x Isolated, 0.04% Fee, Zero TDS):\n"
            f"BTC Regime: {btc_regime} | Pattern: {m15['pattern']}\n"
            f"4H Macro: Price={h4['price']:.4f}, EMA50={h4['ema50']:.4f}, RSI={h4['rsi']:.1f}\n"
            f"1H Trend: Price={h1['price']:.4f}, EMA21={h1['ema21']:.4f}, ADX={h1['adx']:.1f}, MACD={h1['macd_hist']:.4f}\n"
            f"15m Trigger: Price={m15['price']:.4f}, EMA21={m15['ema21']:.4f}, Dist={m15['ema21_dist_pct']:.2f}%, RSI={m15['rsi']:.1f}, Vol={m15['vol_ratio']:.2f}x\n"
            f"News: {news_txt}\n"
            "STRICT 85% WIN-RATE RULES:\n"
            "- BUY only if 4H & 1H & 15m all bullish, green candle close, ADX>=25, MACD>0, RSI 44-58, pullback near EMA21.\n"
            "- SELL only if 4H & 1H & 15m all bearish, red candle close, ADX>=25, MACD<0, RSI 42-56, rejection near EMA21.\n"
            "- Score >= 84 ONLY for textbook institutional A+ setups. Otherwise HOLD."
        )
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.05,
            ),
        )
        data = json.loads(res.text)
        return (
            data.get("action", "HOLD").upper(),
            int(data.get("confidence", 0)),
            data.get("news_impact", "Neutral news flow"),
            data.get("chart_reason", m15["pattern"])
        )
    except Exception as e:
        return "HOLD", 0, "Feed sync", f"Standby ({str(e)[:18]})"


def log_trade(row):
    df = pd.DataFrame([row])
    header = not os.path.exists(CSV_FILE)
    df.to_csv(CSV_FILE, mode="a", header=header, index=False)


def fmt_inr(val):
    return f"₹{val:,.2f}"


def build_sparkline(vals):
    if len(vals) < 2:
        vals = [vals[0], vals[0]]
    mn, mx = min(vals), max(vals)
    rng = (mx - mn) if mx != mn else 1.0
    pts = []
    for i, v in enumerate(vals[-40:]):
        x = (i / max(len(vals[-40:]) - 1, 1)) * 300
        y = 44 - ((v - mn) / rng) * 38
        pts.append(f"{x:.1f},{y:.1f}")
    col = "#00ff9d" if vals[-1] >= vals[0] else "#ff4d6d"
    return f'<svg viewBox="0 0 300 48" style="width:100%;height:48px"><polyline fill="none" stroke="{col}" stroke-width="2.5" points="{" ".join(pts)}"/></svg>'


def main():
    usd_inr = get_usd_inr()
    global_news = get_global_crypto_news()
    state = load_state()

    hist_cache = {}
    for pair in PAIRS:
        try:
            df15 = clean_df(yf.download(pair, period="5d", interval="15m", progress=False))
            df1h = clean_df(yf.download(pair, period="1mo", interval="1h", progress=False))
            df4h = clean_df(yf.download(pair, period="3mo", interval="1h", progress=False))
            if not df15.empty and not df1h.empty:
                df4h_res = df4h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
                hist_cache[pair] = (df15, df1h, df4h_res)
        except Exception:
            continue

    ai_cooldown_ts = {}
    cached_ai = {}

    for cycle in range(6):
        now_ist = datetime.now(IST)
        now_ts = time.time()
        live_usd_spots = get_realtime_prices_usd()

        today = now_ist.strftime("%Y-%m-%d")
        if state.get("last_day") != today:
            state["daily_pnl"] = 0.0
            state["last_day"] = today
            state["loss_streak"] = 0

        market_cards = []
        matrix_rows = ""
        active_cards = []
        unrealized_net_inr = 0.0
        total_margin_deployed = 0.0
        btc_dumping = False
        btc_regime = "NORMAL"

        for pair in PAIRS:
            sym = pair.replace("-USD", "")
            label = f"{sym}/INR"
            if pair not in hist_cache:
                continue
            df15, df1h, df4h_res = hist_cache[pair]
            live_usd = live_usd_spots.get(sym)

            m15 = compute_indicators(df15, live_usd)
            h1 = compute_indicators(df1h, live_usd)
            h4 = compute_indicators(df4h_res, live_usd) if len(df4h_res) > 50 else h1

            if pair == "BTC-USD":
                if h1["pct_change"] <= -1.5:
                    btc_dumping = True
                    btc_regime = f"DUMPING ({h1['pct_change']:.2f}%)"
                elif h1["pct_change"] >= 1.5:
                    btc_regime = f"SURGING (+{h1['pct_change']:.2f}%)"

            spot_inr = (live_usd if live_usd else m15["price"]) * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, spot_inr * 0.0022)

            t15 = "BULL" if m15["price"] > m15["ema21"] else "BEAR"
            t1h = "BULL" if h1["price"] > h1["ema21"] else "BEAR"
            t4h = "BULL" if h4["price"] > h4["ema50"] else "BEAR"

            pos = state["positions"].get(pair)
            status_text = "SCANNING"

            if pos:
                side = pos.get("side", "LONG")
                lev = pos.get("leverage", LEVERAGE)
                pos.setdefault("peak", spot_inr)
                pos.setdefault("tp1", False)
                pos.setdefault("tp2", False)
                pos.setdefault("opened_ts", now_ts)
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0

                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "LONG" else spot_inr * (1 + SLIPPAGE_RATE)
                zero_loss_lock = pos["entry"] * (1.0014 if side == "LONG" else 0.9986)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], spot_inr)
                    gross_pnl = (exit_fill - pos["entry"]) * pos["qty"]
                    pct = ((exit_fill - pos["entry"]) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] - (atr_inr * 1.05)
                    if pct >= 0.40:
                        pos["sl"] = max(pos["sl"], zero_loss_lock, chandelier_sl)
                    hit_sl = spot_inr <= pos["sl"]
                    tp1_p, tp2_p = pos["entry"] * 1.0085, pos["entry"] * 1.017
                else:
                    pos["peak"] = min(pos["peak"], spot_inr)
                    gross_pnl = (pos["entry"] - exit_fill) * pos["qty"]
                    pct = ((pos["entry"] - exit_fill) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] + (atr_inr * 1.05)
                    if pct >= 0.40:
                        pos["sl"] = min(pos["sl"], zero_loss_lock, chandelier_sl)
                    hit_sl = spot_inr >= pos["sl"]
                    tp1_p, tp2_p = pos["entry"] * 0.9915, pos["entry"] * 0.983

                pos_notional = pos["entry"] * pos["qty"]
                margin_used = pos_notional / lev
                total_margin_deployed += margin_used

                # Exact Rupee Risk at Stop-Loss & Exact Rupee Reward at TP1 / TP2
                sl_diff = (pos["sl"] - pos["entry"]) if side == "LONG" else (pos["entry"] - pos["sl"])
                sl_pnl_inr = (sl_diff * pos["qty"]) - (pos["sl"] * pos["qty"] * FEE_RATE)
                tp1_pnl_inr = (abs(tp1_p - pos["entry"]) * pos["qty"]) - (tp1_p * pos["qty"] * FEE_RATE)
                tp2_pnl_inr = (abs(tp2_p - pos["entry"]) * pos["qty"]) - (tp2_p * pos["qty"] * FEE_RATE)

                exit_val = exit_fill * pos["qty"]
                est_exit_fee = exit_val * FEE_RATE
                net_unrealized = gross_pnl - est_exit_fee
                unrealized_net_inr += net_unrealized
                roe_pct = (net_unrealized / max(margin_used, 1.0)) * 100

                if pct >= 0.85 and not pos["tp1"]:
                    book_qty = pos["qty"] * 0.60
                    fee = (exit_fill * book_qty) * FEE_RATE
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_paid"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["loss_streak"] = 0
                    pos["qty"] -= book_qty
                    pos["sl"] = pos["entry"] * (1.0042 if side == "LONG" else 0.9958)
                    pos["tp1"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M:%S"), "pair": label, "side": f"TP1 BOOKED {side} (+0.85%)", "lev": f"{lev}x", "margin": round(margin_used * 0.6, 2), "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2), "why": "60% profit banked; SL locked at +0.42%"})

                if pct >= 1.70 and not pos["tp2"]:
                    book_qty = pos["qty"] * 0.60
                    fee = (exit_fill * book_qty) * FEE_RATE
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_paid"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["loss_streak"] = 0
                    pos["qty"] -= book_qty
                    pos["sl"] = pos["entry"] * (1.010 if side == "LONG" else 0.990)
                    pos["tp2"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M:%S"), "pair": label, "side": f"TP2 BOOKED {side} (+1.70%)", "lev": f"{lev}x", "margin": round(margin_used * 0.6, 2), "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2), "why": "84% profit banked; runner trailing"})

                stale_exit = (hours_open >= 3.5 and abs(pct) < 0.35)

                if hit_sl or stale_exit:
                    exec_price = pos["sl"] if hit_sl else exit_fill
                    fee = (exec_price * pos["qty"]) * FEE_RATE
                    realized = ((exec_price - pos["entry"]) * pos["qty"] if side == "LONG" else (pos["entry"] - exec_price) * pos["qty"]) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_paid"] += fee
                    state["total_trades"] += 1
                    total_margin_deployed -= margin_used
                    if realized > 0:
                        state["wins"] += 1
                        state["gross_profit"] += realized
                        state["loss_streak"] = 0
                        exit_why = "Zero-Loss Trailing Lock banked profit"
                    else:
                        state["gross_loss"] += abs(realized)
                        state["cooldown"][pair] = now_ts + 5400
                        state["loss_streak"] += 1
                        exit_why = "Tight ATR Stop-Loss protected capital"
                        if state["loss_streak"] >= 2:
                            state["global_pause_until"] = now_ts + 7200
                    exit_tag = "TIME EXIT" if stale_exit and not hit_sl else f"EXIT {side}"
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M:%S"), "pair": label, "side": exit_tag, "lev": f"{lev}x", "margin": round(margin_used, 2), "price": round(exec_price, 2), "fees": round(fee, 2), "pnl": round(realized, 2), "why": exit_why})
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"{side} {lev}x ({roe_pct:+.1f}% ROE)"
                    active_cards.append({
                        "sym": sym, "pair": label, "side": side, "lev": lev,
                        "margin": margin_used, "notional": pos_notional,
                        "entry": pos["entry"], "qty": pos["qty"], "sl": pos["sl"],
                        "tp1": tp1_p, "tp2": tp2_p,
                        "sl_pnl": sl_pnl_inr, "tp1_pnl": tp1_pnl_inr, "tp2_pnl": tp2_pnl_inr,
                        "pnl": net_unrealized, "pct": pct, "roe": roe_pct,
                        "pattern": pos.get("pattern", m15["pattern"]),
                        "chart_reason": pos.get("chart_reason", "EMA Pullback Confirmed"),
                        "news_impact": pos.get("news_impact", "Macro trend aligned")
                    })
            else:
                cd_until = state["cooldown"].get(pair, 0)
                dynamic_breaker = -(state["capital"] * 0.025)
                long_count = sum(1 for p in state["positions"].values() if p.get("side") == "LONG")
                short_count = sum(1 for p in state["positions"].values() if p.get("side") == "SHORT")

                if state["daily_pnl"] <= dynamic_breaker:
                    status_text = "DAILY BREAKER"
                elif now_ts < state["global_pause_until"]:
                    status_text = "STREAK SHIELD 2H"
                elif now_ts < cd_until:
                    status_text = "COOLDOWN 90M"
                elif m15["spike_ratio"] >= 2.8:
                    status_text = "VOLATILITY SPIKE"
                elif h1["adx"] < 25:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                elif m15["rsi"] < 42 or m15["rsi"] > 58:
                    status_text = f"NO CHASE (RSI {m15['rsi']:.0f})"
                elif abs(m15["ema21_dist_pct"]) > 0.75:
                    status_text = "WAIT EMA21 PULLBACK"
                elif m15["vol_ratio"] < 0.70:
                    status_text = f"LOW VOL ({m15['vol_ratio']:.1f}x)"
                else:
                    if now_ts - ai_cooldown_ts.get(pair, 0) >= 60 or pair not in cached_ai:
                        cached_ai[pair] = get_ai_verdict(pair, m15, h1, h4, global_news, btc_regime)
                        ai_cooldown_ts[pair] = now_ts
                    action, conf, news_imp, chart_rsn = cached_ai[pair]

                    dd_factor = 0.5 if state["capital"] < (state["peak_equity"] * 0.96) else 1.0
                    # Strict max risk ₹380 per trade (0.38% of capital) with 5x leverage
                    risk_inr = min(state["capital"] * 0.0038 * dd_factor, 400.0)
                    sl_dist = atr_inr * 1.15
                    max_notional = state["capital"] * 0.25 * dd_factor

                    if action == "BUY" and conf >= 84 and m15["candle_bull"] and len(state["positions"]) < 3 and 44 <= m15["rsi"] <= 58:
                        if btc_dumping and pair != "BTC-USD":
                            status_text = "BTC DUMP GUARD"
                        elif long_count >= 2:
                            status_text = "MAX 2 LONGS CAP"
                        else:
                            entry_fill = spot_inr * (1 + SLIPPAGE_RATE)
                            qty = min((risk_inr / sl_dist), max_notional / entry_fill)
                            pos_notional = entry_fill * qty
                            margin_used = pos_notional / LEVERAGE
                            entry_fee = pos_notional * FEE_RATE
                            state["capital"] -= entry_fee
                            state["daily_pnl"] -= entry_fee
                            state["total_fees_paid"] += entry_fee
                            sl_price = entry_fill - sl_dist
                            tp1_p, tp2_p = entry_fill * 1.0085, entry_fill * 1.017
                            sl_pnl_inr = -(sl_dist * qty) - (sl_price * qty * FEE_RATE)
                            tp1_pnl_inr = ((tp1_p - entry_fill) * qty) - (tp1_p * qty * FEE_RATE)
                            tp2_pnl_inr = ((tp2_p - entry_fill) * qty) - (tp2_p * qty * FEE_RATE)
                            total_margin_deployed += margin_used
                            why_str = f"{LEVERAGE}x | Margin ₹{margin_used:,.0f} | {m15['pattern']} | {chart_rsn}"
                            state["positions"][pair] = {
                                "side": "LONG", "leverage": LEVERAGE, "entry": entry_fill, "peak": entry_fill, "qty": qty,
                                "sl": sl_price, "tp1": False, "tp2": False, "opened_ts": now_ts,
                                "pattern": m15["pattern"], "chart_reason": chart_rsn, "news_impact": news_imp
                            }
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M:%S"), "pair": label, "side": f"OPEN LONG ({conf}%)", "lev": f"{LEVERAGE}x", "margin": round(margin_used, 2), "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2), "why": why_str})
                            status_text = f"A+ LONG {LEVERAGE}x ({conf}%)"
                            active_cards.append({
                                "sym": sym, "pair": label, "side": "LONG", "lev": LEVERAGE,
                                "margin": margin_used, "notional": pos_notional,
                                "entry": entry_fill, "qty": qty, "sl": sl_price, "tp1": tp1_p, "tp2": tp2_p,
                                "sl_pnl": sl_pnl_inr, "tp1_pnl": tp1_pnl_inr, "tp2_pnl": tp2_pnl_inr,
                                "pnl": -entry_fee, "pct": 0.0, "roe": (-entry_fee / margin_used) * 100,
                                "pattern": m15["pattern"], "chart_reason": chart_rsn, "news_impact": news_imp
                            })
                    elif action == "SELL" and conf >= 84 and m15["candle_bear"] and len(state["positions"]) < 3 and 42 <= m15["rsi"] <= 56:
                        if short_count >= 2:
                            status_text = "MAX 2 SHORTS CAP"
                        else:
                            entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                            qty = min((risk_inr / sl_dist), max_notional / entry_fill)
                            pos_notional = entry_fill * qty
                            margin_used = pos_notional / LEVERAGE
                            entry_fee = pos_notional * FEE_RATE
                            state["capital"] -= entry_fee
                            state["daily_pnl"] -= entry_fee
                            state["total_fees_paid"] += entry_fee
                            sl_price = entry_fill + sl_dist
                            tp1_p, tp2_p = entry_fill * 0.9915, entry_fill * 0.983
                            sl_pnl_inr = -(sl_dist * qty) - (sl_price * qty * FEE_RATE)
                            tp1_pnl_inr = ((entry_fill - tp1_p) * qty) - (tp1_p * qty * FEE_RATE)
                            tp2_pnl_inr = ((entry_fill - tp2_p) * qty) - (tp2_p * qty * FEE_RATE)
                            total_margin_deployed += margin_used
                            why_str = f"{LEVERAGE}x | Margin ₹{margin_used:,.0f} | {m15['pattern']} | {chart_rsn}"
                            state["positions"][pair] = {
                                "side": "SHORT", "leverage": LEVERAGE, "entry": entry_fill, "peak": entry_fill, "qty": qty,
                                "sl": sl_price, "tp1": False, "tp2": False, "opened_ts": now_ts,
                                "pattern": m15["pattern"], "chart_reason": chart_rsn, "news_impact": news_imp
                            }
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M:%S"), "pair": label, "side": f"OPEN SHORT ({conf}%)", "lev": f"{LEVERAGE}x", "margin": round(margin_used, 2), "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2), "why": why_str})
                            status_text = f"A+ SHORT {LEVERAGE}x ({conf}%)"
                            active_cards.append({
                                "sym": sym, "pair": label, "side": "SHORT", "lev": LEVERAGE,
                                "margin": margin_used, "notional": pos_notional,
                                "entry": entry_fill, "qty": qty, "sl": sl_price, "tp1": tp1_p, "tp2": tp2_p,
                                "sl_pnl": sl_pnl_inr, "tp1_pnl": tp1_pnl_inr, "tp2_pnl": tp2_pnl_inr,
                                "pnl": -entry_fee, "pct": 0.0, "roe": (-entry_fee / margin_used) * 100,
                                "pattern": m15["pattern"], "chart_reason": chart_rsn, "news_impact": news_imp
                            })
                    else:
                        status_text = f"{action} ({conf}%) • {m15['pattern']}"

            c15 = "#00ff9d" if t15 == "BULL" else "#ff4d6d"
            c1h = "#00ff9d" if t1h == "BULL" else "#ff4d6d"
            c4h = "#00ff9d" if t4h == "BULL" else "#ff4d6d"
            matrix_rows += f"<tr onclick=\"loadTVChart('{sym}')\" style='cursor:pointer'><td><b>{sym}</b></td><td style='color:{c15};font-weight:700'>{t15}</td><td style='color:{c1h};font-weight:700'>{t1h}</td><td style='color:{c4h};font-weight:700'>{t4h}</td><td>{m15['rsi']:.0f}</td><td style='color:#38bdf8'>{status_text}</td></tr>"

            market_cards.append({
                "sym": sym, "pair": label, "price": spot_inr,
                "rsi": round(m15["rsi"], 1), "adx": round(h1["adx"], 1),
                "vol": round(m15["vol_ratio"], 1), "pattern": m15["pattern"],
                "trend": "BULLISH" if t4h == "BULL" else "BEARISH", "status": status_text
            })

        equity = state["capital"] + unrealized_net_inr
        free_wallet = max(state["capital"] - total_margin_deployed, 0.0)
        state["peak_equity"] = max(state["peak_equity"], equity)
        if cycle == 0:
            state["equity_history"].append(round(equity, 2))
            state["equity_history"] = state["equity_history"][-60:]
        save_state(state)

        win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
        profit_factor = (state["gross_profit"] / max(state["gross_loss"], 1.0)) if state["gross_profit"] > 0 else 0.0
        net_roi = ((equity - 100000.0) / 100000.0) * 100
        spark_svg = build_sparkline(state["equity_history"])

        active_html = ""
        if active_cards:
            for a in active_cards:
                scol = "#00ff9d" if a["side"] == "LONG" else "#f59e0b"
                pcol = "#00ff9d" if a["pnl"] >= 0 else "#ff4d6d"
                sl_col = "#00ff9d" if a["sl_pnl"] >= 0 else "#ff4d6d"
                active_html += f"""
                <div class="card active-pos" onclick="loadTVChart('{a['sym']}')" data-sym="{a['sym']}" data-side="{a['side']}" data-entry="{a['entry']}" data-qty="{a['qty']}" data-margin="{a['margin']}" data-sl="{a['sl']}" data-tp1="{a['tp1']}" style="border-color:{scol};cursor:pointer">
                    <div class="row">
                        <div><b>{a['pair']}</b> <span style="background:#132a3e;color:#38bdf8;font-size:10px;padding:2px 6px;border-radius:5px;font-weight:800">{a['lev']}x ISOLATED</span></div>
                        <span class="pos-badge" style="color:{scol};font-weight:800">{a['side']}</span>
                    </div>
                    <div class="price pos-pnl" style="color:{pcol}">{a['pnl']:+.2f} ₹ ({a['roe']:+.1f}% ROE)</div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;background:#040912;border:1px solid #163047;border-radius:8px;padding:7px;margin:6px 0;font-size:10.5px">
                        <div><span style="color:#94a3b8">Margin Used:</span><br><b style="color:#fff">₹{a['margin']:,.2f}</b></div>
                        <div><span style="color:#94a3b8">Trade Size ({a['lev']}x):</span><br><b style="color:#38bdf8">₹{a['notional']:,.2f}</b></div>
                        <div><span style="color:#94a3b8">Stop-Loss ({a['sl']:,.2f}):</span><br><b style="color:{sl_col}">{a['sl_pnl']:+.2f} ₹</b></div>
                        <div><span style="color:#94a3b8">TP1 / TP2 Profit:</span><br><b style="color:#00ff9d">+{a['tp1_pnl']:,.0f}₹ / +{a['tp2_pnl']:,.0f}₹</b></div>
                    </div>
                    <div class="meta">Entry Fill: ₹{a['entry']:,.2f} | Zero-Loss Lock SL: ₹{a['sl']:,.2f}</div>
                    <div style="background:#050a14;border:1px solid #1e293b;border-radius:8px;padding:8px;margin-top:6px;font-size:10.5px;line-height:1.4">
                        <div style="color:#00ff9d;font-weight:700">📊 Pattern: {a['pattern']}</div>
                        <div style="color:#e2e8f0">🎯 Trigger: {a['chart_reason']}</div>
                        <div style="color:#38bdf8">📰 News: {a['news_impact']}</div>
                    </div>
                </div>"""
        else:
            active_html = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:12px">QUANTUM PRO 5x SNIPER ACTIVE — Scanning Tier-1 Pairs (BTC, ETH, SOL, XRP, BNB, TRX) for &ge;84% A+ Setups...</div>'

        news_items_html = ""
        if global_news:
            for item in global_news[:6]:
                news_items_html += f'<div style="padding:7px 0;border-bottom:1px solid #1e293b"><span style="color:#38bdf8;font-weight:700">[{item["source"]}]</span> <a href="{item["link"]}" target="_blank" style="color:#e2e8f0;text-decoration:none">{item["title"]}</a></div>'
        else:
            news_items_html = '<div style="color:#94a3b8">Syncing live crypto news wire...</div>'

        rows_html = ""
        if os.path.exists(CSV_FILE):
            tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
            for _, r in tdf.iterrows():
                c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
                fee_col = r.get("fees", 0.0)
                lev_col = r.get("lev", "5x")
                mrg_col = r.get("margin", 0.0)
                why_txt = r.get("why", "A+ Chart + AI Signal")
                rows_html += f"<tr><td>{r['time']}</td><td><b>{r['pair']}</b><div style='font-size:9.5px;color:#38bdf8'>{lev_col} • ₹{mrg_col:,.0f}</div></td><td>{r['side']}<div style='font-size:9.5px;color:#94a3b8;margin-top:2px'>{why_txt}</div></td><td>₹{r['price']:,.2f}</td><td style='color:#94a3b8'>-₹{fee_col:.2f}</td><td style='color:{c};font-weight:700'>{r['pnl']:+.2f} ₹</td></tr>"
        if not rows_html:
            rows_html = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Fresh ₹1,00,000 Wallet Ready — Awaiting High-Conviction A+ Trade...</td></tr>"

        cards_html = ""
        for c in market_cards:
            t_col = "#00ff9d" if c["trend"] == "BULLISH" else "#ff4d6d"
            cards_html += f"""
            <div class="card" onclick="loadTVChart('{c['sym']}')" style="cursor:pointer">
                <div class="row"><b>{c['pair']}</b><span style="color:{t_col};font-size:11px;font-weight:700">{c['trend']}</span></div>
                <div class="price live-px" data-sym="{c['sym']}">{fmt_inr(c['price'])}</div>
                <div class="meta">RSI: {c['rsi']} | ADX: {c['adx']} | Vol: {c['vol']}x</div>
                <div style="font-size:10px;color:#94a3b8;margin-bottom:6px">Pattern: {c['pattern']}</div>
                <div class="badge">{c['status']}</div>
            </div>"""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta name="apple-mobile-web-app-title" content="Saif Quantum">
<title>SAIF'S APEXQUANT // v11.0 QUANTUM PRO</title>
<style>
body{{background:#03060c;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:14px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #0f293a;padding-bottom:12px;margin-bottom:14px}}
.title{{font-size:15px;font-weight:900;color:#00ff9d;letter-spacing:0.8px;text-shadow:0 0 12px rgba(0,255,157,0.3)}}
.subtitle{{font-size:10px;font-weight:700;color:#38bdf8;letter-spacing:1.1px;margin-top:2px}}
.right-hdr{{display:flex;gap:8px;align-items:center}}
.clock{{font-size:11px;color:#00ff9d;background:#07131f;padding:6px 9px;border-radius:8px;border:1px solid #0f293a}}
.sync-btn{{font-size:11px;font-weight:800;color:#03060c;background:#00ff9d;border:none;padding:6px 10px;border-radius:8px;cursor:pointer}}
.sec{{font-size:11px;font-weight:800;color:#38bdf8;letter-spacing:1px;margin:14px 0 8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:14px}}
.card{{background:linear-gradient(145deg,#07111e,#040912);border:1px solid #132a3e;border-radius:12px;padding:13px;box-shadow:0 4px 20px rgba(0,0,0,0.4)}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.price{{font-size:18px;font-weight:800;color:#fff;margin:4px 0;transition:color 0.1s}}
.meta{{font-size:11px;color:#94a3b8;margin-bottom:5px}}
.badge{{display:inline-block;font-size:10.5px;font-weight:700;padding:4px 8px;border-radius:6px;background:#0c1e30;color:#00ff9d;border:1px solid #163854}}
.pill-bar{{display:flex;gap:6px;overflow-x:auto;padding-bottom:8px;margin-bottom:8px}}
.pill{{background:#0b192c;color:#e2e8f0;border:1px solid #1e3a5f;border-radius:8px;padding:5px 10px;font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap}}
.pill.active{{background:#00ff9d;color:#03060c;border-color:#00ff9d}}
table{{width:100%;border-collapse:collapse;background:#07111e;border-radius:12px;overflow:hidden;font-size:11px;border:1px solid #132a3e}}
th,td{{padding:8px;text-align:left;border-bottom:1px solid #132a3e;vertical-align:top}}
th{{color:#38bdf8;background:#040912}}
.footer{{text-align:center;font-size:10px;color:#64748b;margin-top:18px;padding-top:12px;border-top:1px solid #0f293a}}
</style>
</head>
<body>
<div class="header">
  <div>
    <div class="title">SAIF'S APEXQUANT // v11.0</div>
    <div class="subtitle">QUANTUM PRO 5x • LTE 1s LIVE • 0.04% FEE</div>
  </div>
  <div class="right-hdr">
    <div class="clock" id="clk">{now_ist.strftime('%H:%M:%S IST')}</div>
    <button class="sync-btn" onclick="window.location.href=window.location.pathname+'?t='+Date.now()">↻ SYNC</button>
  </div>
</div>

<div class="grid">
  <div class="card" style="border-color:#00ff9d44">
    <div class="meta" id="roi-lbl">TOTAL PORTFOLIO EQUITY ({net_roi:+.2f}%)</div>
    <div class="price" id="live-eq" style="color:#00ff9d">{fmt_inr(equity)}</div>
    {spark_svg}
    <div class="meta" id="unrl-lbl">Unrealized Net: {unrealized_net_inr:+.2f} ₹ | 1$ = ₹{usd_inr:.2f}</div>
  </div>
  <div class="card" style="border-color:#38bdf844">
    <div class="meta">WALLET & TRADE ALLOCATION</div>
    <div style="font-size:13px;font-weight:800;color:#f59e0b;margin:4px 0">In Trades: ₹{total_margin_deployed:,.2f}</div>
    <div style="font-size:13px;font-weight:800;color:#00ff9d;margin:4px 0">Free Wallet: ₹{free_wallet:,.2f}</div>
    <div class="meta">Leverage: 5x Isolated | Slots: {len(state['positions'])}/3</div>
  </div>
  <div class="card">
    <div class="meta">DAILY NET P&L (0% TDS)</div>
    <div class="price" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div>
    <div class="meta">BTC: {btc_regime} | Fees: ₹{state['total_fees_paid']:,.2f}</div>
  </div>
  <div class="card">
    <div class="meta">WIN RATE / PROFIT FACTOR</div>
    <div class="price">{win_rate:.0f}% / {profit_factor:.2f}x</div>
    <div class="meta">AI Gate: &ge;84% | <span id="ws-st" style="color:#00ff9d">LTE Racing...</span></div>
  </div>
</div>

<div class="sec">LIVE QUANTUM CANDLESTICK CHART (TAP COIN TO SWITCH)</div>
<div class="card" style="padding:10px;margin-bottom:14px">
  <div class="pill-bar" id="chart-pills">
    <button class="pill active" onclick="loadTVChart('BTC',this)">BTC/INR</button>
    <button class="pill" onclick="loadTVChart('ETH',this)">ETH/INR</button>
    <button class="pill" onclick="loadTVChart('SOL',this)">SOL/INR</button>
    <button class="pill" onclick="loadTVChart('XRP',this)">XRP/INR</button>
    <button class="pill" onclick="loadTVChart('BNB',this)">BNB/INR</button>
    <button class="pill" onclick="loadTVChart('TRX',this)">TRX/INR</button>
  </div>
  <div id="tv-box" style="height:290px;width:100%;border-radius:8px;overflow:hidden"></div>
</div>

<div class="sec">ACTIVE TRADES (MARGIN, 5x LEVERAGE, SL RISK & TP PROFIT)</div>
<div class="grid">{active_html}</div>

<div class="sec">MULTI-TIMEFRAME REGIME MATRIX (TAP ROW FOR CHART)</div>
<table style="margin-bottom:14px"><thead><tr><th>Coin</th><th>15m</th><th>1H</th><th>4H</th><th>RSI</th><th>Quantum Radar</th></tr></thead><tbody>{matrix_rows}</tbody></table>

<div class="sec">24x7 REAL-TIME INR LIVE TICKER STREAM</div>
<div class="grid">{cards_html}</div>

<div class="sec">LIVE GLOBAL CRYPTO NEWS WIRE (AI SENTIMENT FILTER)</div>
<div class="card" id="news-container" style="font-size:11px;line-height:1.5;margin-bottom:14px">{news_items_html}</div>

<div class="sec">SAIF'S AI BOT — EXECUTION & PROFIT LEDGER</div>
<table><thead><tr><th>Time (IST)</th><th>Pair & Lev</th><th>Action & Chart Rationale</th><th>Fill (₹)</th><th>0.04% Fee</th><th>Net P&L</th></tr></thead><tbody>{rows_html}</tbody></table>
<div class="footer">SAIF'S APEXQUANT v11.0 QUANTUM PRO • 5x ISOLATED • MULTI-EXCHANGE LTE ENGINE</div>

<script src="https://s3.tradingview.com/tv.js"></script>
<script>
const FX = {usd_inr};
const BASE_CAP = {state['capital']};
const prevPrices = {{}};
const latchedStops = {{}};

setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);

function loadTVChart(sym, btn){{
  if(btn){{
    document.querySelectorAll('.pill').forEach(p=>p.classList.remove('active'));
    btn.classList.add('active');
  }}
  document.getElementById('tv-box').innerHTML = '<div id="tv_chart_inner" style="height:290px;width:100%"></div>';
  if(window.TradingView){{
    new TradingView.widget({{
      "autosize": true,
      "symbol": "COINBASE:" + sym + "USD",
      "interval": "15",
      "timezone": "Asia/Kolkata",
      "theme": "dark",
      "style": "1",
      "locale": "en",
      "backgroundColor": "#040912",
      "gridColor": "#0f2236",
      "hide_top_toolbar": true,
      "hide_legend": false,
      "save_image": false,
      "container_id": "tv_chart_inner"
    }});
  }}
}}
loadTVChart('BTC');

function applyTick(sym, usdPrice){{
  const val = usdPrice * FX;
  document.querySelectorAll('.live-px[data-sym="'+sym+'"]').forEach(el => {{
    const old = prevPrices[sym];
    el.innerText = '₹' + val.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
    if(old !== undefined && val !== old){{
      el.style.color = val > old ? '#00ff9d' : '#ff4d6d';
      clearTimeout(el._t);
      el._t = setTimeout(()=>{{ el.style.color = '#ffffff'; }}, 280);
    }}
  }});
  prevPrices[sym] = val;

  let totUnrl = 0;
  document.querySelectorAll('.active-pos').forEach(card => {{
    const s = card.dataset.sym, side = card.dataset.side;
    const entry = parseFloat(card.dataset.entry), qty = parseFloat(card.dataset.qty);
    const margin = parseFloat(card.dataset.margin) || 1;
    const sl = parseFloat(card.dataset.sl), tp1 = parseFloat(card.dataset.tp1);
    let cur = prevPrices[s];
    if(cur){{
      if(!latchedStops[s]){{
        if(side === 'LONG' && cur <= sl) latchedStops[s] = sl;
        if(side === 'SHORT' && cur >= sl) latchedStops[s] = sl;
      }}
      const effPrice = latchedStops[s] || cur;
      const gross = side === 'LONG' ? (effPrice - entry)*qty : (entry - effPrice)*qty;
      const fees = effPrice * qty * 0.0004;
      const net = gross - fees;
      const roe = (net / margin) * 100;
      totUnrl += net;

      const pnlEl = card.querySelector('.pos-pnl');
      const badgeEl = card.querySelector('.pos-badge');
      if(latchedStops[s]){{
        badgeEl.innerText = net >= 0 ? '✅ PROFIT LOCKED' : '🛡️ SL TRIGGERED';
        badgeEl.style.color = net >= 0 ? '#00ff9d' : '#ff4d6d';
      }} else if((side === 'LONG' && cur >= tp1) || (side === 'SHORT' && cur <= tp1)){{
        badgeEl.innerText = '🎯 TP1 HIT (+0.85%)';
        badgeEl.style.color = '#00ff9d';
      }}
      pnlEl.innerText = (net >= 0 ? '+' : '') + net.toFixed(2) + ' ₹ (' + (roe >= 0 ? '+' : '') + roe.toFixed(1) + '% ROE)';
      pnlEl.style.color = net >= 0 ? '#00ff9d' : '#ff4d6d';
    }}
  }});
  if(document.querySelectorAll('.active-pos').length > 0){{
    const eq = BASE_CAP + totUnrl;
    const roi = ((eq - 100000)/100000)*100;
    document.getElementById('live-eq').innerText = '₹' + eq.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
    document.getElementById('roi-lbl').innerText = "TOTAL PORTFOLIO EQUITY (" + (roi>=0?'+':'') + roi.toFixed(2) + '%)';
    document.getElementById('unrl-lbl').innerText = 'Unrealized Net: ' + (totUnrl>=0?'+':'') + totUnrl.toFixed(2) + ' ₹ | LTE 1s Live';
  }}
}}

async function fetchCoinbase(sym){{
  const c = new AbortController();
  setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.coinbase.com/v2/prices/' + sym + '-USD/spot', {{signal: c.signal, cache: 'no-store'}});
  const j = await r.json();
  if(j && j.data && j.data.amount) return parseFloat(j.data.amount);
  throw new Error('cb');
}}

async function fetchKraken(sym){{
  const pairMap = {{BTC:'XBTUSD',ETH:'ETHUSD',SOL:'SOLUSD',XRP:'XRPUSD',TRX:'TRXUSD'}};
  if(!pairMap[sym]) throw new Error('kr');
  const c = new AbortController();
  setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.kraken.com/0/public/Ticker?pair=' + pairMap[sym], {{signal: c.signal, cache: 'no-store'}});
  const j = await r.json();
  const k = Object.keys(j.result || {{}})[0];
  if(k && j.result[k].c) return parseFloat(j.result[k].c[0]);
  throw new Error('kr');
}}

async function fetchKuCoin(sym){{
  const c = new AbortController();
  setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.kucoin.com/api/v1/market/orderbook/level1?symbol=' + sym + '-USDT', {{signal: c.signal, cache: 'no-store'}});
  const j = await r.json();
  if(j && j.data && j.data.price) return parseFloat(j.data.price);
  throw new Error('kc');
}}

async function pollEverySecond(){{
  const syms = ["BTC","ETH","SOL","XRP","BNB","TRX"];
  let ok = false;
  await Promise.all(syms.map(async (s) => {{
    try{{
      const px = await Promise.any([fetchCoinbase(s), fetchKraken(s), fetchKuCoin(s)]);
      if(px > 0){{ applyTick(s, px); ok = true; }}
    }}catch(e){{}}
  }}));
  if(ok){{
    document.getElementById('ws-st').innerText = 'LTE Live • ' + new Date().getSeconds() + 's';
  }}
}}
setInterval(pollEverySecond, 1500);
pollEverySecond();

async function refreshLiveNews(){{
  try{{
    const r = await fetch('https://api.rss2json.com/v1/api.json?rss_url=https://cointelegraph.com/rss');
    const j = await r.json();
    if(j && j.items && j.items.length > 0){{
      const box = document.getElementById('news-container');
      box.innerHTML = j.items.slice(0, 6).map(n =>
        `<div style="padding:7px 0;border-bottom:1px solid #1e293b"><span style="color:#38bdf8;font-weight:700">[CoinTelegraph]</span> <a href="${{n.link}}" target="_blank" style="color:#e2e8f0;text-decoration:none">${{n.title}}</a></div>`
      ).join('');
    }}
  }}catch(e){{}}
}}
refreshLiveNews();
setInterval(refreshLiveNews, 45000);
setTimeout(()=>window.location.href=window.location.pathname+'?t='+Date.now(), 60000);
</script>
</body></html>"""
        with open("index.html", "w") as f:
            f.write(html)
        print(f"[Cycle {cycle+1}/6] Saif's ApexQuant v11.0 Quantum Pro Updated at {now_ist.strftime('%H:%M:%S IST')}")
        if cycle < 5:
            time.sleep(10)


if __name__ == "__main__":
    main()
