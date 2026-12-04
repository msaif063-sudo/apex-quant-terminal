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
now_ist = datetime.now(IST)

PAIRS = ["BTC-USD", "ETH-USD", "BNB-USD", "XRP-USD", "SOL-USD", "TRX-USD", "DOGE-USD", "LINK-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

EXCHANGE_FEE = 0.0020      # 0.20% CoinDCX Taker Fee
GST_ON_FEE = 0.18          # 18% GST on Brokerage -> Effective 0.236% per side
EFFECTIVE_FEE = EXCHANGE_FEE * (1 + GST_ON_FEE)
TDS_RATE = 0.01            # 1% Indian Crypto TDS (Sec 194S) on sell value
SLIPPAGE_RATE = 0.0005     # 0.05% realistic orderbook slippage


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


def get_coindcx_spot_map(usd_inr):
    price_map = {}
    try:
        req = urllib.request.Request(
            "https://api.coindcx.com/exchange/ticker",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for item in data:
                mkt = item.get("market", "")
                last_p = float(item.get("last_price", 0))
                if last_p <= 0:
                    continue
                if mkt.endswith("INR"):
                    sym = mkt[:-3]
                    price_map[sym] = last_p
                elif mkt.endswith("USDT"):
                    sym = mkt[:-4]
                    if sym not in price_map:
                        price_map[sym] = last_p * usd_inr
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
            with urllib.request.urlopen(req, timeout=6) as resp:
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

    if not headlines:
        for pair in ["BTC-USD", "ETH-USD", "SOL-USD"]:
            try:
                t = yf.Ticker(pair)
                for n in (getattr(t, "news", []) or [])[:2]:
                    title = n.get("title") or (n.get("content", {}) or {}).get("title", "")
                    if title:
                        headlines.append({"source": "MarketWire", "title": title.strip(), "link": "#"})
            except Exception:
                pass
    return headlines[:8]


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("currency") == "INR":
                    data.setdefault("wins", 0)
                    data.setdefault("total_trades", 0)
                    data.setdefault("gross_profit", 0.0)
                    data.setdefault("gross_loss", 0.0)
                    data.setdefault("total_fees_gst", 0.0)
                    data.setdefault("total_tds_deducted", 0.0)
                    data.setdefault("peak_equity", 100000.0)
                    data.setdefault("equity_history", [100000.0])
                    data.setdefault("loss_streak", 0)
                    data.setdefault("global_pause_until", 0)
                    return data
        except Exception:
            pass
    return {
        "version": "v7_coindcx_realtime",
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
        "total_fees_gst": 0.0,
        "total_tds_deducted": 0.0,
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


def compute_indicators(df):
    close = df["Close"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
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

    return {
        "price": float(close.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "ema200": float(ema200.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "atr": atr_val,
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": float(macd_hist.iloc[-1]),
        "vol_ratio": vol_ratio,
        "spike_ratio": spike_ratio,
        "pct_change": pct_1h
    }


class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confidence 0 to 100")
    news_sentiment: str = Field(description="BULLISH, BEARISH, or NEUTRAL")
    reason: str = Field(description="Max 5 words sharp quant + news reason")


def get_ai_verdict(pair, m15, h1, h4, global_news, btc_regime):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "HOLD", 0, "NEUTRAL", "Missing API Key"
    news_txt = " | ".join([n["title"] for n in global_news[:5]]) if global_news else "No major breaking headlines"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"CoinDCX Institutional Quant + News Desk for {pair} (High-Friction 0.57% Roundtrip Cost):\n"
            f"BTC Macro Regime: {btc_regime}\n"
            f"4H Macro: Price={h4['price']:.4f}, EMA50={h4['ema50']:.4f}, EMA200={h4['ema200']:.4f}, RSI={h4['rsi']:.1f}\n"
            f"1H Structure: Price={h1['price']:.4f}, EMA21={h1['ema21']:.4f}, ADX={h1['adx']:.1f}, MACD_Hist={h1['macd_hist']:.4f}\n"
            f"15m Precision: Price={m15['price']:.4f}, EMA9={m15['ema9']:.4f}, EMA21={m15['ema21']:.4f}, RSI={m15['rsi']:.1f}, VolRatio={m15['vol_ratio']:.2f}x\n"
            f"Live Global Crypto Headlines: {news_txt}\n"
            "Strict Institutional Rules:\n"
            "- BUY (Long): 4H & 1H strong uptrend, ADX >= 24, MACD_Hist > 0, RSI 45-68, BTC not dumping, no bearish shock news.\n"
            "- SELL (Short): 4H & 1H strong downtrend, ADX >= 24, MACD_Hist < 0, RSI 32-55, no bullish shock news.\n"
            "- HOLD: Choppy, weak momentum, low volatility, or conflicting breaking news."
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
            data.get("news_sentiment", "NEUTRAL").upper(),
            data.get("reason", "CoinDCX A+ Setup")
        )
    except Exception as e:
        return "HOLD", 0, "NEUTRAL", f"Fallback: {str(e)[:22]}"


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
    coindcx_spots = get_coindcx_spot_map(usd_inr)
    global_news = get_global_crypto_news()
    state = load_state()

    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"] = 0.0
        state["last_day"] = today
        state["loss_streak"] = 0

    market_cards = []
    active_cards = []
    unrealized_net_inr = 0.0
    now_ts = time.time()
    btc_dumping = False
    btc_regime = "NORMAL"

    for pair in PAIRS:
        sym = pair.replace("-USD", "")
        label = f"{sym}/INR"
        try:
            df15 = clean_df(yf.download(pair, period="5d", interval="15m", progress=False))
            df1h = clean_df(yf.download(pair, period="1mo", interval="1h", progress=False))
            df4h = clean_df(yf.download(pair, period="3mo", interval="1h", progress=False))
            if df15.empty or df1h.empty:
                continue
            df4h_res = df4h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
            m15 = compute_indicators(df15)
            h1 = compute_indicators(df1h)
            h4 = compute_indicators(df4h_res) if len(df4h_res) > 50 else h1

            if pair == "BTC-USD":
                if h1["pct_change"] <= -1.5:
                    btc_dumping = True
                    btc_regime = f"DUMPING ({h1['pct_change']:.2f}%)"
                elif h1["pct_change"] >= 1.5:
                    btc_regime = f"SURGING (+{h1['pct_change']:.2f}%)"

            spot_inr = coindcx_spots.get(sym, m15["price"] * usd_inr)
            atr_inr = max(m15["atr"] * usd_inr, spot_inr * 0.0025)
            atr_pct = (atr_inr / spot_inr) * 100

            pos = state["positions"].get(pair)
            status_text = "SCANNING"

            if pos:
                side = pos.get("side", "LONG")
                pos.setdefault("peak", spot_inr)
                pos.setdefault("tp1", False)
                pos.setdefault("tp2", False)
                pos.setdefault("opened_ts", now_ts)
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0

                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "LONG" else spot_inr * (1 + SLIPPAGE_RATE)
                true_be = pos["entry"] * (1.006 if side == "LONG" else 0.994)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], spot_inr)
                    gross_pnl = (exit_fill - pos["entry"]) * pos["qty"]
                    pct = ((exit_fill - pos["entry"]) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] - (atr_inr * 1.6)
                    if pct >= 1.5:
                        pos["sl"] = max(pos["sl"], true_be, chandelier_sl)
                    hit_sl = spot_inr <= pos["sl"]
                    tp1_p, tp2_p = pos["entry"] * 1.022, pos["entry"] * 1.040
                else:
                    pos["peak"] = min(pos["peak"], spot_inr)
                    gross_pnl = (pos["entry"] - exit_fill) * pos["qty"]
                    pct = ((pos["entry"] - exit_fill) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] + (atr_inr * 1.6)
                    if pct >= 1.5:
                        pos["sl"] = min(pos["sl"], true_be, chandelier_sl)
                    hit_sl = spot_inr >= pos["sl"]
                    tp1_p, tp2_p = pos["entry"] * 0.978, pos["entry"] * 0.960

                exit_val = exit_fill * pos["qty"]
                est_exit_fee = exit_val * EFFECTIVE_FEE
                est_tds = exit_val * TDS_RATE if side == "LONG" else 0.0
                net_unrealized = gross_pnl - est_exit_fee - est_tds
                unrealized_net_inr += net_unrealized

                if pct >= 2.2 and not pos["tp1"]:
                    book_qty = pos["qty"] * 0.35
                    b_val = exit_fill * book_qty
                    fee_gst = b_val * EFFECTIVE_FEE
                    tds = b_val * TDS_RATE if side == "LONG" else 0.0
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee_gst - tds
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_gst"] += fee_gst
                    state["total_tds_deducted"] += tds
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["loss_streak"] = 0
                    pos["qty"] -= book_qty
                    pos["sl"] = true_be
                    pos["tp1"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP1 {side} +2.2%", "price": round(exit_fill, 2), "fees": round(fee_gst + tds, 2), "pnl": round(realized, 2)})

                if pct >= 4.0 and not pos["tp2"]:
                    book_qty = pos["qty"] * 0.50
                    b_val = exit_fill * book_qty
                    fee_gst = b_val * EFFECTIVE_FEE
                    tds = b_val * TDS_RATE if side == "LONG" else 0.0
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee_gst - tds
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_gst"] += fee_gst
                    state["total_tds_deducted"] += tds
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["loss_streak"] = 0
                    pos["qty"] -= book_qty
                    pos["sl"] = pos["entry"] * (1.020 if side == "LONG" else 0.980)
                    pos["tp2"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP2 {side} +4.0%", "price": round(exit_fill, 2), "fees": round(fee_gst + tds, 2), "pnl": round(realized, 2)})

                stale_exit = (hours_open >= 6.0 and abs(pct) < 0.6)

                if hit_sl or stale_exit:
                    b_val = exit_fill * pos["qty"]
                    fee_gst = b_val * EFFECTIVE_FEE
                    tds = b_val * TDS_RATE if side == "LONG" else 0.0
                    realized = ((exit_fill - pos["entry"]) * pos["qty"] if side == "LONG" else (pos["entry"] - exit_fill) * pos["qty"]) - fee_gst - tds
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees_gst"] += fee_gst
                    state["total_tds_deducted"] += tds
                    state["total_trades"] += 1
                    if realized > 0:
                        state["wins"] += 1
                        state["gross_profit"] += realized
                        state["loss_streak"] = 0
                    else:
                        state["gross_loss"] += abs(realized)
                        state["cooldown"][pair] = now_ts + 5400
                        state["loss_streak"] += 1
                        if state["loss_streak"] >= 2:
                            state["global_pause_until"] = now_ts + 10800
                    exit_tag = "TIME EXIT" if stale_exit and not hit_sl else f"TRAIL EXIT {side}"
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": exit_tag, "price": round(exit_fill, 2), "fees": round(fee_gst + tds, 2), "pnl": round(realized, 2)})
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"{side} ({pct:+.2f}%)"
                    active_cards.append({
                        "sym": sym,
                        "pair": label,
                        "side": side,
                        "entry": pos["entry"],
                        "qty": pos["qty"],
                        "sl": pos["sl"],
                        "tp1": tp1_p,
                        "tp2": tp2_p,
                        "pnl": net_unrealized,
                        "pct": pct,
                        "reason": pos.get("reason", "CoinDCX Sim")
                    })
            else:
                cd_until = state["cooldown"].get(pair, 0)
                dynamic_breaker = -(state["capital"] * 0.025)
                long_count = sum(1 for p in state["positions"].values() if p.get("side") == "LONG")
                short_count = sum(1 for p in state["positions"].values() if p.get("side") == "SHORT")

                if state["daily_pnl"] <= dynamic_breaker:
                    status_text = "DAILY BREAKER"
                elif now_ts < state["global_pause_until"]:
                    status_text = "STREAK SHIELD 3H"
                elif now_ts < cd_until:
                    status_text = "COOLDOWN 90M"
                elif m15["spike_ratio"] >= 3.0:
                    status_text = "VOLATILITY SPIKE"
                elif h1["adx"] < 24:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                elif (atr_pct * 3.0) < 0.70:
                    status_text = "LOW VOL (FEE FILTER)"
                else:
                    action, conf, n_sent, reason = get_ai_verdict(pair, m15, h1, h4, global_news, btc_regime)
                    dd_factor = 0.5 if state["capital"] < (state["peak_equity"] * 0.94) else 1.0
                    conf_mult = 1.25 if conf >= 88 else 1.0
                    risk_inr = state["capital"] * 0.0125 * dd_factor * conf_mult
                    sl_dist = atr_inr * 1.5

                    if action == "BUY" and conf >= 80 and len(state["positions"]) < 4:
                        if btc_dumping and pair != "BTC-USD":
                            status_text = "BTC DUMP GUARD"
                        elif long_count >= 2:
                            status_text = "MAX 2 LONGS CAP"
                        else:
                            entry_fill = spot_inr * (1 + SLIPPAGE_RATE)
                            qty = min((risk_inr / sl_dist), (state["capital"] * 0.25) / entry_fill)
                            entry_fee_gst = entry_fill * qty * EFFECTIVE_FEE
                            state["capital"] -= entry_fee_gst
                            state["daily_pnl"] -= entry_fee_gst
                            state["total_fees_gst"] += entry_fee_gst
                            sl_price = entry_fill - sl_dist
                            state["positions"][pair] = {"side": "LONG", "entry": entry_fill, "peak": entry_fill, "qty": qty, "sl": sl_price, "tp1": False, "tp2": False, "opened_ts": now_ts, "reason": reason}
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN LONG ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee_gst, 2), "pnl": round(-entry_fee_gst, 2)})
                            status_text = f"NEW LONG ({conf}%)"
                            active_cards.append({"sym": sym, "pair": label, "side": "LONG", "entry": entry_fill, "qty": qty, "sl": sl_price, "tp1": entry_fill * 1.022, "tp2": entry_fill * 1.04, "pnl": -entry_fee_gst, "pct": 0.0, "reason": reason})
                    elif action == "SELL" and conf >= 80 and len(state["positions"]) < 4:
                        if short_count >= 2:
                            status_text = "MAX 2 SHORTS CAP"
                        else:
                            entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                            qty = min((risk_inr / sl_dist), (state["capital"] * 0.25) / entry_fill)
                            entry_val = entry_fill * qty
                            entry_fee_gst = entry_val * EFFECTIVE_FEE
                            entry_tds = entry_val * TDS_RATE
                            state["capital"] -= (entry_fee_gst + entry_tds)
                            state["daily_pnl"] -= (entry_fee_gst + entry_tds)
                            state["total_fees_gst"] += entry_fee_gst
                            state["total_tds_deducted"] += entry_tds
                            sl_price = entry_fill + sl_dist
                            state["positions"][pair] = {"side": "SHORT", "entry": entry_fill, "peak": entry_fill, "qty": qty, "sl": sl_price, "tp1": False, "tp2": False, "opened_ts": now_ts, "reason": reason}
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN SHORT ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee_gst + entry_tds, 2), "pnl": round(-(entry_fee_gst + entry_tds), 2)})
                            status_text = f"NEW SHORT ({conf}%)"
                            active_cards.append({"sym": sym, "pair": label, "side": "SHORT", "entry": entry_fill, "qty": qty, "sl": sl_price, "tp1": entry_fill * 0.978, "tp2": entry_fill * 0.96, "pnl": -(entry_fee_gst + entry_tds), "pct": 0.0, "reason": reason})
                    else:
                        status_text = f"{action} ({conf}%) | News:{n_sent[:4]}"

            market_cards.append({
                "sym": sym,
                "pair": label,
                "price": spot_inr,
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "vol": round(m15["vol_ratio"], 1),
                "trend": "BULLISH" if h4["price"] > h4["ema50"] else "BEARISH",
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"sym": sym, "pair": label, "price": 0, "rsi": 0, "adx": 0, "vol": 0, "trend": "ERR", "status": str(e)[:22]})

    equity = state["capital"] + unrealized_net_inr
    state["peak_equity"] = max(state["peak_equity"], equity)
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
            active_html += f"""
            <div class="card active-pos" data-sym="{a['sym']}" data-side="{a['side']}" data-entry="{a['entry']}" data-qty="{a['qty']}" style="border-color:{scol}">
                <div class="row"><b>{a['pair']}</b><span style="color:{scol};font-weight:800">{a['side']}</span></div>
                <div class="price pos-pnl" style="color:{pcol}">{a['pnl']:+.2f} ₹ ({a['pct']:+.2f}%)</div>
                <div class="meta">Fill: ₹{a['entry']:,.2f} | <b>SL: ₹{a['sl']:,.2f}</b></div>
                <div class="meta" style="color:#38bdf8">T1 (+2.2%): ₹{a['tp1']:,.2f} | T2 (+4%): ₹{a['tp2']:,.2f}</div>
                <div class="badge" style="color:#e2e8f0">{a['reason']}</div>
            </div>"""
    else:
        active_html = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:12px">CoinDCX Real-Time Terminal Active — scanning Top-8 INR Pairs...</div>'

    news_items_html = ""
    if global_news:
        for item in global_news[:6]:
            news_items_html += f'<div style="padding:6px 0;border-bottom:1px solid #1e293b"><span style="color:#38bdf8;font-weight:700">[{item["source"]}]</span> <a href="{item["link"]}" target="_blank" style="color:#e2e8f0;text-decoration:none">{item["title"]}</a></div>'
    else:
        news_items_html = '<div id="live-news-box" style="color:#94a3b8">Syncing live crypto news wire...</div>'

    rows_html = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
            fee_col = r.get("fees", 0.0)
            rows_html += f"<tr><td>{r['time']}</td><td><b>{r['pair']}</b></td><td>{r['side']}</td><td>₹{r['price']:,.2f}</td><td style='color:#94a3b8'>-₹{fee_col:.2f}</td><td style='color:{c}'>{r['pnl']:+.2f} ₹</td></tr>"
    if not rows_html:
        rows_html = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Awaiting CoinDCX A+ Setup (ADX &ge; 24, AI Conf &ge; 80%)...</td></tr>"

    cards_html = ""
    for c in market_cards:
        t_col = "#00ff9d" if c["trend"] == "BULLISH" else "#ff4d6d"
        cards_html += f"""
        <div class="card">
            <div class="row"><b>{c['pair']}</b><span style="color:{t_col};font-size:11px;font-weight:700">{c['trend']}</span></div>
            <div class="price live-px" data-sym="{c['sym']}">{fmt_inr(c['price'])}</div>
            <div class="meta">RSI: {c['rsi']} | ADX: {c['adx']} | Vol: {c['vol']}x</div>
            <div class="badge">{c['status']}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>ApexQuant CoinDCX Real-Time Live v7.0</title>
<style>
body{{background:#04070f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:16px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:16px}}
.title{{font-size:15px;font-weight:900;color:#38bdf8;letter-spacing:1px}}
.right-hdr{{display:flex;gap:8px;align-items:center}}
.clock{{font-size:11px;color:#00ff9d;background:#0f172a;padding:6px 9px;border-radius:8px;border:1px solid #1e293b}}
.sync-btn{{font-size:11px;font-weight:800;color:#fff;background:#0284c7;border:none;padding:6px 10px;border-radius:8px;cursor:pointer}}
.sec{{font-size:11px;font-weight:700;color:#64748b;letter-spacing:1px;margin:14px 0 8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin-bottom:16px}}
.card{{background:#0b1120;border:1px solid #1e293b;border-radius:12px;padding:14px}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.price{{font-size:18px;font-weight:800;color:#fff;margin:4px 0}}
.meta{{font-size:11px;color:#94a3b8;margin-bottom:6px}}
.badge{{display:inline-block;font-size:11px;font-weight:700;padding:4px 8px;border-radius:6px;background:#1e293b;color:#38bdf8}}
table{{width:100%;border-collapse:collapse;background:#0b1120;border-radius:12px;overflow:hidden;font-size:11px}}
th,td{{padding:9px;text-align:left;border-bottom:1px solid #1e293b}}
th{{color:#94a3b8;background:#070b14}}
</style>
</head>
<body>
<div class="header">
  <div class="title">APEXQUANT // v7.0</div>
  <div class="right-hdr">
    <div class="clock" id="clk">{now_ist.strftime('%H:%M:%S IST')}</div>
    <button class="sync-btn" onclick="window.location.href=window.location.pathname+'?t='+Date.now()">↻ SYNC</button>
  </div>
</div>
<div class="grid">
  <div class="card"><div class="meta" id="roi-lbl">NET WALLET EQUITY ({net_roi:+.2f}%)</div><div class="price" id="live-eq" style="color:#00ff9d">{fmt_inr(equity)}</div>{spark_svg}<div class="meta" id="unrl-lbl">Unrealized Net: {unrealized_net_inr:+.2f} ₹ | 1$ = ₹{usd_inr:.2f}</div></div>
  <div class="card"><div class="meta">DAILY NET P&L (POST-TAX)</div><div class="price" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div><div class="meta">BTC: {btc_regime} | Breaker: -2.5%</div></div>
  <div class="card"><div class="meta">COINDCX FEES + 1% TDS PAID</div><div class="price" style="color:#f59e0b">₹{state['total_fees_gst'] + state['total_tds_deducted']:,.2f}</div><div class="meta">Fee+GST: ₹{state['total_fees_gst']:,.2f} | TDS: ₹{state['total_tds_deducted']:,.2f}</div></div>
  <div class="card"><div class="meta">WIN RATE / PROFIT FACTOR</div><div class="price">{win_rate:.0f}% / {profit_factor:.2f}x</div><div class="meta">Slots: {len(state['positions'])}/4 | <span id="feed-st" style="color:#00ff9d">Connecting Live...</span></div></div>
</div>
<div class="sec">LIVE OPEN POSITIONS (REAL-TIME COINDCX 2-SECOND P&L)</div>
<div class="grid">{active_html}</div>
<div class="sec">LIVE GLOBAL CRYPTO NEWS WIRE (AI SENTIMENT FILTER)</div>
<div class="card" id="news-container" style="font-size:11px;line-height:1.5;margin-bottom:16px">{news_items_html}</div>
<div class="sec">24x7 COINDCX TOP-8 INR LIVE PRICES</div>
<div class="grid">{cards_html}</div>
<div class="sec">COINDCX REALISTIC EXECUTION & TAX LEDGER</div>
<table><thead><tr><th>Time (IST)</th><th>Pair</th><th>Action</th><th>Fill (₹)</th><th>Fee+TDS</th><th>Net P&L</th></tr></thead><tbody>{rows_html}</tbody></table>
<script>
const FX = {usd_inr};
const BASE_CAP = {state['capital']};
setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);

function applyPriceMap(map, sourceLabel){{
  if(Object.keys(map).length === 0) return false;
  document.querySelectorAll('.live-px').forEach(el => {{
    const s = el.dataset.sym;
    if(map[s]) el.innerText = '₹' + map[s].toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
  }});
  let totUnrl = 0;
  document.querySelectorAll('.active-pos').forEach(card => {{
    const s = card.dataset.sym, side = card.dataset.side;
    const entry = parseFloat(card.dataset.entry), qty = parseFloat(card.dataset.qty);
    if(map[s]){{
      const cur = map[s];
      const gross = side === 'LONG' ? (cur - entry)*qty : (entry - cur)*qty;
      const fees = cur * qty * (0.00236 + (side === 'LONG' ? 0.01 : 0));
      const net = gross - fees;
      const pct = side === 'LONG' ? ((cur - entry)/entry)*100 : ((entry - cur)/entry)*100;
      totUnrl += net;
      const pnlEl = card.querySelector('.pos-pnl');
      pnlEl.innerText = (net >= 0 ? '+' : '') + net.toFixed(2) + ' ₹ (' + (pct >= 0 ? '+' : '') + pct.toFixed(2) + '%)';
      pnlEl.style.color = net >= 0 ? '#00ff9d' : '#ff4d6d';
    }}
  }});
  if(document.querySelectorAll('.active-pos').length > 0){{
    const eq = BASE_CAP + totUnrl;
    const roi = ((eq - 100000)/100000)*100;
    document.getElementById('live-eq').innerText = '₹' + eq.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
    document.getElementById('roi-lbl').innerText = 'NET WALLET EQUITY (' + (roi>=0?'+':'') + roi.toFixed(2) + '%)';
    document.getElementById('unrl-lbl').innerText = 'Unrealized Net: ' + (totUnrl>=0?'+':'') + totUnrl.toFixed(2) + ' ₹ | ' + sourceLabel;
  }}
  document.getElementById('feed-st').innerText = sourceLabel + ' • ' + new Date().getSeconds() + 's';
  return true;
}}

async function tickLive(){{
  const map = {{}};
  try{{
    const r = await fetch('https://api.coindcx.com/exchange/ticker');
    const arr = await r.json();
    arr.forEach(x => {{
      if(x.market && x.market.endsWith('INR')){{
        map[x.market.replace('INR','')] = parseFloat(x.last_price);
      }} else if(x.market && x.market.endsWith('USDT')){{
        const s = x.market.replace('USDT','');
        if(!map[s]) map[s] = parseFloat(x.last_price) * FX;
      }}
    }});
    if(applyPriceMap(map, 'CoinDCX Live')) return;
  }}catch(e){{}}

  try{{
    const cg = await fetch('https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum,binancecoin,ripple,solana,tron,dogecoin,chainlink&vs_currencies=inr');
    const d = await cg.json();
    if(d.bitcoin) map['BTC'] = d.bitcoin.inr;
    if(d.ethereum) map['ETH'] = d.ethereum.inr;
    if(d.binancecoin) map['BNB'] = d.binancecoin.inr;
    if(d.ripple) map['XRP'] = d.ripple.inr;
    if(d.solana) map['SOL'] = d.solana.inr;
    if(d.tron) map['TRX'] = d.tron.inr;
    if(d.dogecoin) map['DOGE'] = d.dogecoin.inr;
    if(d.chainlink) map['LINK'] = d.chainlink.inr;
    applyPriceMap(map, 'Live INR Feed');
  }}catch(e2){{
    document.getElementById('feed-st').innerText = 'Syncing Feed...';
  }}
}}

async function refreshLiveNews(){{
  try{{
    const r = await fetch('https://min-api.cryptocompare.com/data/v2/news/?lang=EN');
    const j = await r.json();
    if(j && j.Data && j.Data.length > 0){{
      const box = document.getElementById('news-container');
      box.innerHTML = j.Data.slice(0, 6).map(n =>
        `<div style="padding:6px 0;border-bottom:1px solid #1e293b"><span style="color:#38bdf8;font-weight:700">[${{n.source_info.name}}]</span> <a href="${{n.url}}" target="_blank" style="color:#e2e8f0;text-decoration:none">${{n.title}}</a></div>`
      ).join('');
    }}
  }}catch(e){{}}
}}

setInterval(tickLive, 2500);
tickLive();
refreshLiveNews();
setInterval(refreshLiveNews, 60000);
setTimeout(()=>window.location.href=window.location.pathname+'?t='+Date.now(), 120000);
</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("ApexQuant CoinDCX Real-Time Live v7.0 Updated Successfully!")


if __name__ == "__main__":
    main()
