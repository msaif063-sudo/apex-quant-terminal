import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)
PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "DOGE-USD", "AVAX-USD", "ADA-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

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

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("currency") == "INR":
                    data.setdefault("wins", 0)
                    data.setdefault("total_trades", 0)
                    data.setdefault("equity_history", [100000.0])
                    return data
        except Exception:
            pass
    return {
        "currency": "INR",
        "capital": 100000.0,
        "positions": {},
        "daily_pnl": 0.0,
        "last_day": now_ist.strftime("%Y-%m-%d"),
        "cooldown": {},
        "wins": 0,
        "total_trades": 0,
        "equity_history": [100000.0]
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
    vol = df["Volume"].squeeze() if "Volume" in df.columns else pd.Series([1.0]*len(close), index=close.index)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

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

    return {
        "price": float(close.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "atr": float(atr.iloc[-1]),
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": float(macd_hist.iloc[-1]),
        "vol_ratio": vol_ratio
    }

class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confidence 0 to 100")
    reason: str = Field(description="Max 5 words sharp quant reason")

def get_ai_verdict(pair, m15, h1, h4):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "HOLD", 0, "Missing API Key"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Quant Hedge-Fund Desk Signal for {pair} (Dual Long/Short):\n"
            f"4H Macro: Price={h4['price']:.4f}, EMA50={h4['ema50']:.4f}, RSI={h4['rsi']:.1f}\n"
            f"1H Trend: Price={h1['price']:.4f}, EMA21={h1['ema21']:.4f}, ADX={h1['adx']:.1f}, MACD_Hist={h1['macd_hist']:.4f}\n"
            f"15m Trigger: Price={m15['price']:.4f}, EMA9={m15['ema9']:.4f}, EMA21={m15['ema21']:.4f}, RSI={m15['rsi']:.1f}, VolRatio={m15['vol_ratio']:.2f}x\n"
            "Execution Rules:\n"
            "- BUY (Long) when 4H & 1H uptrend, ADX >= 22, MACD_Hist > 0, and RSI 45-68.\n"
            "- SELL (Short) when 4H & 1H downtrend, ADX >= 22, MACD_Hist < 0, and RSI 32-55.\n"
            "- Otherwise HOLD."
        )
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.1,
            ),
        )
        data = json.loads(res.text)
        return data.get("action", "HOLD").upper(), int(data.get("confidence", 0)), data.get("reason", "Quant Setup")
    except Exception as e:
        return "HOLD", 0, f"Fallback: {str(e)[:25]}"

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
    for i, v in enumerate(vals[-30:]):
        x = (i / max(len(vals[-30:]) - 1, 1)) * 300
        y = 44 - ((v - mn) / rng) * 38
        pts.append(f"{x:.1f},{y:.1f}")
    col = "#00ff9d" if vals[-1] >= vals[0] else "#ff4d6d"
    return f'<svg viewBox="0 0 300 48" style="width:100%;height:48px"><polyline fill="none" stroke="{col}" stroke-width="2.5" points="{" ".join(pts)}"/></svg>'

def main():
    usd_inr = get_usd_inr()
    state = load_state()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"] = 0.0
        state["last_day"] = today

    market_cards = []
    active_cards = []
    unrealized_pnl_inr = 0.0

    for pair in PAIRS:
        label = pair.replace("-USD", "/INR")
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

            price_inr = m15["price"] * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, price_inr * 0.003)

            pos = state["positions"].get(pair)
            status_text = "SCANNING"

            if pos:
                side = pos.get("side", "LONG")
                pos.setdefault("peak", price_inr)
                pos.setdefault("tp1", False)
                pos.setdefault("tp2", False)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], price_inr)
                    pnl_inr = (price_inr - pos["entry"]) * pos["qty"]
                    pct = ((price_inr - pos["entry"]) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] - (atr_inr * 1.8)
                    if pct >= 1.2:
                        pos["sl"] = max(pos["sl"], pos["entry"], chandelier_sl)
                    hit_sl = price_inr <= pos["sl"]
                else:
                    pos["peak"] = min(pos["peak"], price_inr)
                    pnl_inr = (pos["entry"] - price_inr) * pos["qty"]
                    pct = ((pos["entry"] - price_inr) / pos["entry"]) * 100
                    chandelier_sl = pos["peak"] + (atr_inr * 1.8)
                    if pct >= 1.2:
                        pos["sl"] = min(pos["sl"], pos["entry"], chandelier_sl)
                    hit_sl = price_inr >= pos["sl"]

                unrealized_pnl_inr += pnl_inr

                # Stage 1 Profit Harvest (+1.8% -> Book 40%)
                if pct >= 1.8 and not pos["tp1"]:
                    book_qty = pos["qty"] * 0.4
                    realized = (price_inr - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - price_inr) * book_qty
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["wins"] += 1
                    state["total_trades"] += 1
                    pos["qty"] -= book_qty
                    pos["sl"] = pos["entry"]
                    pos["tp1"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP1 {side} +1.8%", "price": round(price_inr, 2), "pnl": round(realized, 2)})

                # Stage 2 Profit Harvest (+3.5% -> Book 50% of remaining)
                if pct >= 3.5 and not pos["tp2"]:
                    book_qty = pos["qty"] * 0.5
                    realized = (price_inr - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - price_inr) * book_qty
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["wins"] += 1
                    state["total_trades"] += 1
                    pos["qty"] -= book_qty
                    pos["tp2"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP2 {side} +3.5%", "price": round(price_inr, 2), "pnl": round(realized, 2)})

                if hit_sl:
                    realized = (price_inr - pos["entry"]) * pos["qty"] if side == "LONG" else (pos["entry"] - price_inr) * pos["qty"]
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_trades"] += 1
                    if realized > 0:
                        state["wins"] += 1
                    else:
                        state["cooldown"][pair] = time.time() + 5400
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TRAIL EXIT {side}", "price": round(price_inr, 2), "pnl": round(realized, 2)})
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"{side} ({pct:+.2f}%)"
                    active_cards.append({
                        "pair": label,
                        "side": side,
                        "entry": pos["entry"],
                        "sl": pos["sl"],
                        "pnl": pnl_inr,
                        "pct": pct,
                        "reason": pos.get("reason", "AI Momentum")
                    })
            else:
                cd_until = state["cooldown"].get(pair, 0)
                dynamic_breaker = -(state["capital"] * 0.03)
                if state["daily_pnl"] <= dynamic_breaker:
                    status_text = "CIRCUIT BREAKER"
                elif time.time() < cd_until:
                    status_text = "COOLDOWN 90M"
                elif h1["adx"] < 22:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                else:
                    action, conf, reason = get_ai_verdict(pair, m15, h1, h4)
                    risk_inr = state["capital"] * 0.015  # 1.5% auto-compounding risk
                    sl_dist = atr_inr * 1.4
                    if action == "BUY" and conf >= 75 and len(state["positions"]) < 4:
                        qty = min((risk_inr / sl_dist), (state["capital"] * 0.25) / price_inr)
                        sl_price = price_inr - sl_dist
                        state["positions"][pair] = {"side": "LONG", "entry": price_inr, "peak": price_inr, "qty": qty, "sl": sl_price, "tp1": False, "tp2": False, "reason": reason}
                        log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": "OPEN LONG", "price": round(price_inr, 2), "pnl": 0.0})
                        status_text = f"NEW LONG ({conf}%)"
                        active_cards.append({"pair": label, "side": "LONG", "entry": price_inr, "sl": sl_price, "pnl": 0.0, "pct": 0.0, "reason": reason})
                    elif action == "SELL" and conf >= 75 and len(state["positions"]) < 4:
                        qty = min((risk_inr / sl_dist), (state["capital"] * 0.25) / price_inr)
                        sl_price = price_inr + sl_dist
                        state["positions"][pair] = {"side": "SHORT", "entry": price_inr, "peak": price_inr, "qty": qty, "sl": sl_price, "tp1": False, "tp2": False, "reason": reason}
                        log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": "OPEN SHORT", "price": round(price_inr, 2), "pnl": 0.0})
                        status_text = f"NEW SHORT ({conf}%)"
                        active_cards.append({"pair": label, "side": "SHORT", "entry": price_inr, "sl": sl_price, "pnl": 0.0, "pct": 0.0, "reason": reason})
                    else:
                        status_text = f"{action} ({conf}%)"

            market_cards.append({
                "pair": label,
                "price": price_inr,
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "vol": round(m15["vol_ratio"], 1),
                "trend": "BULLISH" if h4["price"] > h4["ema50"] else "BEARISH",
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"pair": label, "price": 0, "rsi": 0, "adx": 0, "vol": 0, "trend": "ERR", "status": str(e)[:22]})

    equity = state["capital"] + unrealized_pnl_inr
    state["equity_history"].append(round(equity, 2))
    state["equity_history"] = state["equity_history"][-50:]
    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    net_roi = ((equity - 100000.0) / 100000.0) * 100
    spark_svg = build_sparkline(state["equity_history"])

    active_html = ""
    if active_cards:
        for a in active_cards:
            scol = "#00ff9d" if a["side"] == "LONG" else "#f59e0b"
            pcol = "#00ff9d" if a["pnl"] >= 0 else "#ff4d6d"
            active_html += f"""
            <div class="card" style="border-color:{scol}">
                <div class="row"><b>{a['pair']}</b><span style="color:{scol};font-weight:800">{a['side']}</span></div>
                <div class="price" style="color:{pcol}">{a['pnl']:+.2f} ₹ ({a['pct']:+.2f}%)</div>
                <div class="meta">Entry: ₹{a['entry']:,.2f} | Trail SL: ₹{a['sl']:,.2f}</div>
                <div class="badge" style="color:#e2e8f0">{a['reason']}</div>
            </div>"""
    else:
        active_html = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:12px">Scanning 8 institutional pairs every 5 mins — awaiting high-conviction setup...</div>'

    rows_html = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
            rows_html += f"<tr><td>{r['time']}</td><td><b>{r['pair']}</b></td><td>{r['side']}</td><td>₹{r['price']:,.2f}</td><td style='color:{c}'>{r['pnl']:+.2f} ₹</td></tr>"
    if not rows_html:
        rows_html = "<tr><td colspan='5' style='text-align:center;color:#64748b'>Awaiting high-confluence setup (ADX &ge; 22 & AI Conf &ge; 75%)...</td></tr>"

    cards_html = ""
    for c in market_cards:
        t_col = "#00ff9d" if c["trend"] == "BULLISH" else "#ff4d6d"
        cards_html += f"""
        <div class="card">
            <div class="row"><b>{c['pair']}</b><span style="color:{t_col};font-size:11px;font-weight:700">{c['trend']}</span></div>
            <div class="price">{fmt_inr(c['price'])}</div>
            <div class="meta">RSI: {c['rsi']} | ADX: {c['adx']} | Vol: {c['vol']}x</div>
            <div class="badge">{c['status']}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta http-equiv="refresh" content="60">
<title>ApexQuant Ultra v3.0 INR</title>
<style>
body{{background:#050811;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:16px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:16px}}
.title{{font-size:17px;font-weight:900;color:#38bdf8;letter-spacing:1px}}
.clock{{font-size:12px;color:#00ff9d;background:#0f172a;padding:6px 10px;border-radius:8px;border:1px solid #1e293b}}
.sec{{font-size:11px;font-weight:700;color:#64748b;letter-spacing:1px;margin:14px 0 8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin-bottom:16px}}
.card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.price{{font-size:18px;font-weight:800;color:#fff;margin:4px 0}}
.meta{{font-size:11px;color:#94a3b8;margin-bottom:6px}}
.badge{{display:inline-block;font-size:11px;font-weight:700;padding:4px 8px;border-radius:6px;background:#1e293b;color:#38bdf8}}
table{{width:100%;border-collapse:collapse;background:#0f172a;border-radius:12px;overflow:hidden;font-size:12px}}
th,td{{padding:10px;text-align:left;border-bottom:1px solid #1e293b}}
th{{color:#94a3b8;background:#0b1120}}
</style>
</head>
<body>
<div class="header">
  <div class="title">APEXQUANT // ULTRA v3.0</div>
  <div class="clock" id="clk">{now_ist.strftime('%H:%M:%S IST')}</div>
</div>
<div class="grid">
  <div class="card"><div class="meta">COMPOUNDING EQUITY ({net_roi:+.2f}%)</div><div class="price" style="color:#00ff9d">{fmt_inr(equity)}</div>{spark_svg}<div class="meta">Unrealized: {unrealized_pnl_inr:+.2f} ₹ | 1$ = ₹{usd_inr:.2f}</div></div>
  <div class="card"><div class="meta">DAILY REALIZED P&L</div><div class="price" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div><div class="meta">Auto-Breaker: -3% | Chandelier Trail ON</div></div>
  <div class="card"><div class="meta">SLOTS / WIN RATE</div><div class="price">{len(state['positions'])}/4 ({win_rate:.0f}%)</div><div class="meta">8-Pair Dual Engine | Risk: 1.5%/trade</div></div>
</div>
<div class="sec">LIVE ACTIVE POSITIONS (CHANDELIER TRAILING)</div>
<div class="grid">{active_html}</div>
<div class="sec">24x7 8-COIN QUANT SCANNER (INR)</div>
<div class="grid">{cards_html}</div>
<div class="sec">EXECUTION & PROFIT HARVEST LOG</div>
<table><thead><tr><th>Time (IST)</th><th>Pair</th><th>Action</th><th>Price (₹)</th><th>P&L (₹)</th></tr></thead><tbody>{rows_html}</tbody></table>
<script>setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("ApexQuant Ultra v3.0 Updated Successfully!")

if __name__ == "__main__":
    main()
