import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)
PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"]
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
    return 84.50

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("currency") == "INR":
                    return data
        except Exception:
            pass
    return {
        "currency": "INR",
        "capital": 100000.0,
        "positions": {},
        "daily_pnl": 0.0,
        "last_day": now_ist.strftime("%Y-%m-%d"),
        "cooldown": {}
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
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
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
    return {
        "price": float(close.iloc[-1]),
        "ema9": float(ema9.iloc[-1]),
        "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "rsi": float(rsi.iloc[-1]),
        "atr": float(atr.iloc[-1]),
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0
    }

class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confidence 0 to 100")
    reason: str = Field(description="Short institutional rationale")

def get_ai_verdict(pair, m15, h1, h4):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "HOLD", 0, "Missing API Key"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Analyze {pair} crypto institutional setup:\n"
            f"4H Trend: Price={h4['price']:.2f}, EMA50={h4['ema50']:.2f}, RSI={h4['rsi']:.1f}\n"
            f"1H Trend: Price={h1['price']:.2f}, EMA21={h1['ema21']:.2f}, ADX={h1['adx']:.1f}\n"
            f"15m Entry: Price={m15['price']:.2f}, EMA9={m15['ema9']:.2f}, EMA21={m15['ema21']:.2f}, RSI={m15['rsi']:.1f}\n"
            "Rules: Only BUY if 4H & 1H bullish and ADX >= 22. Only SELL if bearish. Otherwise HOLD."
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
        return data.get("action", "HOLD").upper(), int(data.get("confidence", 0)), data.get("reason", "")
    except Exception as e:
        return "HOLD", 0, f"AI Fallback: {str(e)[:40]}"

def log_trade(row):
    df = pd.DataFrame([row])
    header = not os.path.exists(CSV_FILE)
    df.to_csv(CSV_FILE, mode="a", header=header, index=False)

def fmt_inr(val):
    return f"₹{val:,.2f}"

def main():
    usd_inr = get_usd_inr()
    state = load_state()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"] = 0.0
        state["last_day"] = today

    market_cards = []
    unrealized_pnl_inr = 0.0

    for pair in PAIRS:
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

            price_usd = m15["price"]
            price_inr = price_usd * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, price_inr * 0.003)

            pos = state["positions"].get(pair)
            status_text = "SCANNING"
            if pos:
                pnl_inr = (price_inr - pos["entry"]) * pos["qty"]
                pct = ((price_inr - pos["entry"]) / pos["entry"]) * 100
                unrealized_pnl_inr += pnl_inr
                if pct >= 2.0 and not pos.get("partial_booked"):
                    half_qty = pos["qty"] * 0.5
                    realized = (price_inr - pos["entry"]) * half_qty
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    pos["qty"] -= half_qty
                    pos["sl"] = pos["entry"]
                    pos["partial_booked"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": pair.replace("-USD", "/INR"), "side": "PARTIAL +2%", "price": round(price_inr, 2), "pnl": round(realized, 2)})
                elif pct >= 1.0 and pos["sl"] < pos["entry"]:
                    pos["sl"] = pos["entry"]
                if price_inr <= pos["sl"]:
                    realized = (price_inr - pos["entry"]) * pos["qty"]
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": pair.replace("-USD", "/INR"), "side": "EXIT SL/TSL", "price": round(price_inr, 2), "pnl": round(realized, 2)})
                    del state["positions"][pair]
                    if realized < 0:
                        state["cooldown"][pair] = time.time() + 7200
                    status_text = "CLOSED"
                else:
                    status_text = f"LONG ({pct:+.2f}%)"
            else:
                cd_until = state["cooldown"].get(pair, 0)
                if state["daily_pnl"] <= -3000.0:
                    status_text = "CIRCUIT BREAKER"
                elif time.time() < cd_until:
                    status_text = "COOLDOWN 2H"
                elif h1["adx"] < 22:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                else:
                    action, conf, reason = get_ai_verdict(pair, m15, h1, h4)
                    if action == "BUY" and conf >= 75 and len(state["positions"]) < 3:
                        risk_inr = 1500.0
                        sl_dist = atr_inr * 1.5
                        qty = min((risk_inr / sl_dist), (state["capital"] * 0.3) / price_inr)
                        state["positions"][pair] = {"entry": price_inr, "qty": qty, "sl": price_inr - sl_dist, "partial_booked": False}
                        log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": pair.replace("-USD", "/INR"), "side": "BUY LONG", "price": round(price_inr, 2), "pnl": 0.0})
                        status_text = "NEW LONG"
                    else:
                        status_text = f"{action} ({conf}%)"

            market_cards.append({
                "pair": pair.replace("-USD", "/INR"),
                "price": price_inr,
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "trend": "BULLISH" if h4["price"] > h4["ema50"] else "BEARISH",
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"pair": pair.replace("-USD", "/INR"), "price": 0, "rsi": 0, "adx": 0, "trend": "ERR", "status": str(e)[:25]})

    save_state(state)
    equity = state["capital"] + unrealized_pnl_inr
    rows_html = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(10).iloc[::-1]
        for _, r in tdf.iterrows():
            c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
            rows_html += f"<tr><td>{r['time']}</td><td><b>{r['pair']}</b></td><td>{r['side']}</td><td>₹{r['price']:,.2f}</td><td style='color:{c}'>{r['pnl']:+.2f} ₹</td></tr>"
    if not rows_html:
        rows_html = "<tr><td colspan='5' style='text-align:center;color:#64748b'>Awaiting high-confluence institutional setup (ADX &ge; 22)...</td></tr>"

    cards_html = ""
    for c in market_cards:
        t_col = "#00ff9d" if c["trend"] == "BULLISH" else "#ff4d6d"
        cards_html += f"""
        <div class="card">
            <div class="row"><b>{c['pair']}</b><span style="color:{t_col};font-size:12px">{c['trend']}</span></div>
            <div class="price">{fmt_inr(c['price'])}</div>
            <div class="meta">RSI: {c['rsi']} | ADX: {c['adx']}</div>
            <div class="badge">{c['status']}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta http-equiv="refresh" content="60">
<title>ApexQuant 24x7 INR Terminal</title>
<style>
body{{background:#060913;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:16px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:16px}}
.title{{font-size:18px;font-weight:800;color:#38bdf8;letter-spacing:1px}}
.clock{{font-size:13px;color:#00ff9d;background:#0f172a;padding:6px 10px;border-radius:8px;border:1px solid #1e293b}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px;margin-bottom:18px}}
.card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:14px}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}}
.price{{font-size:19px;font-weight:700;color:#fff;margin:4px 0}}
.meta{{font-size:11px;color:#94a3b8;margin-bottom:8px}}
.badge{{display:inline-block;font-size:11px;font-weight:700;padding:4px 8px;border-radius:6px;background:#1e293b;color:#38bdf8}}
table{{width:100%;border-collapse:collapse;background:#0f172a;border-radius:12px;overflow:hidden;font-size:12px}}
th,td{{padding:10px;text-align:left;border-bottom:1px solid #1e293b}}
th{{color:#94a3b8;background:#0b1120}}
</style>
</head>
<body>
<div class="header">
  <div class="title">APEXQUANT // INR</div>
  <div class="clock" id="clk">{now_ist.strftime('%H:%M:%S IST')}</div>
</div>
<div class="grid">
  <div class="card"><div class="meta">PORTFOLIO EQUITY</div><div class="price" style="color:#00ff9d">{fmt_inr(equity)}</div><div class="meta">Base: ₹1,00,000.00</div></div>
  <div class="card"><div class="meta">DAILY P&L</div><div class="price" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div><div class="meta">Breaker: -₹3,000 | 1$ = ₹{usd_inr:.2f}</div></div>
  <div class="card"><div class="meta">ACTIVE TRADES</div><div class="price">{len(state['positions'])} / 3</div><div class="meta">Risk Cap: ₹1,500/trade</div></div>
</div>
<div class="grid">{cards_html}</div>
<table><thead><tr><th>Time (IST)</th><th>Pair</th><th>Action</th><th>Price (₹)</th><th>P&L (₹)</th></tr></thead><tbody>{rows_html}</tbody></table>
<script>setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("ApexQuant INR Terminal Updated Successfully!")

if __name__ == "__main__":
    main()
