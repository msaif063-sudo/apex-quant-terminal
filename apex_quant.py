import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)
PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "TRX-USD", "DOGE-USD", "LINK-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

# 5x Isolated Futures Cost Constants (Low Friction)
LEVERAGE = 5.0
TAKER_FEE = 0.0004         # 0.04% Futures Taker Fee
SLIPPAGE_RATE = 0.0003     # 0.03% Slippage

def get_usd_inr():
    try:
        fx = yf.download("USDINR=X", period="2d", interval="1h", progress=False)
        if isinstance(fx.columns, pd.MultiIndex):
            fx.columns = fx.columns.get_level_values(0)
        if not fx.empty:
            return float(fx["Close"].squeeze().iloc[-1])
    except Exception:
        pass
    return 92.96

def get_live_news(pair):
    try:
        t = yf.Ticker(pair)
        news = getattr(t, "news", []) or []
        headlines = []
        for item in news[:3]:
            title = item.get("title") or (item.get("content", {}) or {}).get("title", "")
            if title:
                headlines.append(title.strip())
        return headlines
    except Exception:
        return []

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if data.get("version") == "v13_quantum_pro":
                    return data
        except Exception:
            pass
    return {
        "version": "v13_quantum_pro",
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
        "total_fees": 0.0,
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
    vol = df["Volume"].squeeze() if "Volume" in df.columns else pd.Series([1.0]*len(close), index=close.index)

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
    reason: str = Field(description="Max 5 words sharp quant reason")

def quant_fallback_engine(m15, h1, h4):
    """Pure Quantitative Fallback if Gemini API times out or hits quota"""
    bull_15m = m15["ema9"] > m15["ema21"] and m15["rsi"] > 48 and m15["rsi"] < 70
    bull_1h = h1["price"] > h1["ema21"] and h1["macd_hist"] > 0
    bear_15m = m15["ema9"] < m15["ema21"] and m15["rsi"] < 52 and m15["rsi"] > 30
    bear_1h = h1["price"] < h1["ema21"] and h1["macd_hist"] < 0

    if bull_15m and bull_1h and h1["adx"] >= 19:
        return "BUY", 76, "NEUTRAL", "Quant EMA9/21 + MACD Bull"
    elif bear_15m and bear_1h and h1["adx"] >= 19:
        return "SELL", 76, "NEUTRAL", "Quant EMA9/21 + MACD Bear"
    return "HOLD", 50, "NEUTRAL", "Awaiting Momentum Cross"

def get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return quant_fallback_engine(m15, h1, h4)
    news_txt = " | ".join(headlines) if headlines else "No major breaking headlines"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"ApexQuant 5x Futures Desk for {pair}:\n"
            f"BTC Regime: {btc_regime}\n"
            f"4H Macro: Price={h4['price']:.4f}, EMA50={h4['ema50']:.4f}, RSI={h4['rsi']:.1f}\n"
            f"1H Structure: Price={h1['price']:.4f}, EMA21={h1['ema21']:.4f}, ADX={h1['adx']:.1f}, MACD_Hist={h1['macd_hist']:.4f}\n"
            f"15m Entry: Price={m15['price']:.4f}, EMA9={m15['ema9']:.4f}, EMA21={m15['ema21']:.4f}, RSI={m15['rsi']:.1f}, Vol={m15['vol_ratio']:.2f}x\n"
            f"News: {news_txt}\n"
            "Rules for High-Probability Execution:\n"
            "- BUY (Long): 15m EMA9 > EMA21, 1H MACD_Hist > 0, RSI 45-70, ADX >= 19.\n"
            "- SELL (Short): 15m EMA9 < EMA21, 1H MACD_Hist < 0, RSI 30-55, ADX >= 19.\n"
            "- Give confidence 75-92 when 15m and 1H align cleanly. Give HOLD only if flat/choppy."
        )
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.1,
            ),
        )
        data = json.loads(res.text)
        return (
            data.get("action", "HOLD").upper(),
            int(data.get("confidence", 0)),
            data.get("news_sentiment", "NEUTRAL").upper(),
            data.get("reason", "Quantum A+ Setup")
        )
    except Exception:
        return quant_fallback_engine(m15, h1, h4)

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
        state["loss_streak"] = 0

    market_cards = []
    active_cards = []
    unrealized_net_inr = 0.0
    used_margin_inr = 0.0
    now_ts = time.time()
    btc_dumping = False
    btc_regime = "NORMAL"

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

            if pair == "BTC-USD":
                if h1["pct_change"] <= -1.8:
                    btc_dumping = True
                    btc_regime = f"DUMPING ({h1['pct_change']:.2f}%)"
                elif h1["pct_change"] >= 1.5:
                    btc_regime = f"SURGING (+{h1['pct_change']:.2f}%)"

            headlines = get_live_news(pair)
            spot_inr = m15["price"] * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, spot_inr * 0.002)
            atr_pct = (atr_inr / spot_inr) * 100

            pos = state["positions"].get(pair)
            status_text = "SCANNING"

            if pos:
                side = pos.get("side", "LONG")
                margin = pos.get("margin", 15000.0)
                used_margin_inr += margin
                pos.setdefault("peak", spot_inr)
                pos.setdefault("tp1", False)
                pos.setdefault("opened_ts", now_ts)
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0

                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "LONG" else spot_inr * (1 + SLIPPAGE_RATE)
                true_be = pos["entry"] * (1.002 if side == "LONG" else 0.998)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], spot_inr)
                    gross_pnl = (exit_fill - pos["entry"]) * pos["qty"]
                    roe_pct = ((exit_fill - pos["entry"]) / pos["entry"]) * 100 * LEVERAGE
                    chandelier_sl = pos["peak"] - (atr_inr * 1.5)
                    if roe_pct >= 4.0:
                        pos["sl"] = max(pos["sl"], true_be, chandelier_sl)
                    hit_sl = spot_inr <= pos["sl"]
                    tp1_p = pos["entry"] * 1.012
                else:
                    pos["peak"] = min(pos["peak"], spot_inr)
                    gross_pnl = (pos["entry"] - exit_fill) * pos["qty"]
                    roe_pct = ((pos["entry"] - exit_fill) / pos["entry"]) * 100 * LEVERAGE
                    chandelier_sl = pos["peak"] + (atr_inr * 1.5)
                    if roe_pct >= 4.0:
                        pos["sl"] = min(pos["sl"], true_be, chandelier_sl)
                    hit_sl = spot_inr >= pos["sl"]
                    tp1_p = pos["entry"] * 0.988

                exit_val = exit_fill * pos["qty"]
                est_exit_fee = exit_val * TAKER_FEE
                net_unrealized = gross_pnl - est_exit_fee
                unrealized_net_inr += net_unrealized

                # Partial TP1 at +6% ROE (+1.2% spot move)
                if roe_pct >= 6.0 and not pos["tp1"]:
                    book_qty = pos["qty"] * 0.50
                    b_val = exit_fill * book_qty
                    fee = b_val * TAKER_FEE
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    state["loss_streak"] = 0
                    pos["qty"] -= book_qty
                    pos["margin"] *= 0.50
                    pos["sl"] = true_be
                    pos["tp1"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP1 {side} (+6% ROE)", "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})

                stale_exit = (hours_open >= 8.0 and abs(roe_pct) < 2.0)

                if hit_sl or stale_exit:
                    b_val = exit_fill * pos["qty"]
                    fee = b_val * TAKER_FEE
                    realized = ((exit_fill - pos["entry"]) * pos["qty"] if side == "LONG" else (pos["entry"] - exit_fill) * pos["qty"]) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["total_trades"] += 1
                    if realized > 0:
                        state["wins"] += 1
                        state["gross_profit"] += realized
                        state["loss_streak"] = 0
                    else:
                        state["gross_loss"] += abs(realized)
                        state["cooldown"][pair] = now_ts + 2700  # 45 min cooldown
                        state["loss_streak"] += 1
                        if state["loss_streak"] >= 3:
                            state["global_pause_until"] = now_ts + 7200
                    exit_tag = "TIME EXIT" if stale_exit and not hit_sl else f"EXIT {side}"
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": exit_tag, "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"{side} ({roe_pct:+.1f}% ROE)"
                    active_cards.append({
                        "pair": label,
                        "side": side,
                        "margin": pos["margin"],
                        "entry": pos["entry"],
                        "sl": pos["sl"],
                        "tp1": tp1_p,
                        "pnl": net_unrealized,
                        "roe": roe_pct,
                        "reason": pos.get("reason", "5x Quantum Pro")
                    })
            else:
                cd_until = state["cooldown"].get(pair, 0)
                dynamic_breaker = -(state["capital"] * 0.035)

                if state["daily_pnl"] <= dynamic_breaker:
                    status_text = "DAILY BREAKER"
                elif now_ts < state["global_pause_until"]:
                    status_text = "STREAK SHIELD 2H"
                elif now_ts < cd_until:
                    status_text = "COOLDOWN 45M"
                elif m15["spike_ratio"] >= 3.5:
                    status_text = "VOLATILITY SPIKE"
                elif h1["adx"] < 19:
                    status_text = f"LOW TREND (ADX {h1['adx']:.0f})"
                elif (atr_pct * 3.0) < 0.35:
                    status_text = "DEAD VOLATILITY"
                else:
                    action, conf, n_sent, reason = get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime)
                    margin_alloc = min(state["capital"] * 0.25, 25000.0)
                    notional_inr = margin_alloc * LEVERAGE
                    sl_dist = atr_inr * 1.5

                    if action == "BUY" and conf >= 72 and len(state["positions"]) < 3:
                        if btc_dumping and pair != "BTC-USD":
                            status_text = "BTC DUMP GUARD"
                        else:
                            entry_fill = spot_inr * (1 + SLIPPAGE_RATE)
                            qty = notional_inr / entry_fill
                            entry_fee = notional_inr * TAKER_FEE
                            state["capital"] -= entry_fee
                            state["daily_pnl"] -= entry_fee
                            state["total_fees"] += entry_fee
                            used_margin_inr += margin_alloc
                            sl_price = entry_fill - sl_dist
                            state["positions"][pair] = {
                                "side": "LONG", "margin": margin_alloc, "entry": entry_fill,
                                "peak": entry_fill, "qty": qty, "sl": sl_price,
                                "tp1": False, "opened_ts": now_ts, "reason": reason
                            }
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN LONG 5x ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                            status_text = f"ACTIVE LONG ({conf}%)"
                            active_cards.append({"pair": label, "side": "LONG", "margin": margin_alloc, "entry": entry_fill, "sl": sl_price, "tp1": entry_fill*1.012, "pnl": -entry_fee, "roe": 0.0, "reason": reason})
                    elif action == "SELL" and conf >= 72 and len(state["positions"]) < 3:
                        entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                        qty = notional_inr / entry_fill
                        entry_fee = notional_inr * TAKER_FEE
                        state["capital"] -= entry_fee
                        state["daily_pnl"] -= entry_fee
                        state["total_fees"] += entry_fee
                        used_margin_inr += margin_alloc
                        sl_price = entry_fill + sl_dist
                        state["positions"][pair] = {
                            "side": "SHORT", "margin": margin_alloc, "entry": entry_fill,
                            "peak": entry_fill, "qty": qty, "sl": sl_price,
                            "tp1": False, "opened_ts": now_ts, "reason": reason
                        }
                        log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN SHORT 5x ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                        status_text = f"ACTIVE SHORT ({conf}%)"
                        active_cards.append({"pair": label, "side": "SHORT", "margin": margin_alloc, "entry": entry_fill, "sl": sl_price, "tp1": entry_fill*0.988, "pnl": -entry_fee, "roe": 0.0, "reason": reason})
                    else:
                        status_text = f"{action} ({conf}%) | {reason[:16]}"

            market_cards.append({
                "pair": label,
                "price": spot_inr,
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "vol": round(m15["vol_ratio"], 1),
                "trend": "BULL" if m15["ema9"] > m15["ema21"] else "BEAR",
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"pair": label, "price": 0, "rsi": 0, "adx": 0, "vol": 0, "trend": "ERR", "status": str(e)[:20]})

    equity = state["capital"] + unrealized_net_inr
    free_wallet = max(state["capital"] - used_margin_inr, 0.0)
    state["peak_equity"] = max(state["peak_equity"], equity)
    state["equity_history"].append(round(equity, 2))
    state["equity_history"] = state["equity_history"][-60:]
    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    profit_factor = (state["gross_profit"] / max(state["gross_loss"], 1.0)) if state["gross_profit"] > 0 else 0.0
    net_roi = ((equity - 100000.0) / 100000.0) * 100

    active_html = ""
    if active_cards:
        for a in active_cards:
            scol = "#00ff9d" if a["side"] == "LONG" else "#f59e0b"
            pcol = "#00ff9d" if a["pnl"] >= 0 else "#ff4d6d"
            active_html += f"""
            <div class="card" style="border-color:{scol}">
                <div class="row"><b>{a['pair']}</b><span style="color:{scol};font-weight:800">{a['side']} 5x</span></div>
                <div class="price" style="color:{pcol}">{a['pnl']:+.2f} ₹ ({a['roe']:+.1f}% ROE)</div>
                <div class="meta">Margin: ₹{a['margin']:,.0f} | Entry: ₹{a['entry']:,.2f}</div>
                <div class="meta" style="color:#38bdf8">SL: ₹{a['sl']:,.2f} | TP1: ₹{a['tp1']:,.2f}</div>
                <div class="badge">{a['reason']}</div>
            </div>"""
    else:
        active_html = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:12px">Scanning Top-8 INR Pairs (ADX &ge; 19, Conf &ge; 72%, Quant Fallback Ready)...</div>'

    cards_html = ""
    for c in market_cards:
        t_col = "#00ff9d" if c["trend"] == "BULL" else "#ff4d6d"
        cards_html += f"""
        <div class="card">
            <div class="row"><b>{c['pair']}</b><span style="color:{t_col};font-size:11px;font-weight:700">{c['trend']}</span></div>
            <div class="price">{fmt_inr(c['price'])}</div>
            <div class="meta">RSI: {c['rsi']} | ADX: {c['adx']} | Vol: {c['vol']}x</div>
            <div class="badge">{c['status']}</div>
        </div>"""

    rows_html = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
            rows_html += f"<tr><td>{r['time']}</td><td><b>{r['pair']}</b></td><td>{r['side']}</td><td>₹{r['price']:,.2f}</td><td style='color:{c}'>{r['pnl']:+.2f} ₹</td></tr>"
    if not rows_html:
        rows_html = "<tr><td colspan='5' style='text-align:center;color:#64748b'>Awaiting next 5m scan signal...</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<meta http-equiv="refresh" content="60">
<title>SAIF'S APEXQUANT // v13.0_quantum_pro</title>
<style>
body{{background:#05080f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:14px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:12px;margin-bottom:14px}}
.title{{font-size:16px;font-weight:900;color:#00ff9d;letter-spacing:0.5px}}
.sub{{font-size:10px;color:#38bdf8;margin-top:3px}}
.clock{{font-size:11px;color:#e2e8f0;background:#0f172a;padding:6px 10px;border-radius:8px;border:1px solid #1e293b}}
.sec{{font-size:11px;font-weight:700;color:#38bdf8;letter-spacing:1px;margin:14px 0 8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:14px}}
.card{{background:#0b111e;border:1px solid #1e293b;border-radius:12px;padding:12px}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:4px}}
.price{{font-size:18px;font-weight:800;color:#fff;margin:4px 0}}
.meta{{font-size:11px;color:#94a3b8;margin-bottom:4px}}
.badge{{display:inline-block;font-size:10px;font-weight:700;padding:4px 8px;border-radius:6px;background:#162032;color:#38bdf8;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#0b111e;border-radius:12px;overflow:hidden;font-size:11px}}
th,td{{padding:8px;text-align:left;border-bottom:1px solid #1e293b}}
th{{color:#94a3b8;background:#070b14}}
</style>
</head>
<body>
<div class="header">
  <div>
    <div class="title">SAIF'S APEXQUANT // v13.0_quantum_pro</div>
    <div class="sub">{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')} • 5x ISOLATED • 0.04% FEE • AUTO-QUANT</div>
  </div>
  <div class="clock" id="clk">{now_ist.strftime('%I:%M:%S %p IST')}</div>
</div>
<div class="grid">
  <div class="card"><div class="meta">TOTAL PORTFOLIO EQUITY ({net_roi:+.2f}%)</div><div class="price" style="color:#00ff9d">{fmt_inr(equity)}</div><div class="meta">Unrealized: {unrealized_net_inr:+.2f} ₹ | 1$ = ₹{usd_inr:.2f}</div></div>
  <div class="card"><div class="meta">WALLET & TRADE ALLOCATION</div><div class="meta" style="color:#f59e0b;font-weight:700">In Trades: {fmt_inr(used_margin_inr)}</div><div class="meta" style="color:#00ff9d;font-weight:700">Free Wallet: {fmt_inr(free_wallet)}</div><div class="meta">Leverage: 5x Isolated | Slots: {len(state['positions'])}/3</div></div>
  <div class="card"><div class="meta">DAILY NET P&L (0% TDS)</div><div class="price" style="color:{'#00ff9d' if state['daily_pnl']>=0 else '#ff4d6d'}">{state['daily_pnl']:+.2f} ₹</div><div class="meta">BTC: {btc_regime} | Fees: ₹{state['total_fees']:.2f}</div></div>
  <div class="card"><div class="meta">WIN RATE / PF ({state['total_trades']} trades)</div><div class="price">{win_rate:.0f}% / {profit_factor:.2f}x</div><div class="meta">Auto-Sync • Every 5 Mins</div></div>
</div>
<div class="sec">LIVE CANDLESTICK CHART (BTC/USDT REAL-TIME)</div>
<div class="card" style="padding:0;overflow:hidden;height:280px;margin-bottom:14px">
  <iframe src="https://s.tradingview.com/widgetembed/?symbol=BINANCE%3ABTCUSDT&interval=15&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0" style="width:100%;height:100%;border:0"></iframe>
</div>
<div class="sec">ACTIVE TRADES (MARGIN, 5X LEVERAGE, SL RISK & TP)</div>
<div class="grid">{active_html}</div>
<div class="sec">24x7 QUANTUM SCANNER (LIVE STATUS)</div>
<div class="grid">{cards_html}</div>
<div class="sec">EXECUTION LEDGER</div>
<table><thead><tr><th>Time (IST)</th><th>Pair</th><th>Action</th><th>Fill (₹)</th><th>Net P&L</th></tr></thead><tbody>{rows_html}</tbody></table>
<script>setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("ApexQuant v13.0 Quantum Pro Updated Successfully!")

if __name__ == "__main__":
    main()
