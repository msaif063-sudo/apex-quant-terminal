import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)

# Exact 6 CoinDCX Futures Pairs
PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "TRX-USD", "XRP-USD", "BNB-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

# CoinDCX Futures Fee Structure (0.04% Futures Fee, 0% TDS)
LEVERAGE = 5.0
EFFECTIVE_FEE = 0.0004      # Exact 0.04% Futures Fee per side
SLIPPAGE_RATE = 0.00025     # 0.025% Orderbook Slippage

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
                for k in list(data.get("positions", {}).keys()):
                    if k not in PAIRS:
                        data["positions"].pop(k, None)
                data["version"] = "v18_fixed_pro"
                return data
        except Exception:
            pass
    return {
        "version": "v18_fixed_pro",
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
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float((high.iloc[-1] - low.iloc[-1]))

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
        "pct_change": pct_1h
    }

class TradeSignal(BaseModel):
    action: str = Field(description="BUY, SELL, or HOLD")
    confidence: int = Field(description="Confidence 0 to 100")
    news_sentiment: str = Field(description="BULLISH, BEARISH, or NEUTRAL")
    reason: str = Field(description="Max 4 words sharp futures setup reason")

def quant_mtf_engine(m15, h1, h4):
    bull_15m = m15["ema9"] > m15["ema21"] and 42 <= m15["rsi"] <= 74
    bull_1h = h1["price"] > h1["ema21"] and h1["macd_hist"] > 0
    bear_15m = m15["ema9"] < m15["ema21"] and 26 <= m15["rsi"] <= 58
    bear_1h = h1["price"] < h1["ema21"] and h1["macd_hist"] < 0

    if bull_15m and bull_1h and h1["adx"] >= 18:
        conf = 88 if h4["price"] > h4["ema50"] else 80
        return "BUY", conf, "BULLISH", "4H+1H+15m Bull Align"
    elif bear_15m and bear_1h and h1["adx"] >= 18:
        conf = 88 if h4["price"] < h4["ema50"] else 80
        return "SELL", conf, "BEARISH", "4H+1H+15m Bear Align"
    return "HOLD", 52, "NEUTRAL", "Awaiting MTF Cross"

def get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return quant_mtf_engine(m15, h1, h4)
    news_txt = " | ".join(headlines) if headlines else "No breaking headlines"
    try:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"CoinDCX 5x Futures Desk (0.04% Fee, INR) for {pair} (BTC: {btc_regime}):\n"
            f"4H Macro: Price={h4['price']:.4f}, EMA50={h4['ema50']:.4f}, RSI={h4['rsi']:.1f}\n"
            f"1H Structure: Price={h1['price']:.4f}, EMA21={h1['ema21']:.4f}, ADX={h1['adx']:.1f}, MACD={h1['macd_hist']:.4f}\n"
            f"15m Entry: Price={m15['price']:.4f}, EMA9={m15['ema9']:.4f}, EMA21={m15['ema21']:.4f}, RSI={m15['rsi']:.1f}\n"
            f"News: {news_txt}\n"
            "Rules: BUY if 15m EMA9>EMA21 & 1H MACD>0 & ADX>=18. SELL if 15m EMA9<EMA21 & 1H MACD<0 & ADX>=18. Confidence 78-94 on clean setup."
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
        act = data.get("action", "HOLD").upper()
        conf = int(data.get("confidence", 0))
        if act == "HOLD":
            return quant_mtf_engine(m15, h1, h4)
        return act, conf, data.get("news_sentiment", "NEUTRAL").upper(), data.get("reason", "MTF A+ Setup")
    except Exception:
        return quant_mtf_engine(m15, h1, h4)

def log_trade(row):
    df = pd.DataFrame([row])
    header = not os.path.exists(CSV_FILE)
    df.to_csv(CSV_FILE, mode="a", header=header, index=False)

def main():
    usd_inr = get_usd_inr()
    state = load_state()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"] = 0.0
        state["last_day"] = today
        state["loss_streak"] = 0

    market_cards = []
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
                if h1["pct_change"] <= -1.8:
                    btc_dumping = True
                    btc_regime = f"DUMPING ({h1['pct_change']:.2f}%)"
                elif h1["pct_change"] >= 1.5:
                    btc_regime = f"SURGING (+{h1['pct_change']:.2f}%)"

            t_4h = "BULL" if h4["price"] >= h4["ema50"] else "BEAR"
            t_1h = "BULL" if h1["price"] >= h1["ema21"] else "BEAR"
            t_15m = "BULL" if m15["ema9"] >= m15["ema21"] else "BEAR"
            overall_bias = "BULLISH" if (t_4h == "BULL" and t_1h == "BULL") else ("BEARISH" if (t_4h == "BEAR" and t_1h == "BEAR") else ("BULLISH" if t_15m == "BULL" else "BEARISH"))

            headlines = get_live_news(pair)
            spot_inr = m15["price"] * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, spot_inr * 0.0025)
            atr_pct = (atr_inr / spot_inr) * 100

            pos = state["positions"].get(pair)
            status_text = "SCANNING"

            if pos:
                side = pos.get("side", "LONG")
                pos.setdefault("peak", spot_inr)
                pos.setdefault("tp1_done", False)
                pos.setdefault("tp2_done", False)
                pos.setdefault("opened_ts", now_ts)
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0

                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "LONG" else spot_inr * (1 + SLIPPAGE_RATE)
                zero_loss_be = pos["entry"] * (1.0014 if side == "LONG" else 0.9986)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], spot_inr)
                    roe_pct = ((exit_fill - pos["entry"]) / pos["entry"]) * 100 * LEVERAGE
                    chandelier_sl = pos["peak"] - (atr_inr * 1.4)
                    if roe_pct >= 2.5:
                        pos["sl"] = max(pos["sl"], zero_loss_be, chandelier_sl)
                    hit_sl = spot_inr <= pos["sl"]
                else:
                    pos["peak"] = min(pos["peak"], spot_inr)
                    roe_pct = ((pos["entry"] - exit_fill) / pos["entry"]) * 100 * LEVERAGE
                    chandelier_sl = pos["peak"] + (atr_inr * 1.4)
                    if roe_pct >= 2.5:
                        pos["sl"] = min(pos["sl"], zero_loss_be, chandelier_sl)
                    hit_sl = spot_inr >= pos["sl"]

                if roe_pct >= 5.0 and not pos["tp1_done"]:
                    book_qty = pos["qty"] * 0.40
                    fee = (exit_fill * book_qty) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    pos["qty"] -= book_qty
                    pos["margin"] *= 0.60
                    pos["sl"] = zero_loss_be
                    pos["tp1_done"] = True
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"TP1 BOOK 40% ({side})", "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})

                stale_exit = (hours_open >= 6.0 and abs(roe_pct) < 1.5)

                if hit_sl or stale_exit:
                    fee = (exit_fill * pos["qty"]) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * pos["qty"] if side == "LONG" else (pos["entry"] - exit_fill) * pos["qty"]) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["total_trades"] += 1
                    if realized > 0:
                        state["wins"] += 1
                        state["gross_profit"] += realized
                    else:
                        state["gross_loss"] += abs(realized)
                        state["cooldown"][pair] = now_ts + 1800
                    exit_tag = "TIME EXIT" if stale_exit and not hit_sl else ("PROFIT LOCK EXIT" if realized > 0 else "SL SHIELD EXIT")
                    log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"{exit_tag} {side}", "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"ACTIVE {side} 5x"
            else:
                cd_until = state["cooldown"].get(pair, 0)
                if now_ts < cd_until:
                    status_text = "COOLDOWN 30M"
                elif h1["adx"] < 18:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                elif (atr_pct * 3.0) < 0.28:
                    status_text = "LOW VOLATILITY"
                else:
                    action, conf, _, reason = get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime)
                    margin_alloc = min(state["capital"] * 0.20, 20000.0)
                    notional_inr = margin_alloc * LEVERAGE
                    sl_dist = atr_inr * 1.35
                    tp1_p = spot_inr * (1.010 if action == "BUY" else 0.990)

                    if action == "BUY" and conf >= 72 and len(state["positions"]) < 3:
                        if btc_dumping and pair != "BTC-USD":
                            status_text = "BTC DUMP GUARD"
                        else:
                            entry_fill = spot_inr * (1 + SLIPPAGE_RATE)
                            qty = notional_inr / entry_fill
                            entry_fee = notional_inr * EFFECTIVE_FEE
                            state["capital"] -= entry_fee
                            state["daily_pnl"] -= entry_fee
                            state["total_fees"] += entry_fee
                            state["positions"][pair] = {
                                "id": f"{pair}_{int(now_ts)}",
                                "pair": pair, "sym": sym, "label": label,
                                "side": "LONG", "margin": margin_alloc, "entry": entry_fill,
                                "peak": entry_fill, "qty": qty,
                                "sl": entry_fill - sl_dist, "tp1": tp1_p,
                                "tp1_done": False, "tp2_done": False,
                                "opened_ts": now_ts, "reason": reason
                            }
                            log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN LONG 5x ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                            status_text = f"ACTIVE LONG ({conf}%)"
                    elif action == "SELL" and conf >= 72 and len(state["positions"]) < 3:
                        entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                        qty = notional_inr / entry_fill
                        entry_fee = notional_inr * EFFECTIVE_FEE
                        state["capital"] -= entry_fee
                        state["daily_pnl"] -= entry_fee
                        state["total_fees"] += entry_fee
                        state["positions"][pair] = {
                            "id": f"{pair}_{int(now_ts)}",
                            "pair": pair, "sym": sym, "label": label,
                            "side": "SHORT", "margin": margin_alloc, "entry": entry_fill,
                            "peak": entry_fill, "qty": qty,
                            "sl": entry_fill + sl_dist, "tp1": tp1_p,
                            "tp1_done": False, "tp2_done": False,
                            "opened_ts": now_ts, "reason": reason
                        }
                        log_trade({"time": now_ist.strftime("%Y-%m-%d %H:%M"), "pair": label, "side": f"OPEN SHORT 5x ({conf}%)", "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                        status_text = f"ACTIVE SHORT ({conf}%)"
                    else:
                        status_text = f"{action} ({conf}%) • {reason}"

            market_cards.append({
                "pair": pair, "sym": sym, "label": label,
                "price": round(spot_inr, 4),
                "rsi": round(m15["rsi"], 1),
                "adx": round(h1["adx"], 1),
                "macd": round(h1["macd_hist"], 2),
                "t4h": t_4h, "t1h": t_1h, "t15m": t_15m,
                "bias": overall_bias,
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"pair": pair, "sym": sym, "label": label, "price": 0, "rsi": 0, "adx": 0, "macd": 0, "t4h": "-", "t1h": "-", "t15m": "-", "bias": "ERR", "status": str(e)[:18]})

    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    profit_factor = (state["gross_profit"] / max(state["gross_loss"], 1.0)) if state["gross_profit"] > 0 else 0.0

    server_logs = []
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            server_logs.append({
                "time": str(r["time"]),
                "pair": str(r["pair"]),
                "side": str(r["side"]),
                "price": f"{float(r['price']):,.2f}",
                "fee": f"{float(r.get('fees', 0.0)):.2f}",
                "pnl": f"{float(r['pnl']):.2f}"
            })

    boot_payload = json.dumps({
        "usd_inr": usd_inr,
        "capital": state["capital"],
        "daily_pnl": state["daily_pnl"],
        "total_fees": state["total_fees"],
        "wins": state["wins"],
        "total_trades": state["total_trades"],
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "btc_regime": btc_regime,
        "positions": state["positions"],
        "cards": market_cards,
        "server_logs": server_logs,
        "sync_ts": int(now_ts * 1000)
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0,viewport-fit=cover">
<title>SAIF'S APEXQUANT // v18.0_fixed_pro</title>
<style>
*{{box-sizing:border-box}}
body{{background:#05080f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:env(safe-area-inset-top, 12px) 10px 14px 10px;overflow-x:hidden}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:12px;gap:6px}}
.title{{font-size:14px;font-weight:900;color:#00ff9d;letter-spacing:0.3px}}
.sub{{font-size:9.5px;color:#38bdf8;margin-top:3px;display:flex;align-items:center;gap:5px}}
.dot{{width:8px;height:8px;border-radius:50%;background:#00ff9d;display:inline-block;box-shadow:0 0 8px #00ff9d;animation:pulse 0.8s infinite}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:0.25}}}}
.hdr-right{{display:flex;align-items:center;gap:5px}}
.clock{{font-size:9.5px;color:#e2e8f0;background:#0f172a;padding:5px 7px;border-radius:8px;border:1px solid #1e293b;text-align:center;line-height:1.2}}
.sync-btn{{background:#00ff9d;color:#05080f;border:none;border-radius:8px;padding:6px 9px;font-size:10px;font-weight:900;cursor:pointer;display:flex;flex-direction:column;align-items:center;line-height:1.1;box-shadow:0 0 12px #00ff9d44}}
.sync-btn:active{{transform:scale(0.94)}}
.sec{{font-size:10px;font-weight:800;color:#38bdf8;letter-spacing:0.5px;margin:12px 0 8px;display:flex;justify-content:space-between;align-items:center}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:12px}}
.card{{background:#0b111e;border:1px solid #1e293b;border-radius:12px;padding:10px;min-width:0;overflow:hidden;transition:border-color 0.12s,transform 0.1s;cursor:pointer}}
.card:active{{transform:scale(0.98)}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:4px}}
.price{{font-size:15.5px;font-weight:800;color:#fff;margin:3px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.flash-up{{color:#00ff9d !important}}
.flash-dn{{color:#ff4d6d !important}}
.meta{{font-size:9.5px;color:#94a3b8;margin-bottom:3px;line-height:1.35;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mtf-bar{{display:flex;gap:3px;margin:4px 0;flex-wrap:wrap}}
.mtf-pill{{font-size:8.5px;font-weight:800;padding:2px 4px;border-radius:4px;background:#0f172a;border:1px solid #1e293b}}
.bull-p{{color:#00ff9d;border-color:#00ff9d44}}
.bear-p{{color:#ff4d6d;border-color:#ff4d6d44}}
.badge{{display:block;font-size:9px;font-weight:700;padding:4px 6px;border-radius:6px;background:#162032;color:#38bdf8;margin-top:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.lock-tag{{display:inline-block;background:#00ff9d22;color:#00ff9d;border:1px solid #00ff9d55;font-size:8px;font-weight:800;padding:1px 4px;border-radius:4px;margin-left:2px}}
.tabs{{display:flex;gap:5px;overflow-x:auto;padding-bottom:6px;margin-bottom:6px}}
.tab-btn{{background:#0f172a;color:#94a3b8;border:1px solid #1e293b;border-radius:8px;padding:5px 8px;font-size:10px;font-weight:800;cursor:pointer;white-space:nowrap}}
.tab-btn.active{{background:#00ff9d;color:#05080f;border-color:#00ff9d}}
.tf-btn{{background:#0f172a;color:#38bdf8;border:1px solid #1e293b;border-radius:6px;padding:4px 7px;font-size:9.5px;font-weight:800;cursor:pointer}}
.tf-btn.active{{background:#38bdf8;color:#05080f;border-color:#38bdf8}}
.close-btn{{margin-top:6px;width:100%;background:#1e1b2e;color:#ff4d6d;border:1px solid #ff4d6d55;border-radius:6px;padding:6px;font-size:9.5px;font-weight:800;cursor:pointer}}
.tbl-wrap{{width:100%;overflow-x:auto;border-radius:12px;border:1px solid #1e293b}}
table{{width:100%;border-collapse:collapse;background:#0b111e;font-size:10px}}
th,td{{padding:7px 5px;text-align:left;border-bottom:1px solid #1e293b;white-space:nowrap}}
th{{color:#94a3b8;background:#070b14}}
</style>
</head>
<body>
<div class="header">
  <div>
    <div class="title">SAIF'S APEXQUANT // v18.0_pro</div>
    <div class="sub"><span class="dot" id="ws-dot"></span><span id="ws-status">MUTEX LOCK ACTIVE • 0.04% FEE</span></div>
  </div>
  <div class="hdr-right">
    <div class="clock" id="clk">{now_ist.strftime('%I:%M:%S %p')}<br>IST</div>
    <button class="sync-btn" onclick="hardRefreshSystem()"><span>↻</span><span>SYNC</span></button>
  </div>
</div>

<div class="grid">
  <div class="card" style="cursor:default">
    <div class="meta">TOTAL INR EQUITY (<span id="net-roi">+0.00%</span>)</div>
    <div class="price" style="color:#00ff9d" id="total-eq">₹{state['capital']:,.2f}</div>
    <div class="meta">Unrealized: <span id="unr-pnl">+0.00 ₹</span></div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">INR FUTURES MARGIN</div>
    <div class="meta" style="color:#f59e0b;font-weight:700">In Trades: <span id="used-margin">₹0.00</span></div>
    <div class="meta" style="color:#00ff9d;font-weight:700">Free Wallet: <span id="free-wallet">₹{state['capital']:,.2f}</span></div>
    <div class="meta">5x Isolated | Slots: <span id="slot-count">0/3</span></div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">DAILY NET P&L (0.04% FEE)</div>
    <div class="price" id="daily-pnl">{state['daily_pnl']:+.2f} ₹</div>
    <div class="meta">BTC: {btc_regime}</div>
  </div>
  <div class="card" style="cursor:default">
    <div class="meta">WIN RATE / PF (<span id="trade-count">{state['total_trades']}</span> trades)</div>
    <div class="price" id="wr-pf">{win_rate:.0f}% / {profit_factor:.2f}x</div>
    <div class="meta" style="color:#00ff9d" id="tick-badge">LTE Live • Tick #0</div>
  </div>
</div>

<div class="sec">
  <span>INR LIVE CHART (<span id="active-chart-lbl">BTC/INR • 15m</span>)</span>
  <div style="display:flex;gap:4px">
    <button class="tf-btn active" id="tf-15" onclick="switchTF('15', '15m')">15m</button>
    <button class="tf-btn" id="tf-60" onclick="switchTF('60', '1H')">1H</button>
    <button class="tf-btn" id="tf-240" onclick="switchTF('240', '4H')">4H</button>
  </div>
</div>
<div class="tabs" id="chart-tabs">
  <button class="tab-btn active" onclick="switchChart('BTC')">BTC/INR</button>
  <button class="tab-btn" onclick="switchChart('ETH')">ETH/INR</button>
  <button class="tab-btn" onclick="switchChart('SOL')">SOL/INR</button>
  <button class="tab-btn" onclick="switchChart('TRX')">TRX/INR</button>
  <button class="tab-btn" onclick="switchChart('XRP')">XRP/INR</button>
  <button class="tab-btn" onclick="switchChart('BNB')">BNB/INR</button>
</div>
<div class="card" style="padding:0;overflow:hidden;height:270px;margin-bottom:12px;cursor:default">
  <iframe id="tv-frame" src="https://s.tradingview.com/widgetembed/?symbol=BINANCE%3ABTCUSDT*FX_IDC%3AUSDINR&interval=15&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0" style="width:100%;height:100%;border:0"></iframe>
</div>

<div class="sec"><span>ACTIVE 5X INR TRADES</span><span style="font-size:9px;color:#00ff9d">SINGLE-EXEC LOCKED</span></div>
<div class="grid" id="active-grid"></div>

<div class="sec"><span>4H • 1H • 15m INR SCANNER</span><span style="font-size:9px;color:#94a3b8">BULL/BEAR LIVE</span></div>
<div class="grid" id="scanner-grid"></div>

<div class="sec">COINDCX 0.04% INR FUTURES LEDGER</div>
<div class="tbl-wrap">
  <table><thead><tr><th>Time</th><th>Pair</th><th>Action</th><th>Fill (₹)</th><th>Fee</th><th>Net P&L</th></tr></thead><tbody id="ledger-body"></tbody></table>
</div>

<script>
const BOOT = {boot_payload};
const SYMS = ["BTC", "ETH", "SOL", "TRX", "XRP", "BNB"];
const EFF_FEE = 0.0004;
let livePrices = {{}};
let curSym = "BTC";
let curTF = "15";
let curTFLabel = "15m";
let tickCounter = 0;

// Global Mutex Lock to prevent duplicate millisecond execution
let executionLocks = {{}};

const MASTER_KEY = "apex_master_ledger_v18";
let savedMaster = JSON.parse(localStorage.getItem(MASTER_KEY) || "null");

let rtState = savedMaster || {{
  capital: BOOT.capital,
  daily_pnl: BOOT.daily_pnl,
  total_fees: BOOT.total_fees,
  wins: BOOT.wins,
  total_trades: BOOT.total_trades,
  positions: {{}},
  manually_closed_ids: [],
  closed_logs: []
}};

// Safely merge server positions without resurrecting manually closed trades or duplicating TPs
Object.keys(BOOT.positions).forEach(pairKey => {{
  const srvPos = BOOT.positions[pairKey];
  const posId = srvPos.id || (pairKey + "_" + Math.floor(srvPos.opened_ts || 0));
  if (rtState.manually_closed_ids.includes(posId)) return;

  if (!rtState.positions[pairKey]) {{
    rtState.positions[pairKey] = JSON.parse(JSON.stringify(srvPos));
    rtState.positions[pairKey].id = posId;
  }} else {{
    // Preserve local TP1/TP2 flags & reduced qty so server sync never resets booked profit
    const locPos = rtState.positions[pairKey];
    if (locPos.id !== posId) {{
      rtState.positions[pairKey] = JSON.parse(JSON.stringify(srvPos));
      rtState.positions[pairKey].id = posId;
    }}
  }}
}});

// Remove positions that server already closed if not already logged
Object.keys(rtState.positions).forEach(pairKey => {{
  if (!BOOT.positions[pairKey]) {{
    delete rtState.positions[pairKey];
  }}
}});

function saveRT() {{
  localStorage.setItem(MASTER_KEY, JSON.stringify(rtState));
}}

function hardRefreshSystem() {{
  const url = new URL(window.location.href);
  url.searchParams.set("sync", Date.now());
  window.location.href = url.toString();
}}

function fmtINR(v) {{
  if (v >= 1000) return "₹" + v.toLocaleString('en-IN', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
  return "₹" + v.toLocaleString('en-IN', {{minimumFractionDigits: 2, maximumFractionDigits: 4}});
}}

function reloadTVChart() {{
  document.getElementById("active-chart-lbl").innerText = `${{curSym}}/INR • ${{curTFLabel}}`;
  const inrFormula = encodeURIComponent(
