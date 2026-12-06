import os, json, time, urllib.request
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)

PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "TRX-USD", "XRP-USD", "BNB-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"
ACTIONS_DIR = "actions"
VERSION = "v19_1_inr_realtime"

LEVERAGE = 5.0
EFFECTIVE_FEE = 0.0004
SLIPPAGE_RATE = 0.00025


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


def get_live_usd(sym):
    try:
        req = urllib.request.Request(
            f"https://api.coinbase.com/v2/prices/{sym}-USD/spot",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return float(json.loads(r.read().decode())["data"]["amount"])
    except Exception:
        return None


def get_live_news(pair):
    try:
        t = yf.Ticker(pair)
        news = getattr(t, "news", []) or []
        out = []
        for item in news[:3]:
            title = item.get("title") or (item.get("content", {}) or {}).get("title", "")
            if title:
                out.append(title.strip())
        return out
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
            data["version"] = VERSION
            return data
        except Exception as e:
            print("State corrupt, backup bana raha hoon:", e)
            try:
                os.replace(STATE_FILE, STATE_FILE + ".bak")
            except Exception:
                pass
    return {
        "version": VERSION, "currency": "INR", "capital": 100000.0, "peak_equity": 100000.0,
        "positions": {}, "daily_pnl": 0.0, "last_day": now_ist.strftime("%Y-%m-%d"),
        "cooldown": {}, "wins": 0, "total_trades": 0, "gross_profit": 0.0, "gross_loss": 0.0,
        "total_fees": 0.0, "loss_streak": 0, "global_pause_until": 0,
    }


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def load_close_requests():
    reqs = {}
    if os.path.isdir(ACTIONS_DIR):
        for fn in sorted(os.listdir(ACTIONS_DIR)):
            if fn.startswith("close_") and fn.endswith(".json"):
                p = os.path.join(ACTIONS_DIR, fn)
                try:
                    with open(p) as f:
                        d = json.load(f)
                    reqs.setdefault(d.get("pair"), []).append((p, float(d.get("opened_ts"))))
                except Exception:
                    reqs.setdefault("__bad__", []).append((p, None))
    return reqs


def is_close_requested(req_list, pos):
    ots = pos.get("opened_ts")
    if ots is None:
        return False
    return any(t is not None and abs(t - float(ots)) < 0.01 for _, t in req_list)


def cleanup_close_requests(reqs, state):
    for pair, lst in reqs.items():
        for path, t in lst:
            pos = state["positions"].get(pair)
            still_open = bool(pos) and t is not None and abs(float(pos.get("opened_ts", -1)) - t) < 0.01
            if not still_open:
                try:
                    os.remove(path)
                except Exception:
                    pass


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
    ema200 = close.ewm(span=200, adjust=False).mean()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_hist = macd - macd.ewm(span=9, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, 1e-9)))
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float(high.iloc[-1] - low.iloc[-1])
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr.replace(0, 1e-9))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9)
    adx = dx.rolling(14).mean()
    pct_1h = ((float(close.iloc[-1]) - float(close.iloc[-2])) / float(close.iloc[-2])) * 100 if len(close) >= 2 else 0.0
    return {
        "price": float(close.iloc[-1]), "ema9": float(ema9.iloc[-1]), "ema21": float(ema21.iloc[-1]),
        "ema50": float(ema50.iloc[-1]), "ema200": float(ema200.iloc[-1]), "rsi": float(rsi.iloc[-1]),
        "atr": atr_val, "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": float(macd_hist.iloc[-1]), "pct_change": pct_1h,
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
        return "BUY", (88 if h4["price"] > h4["ema50"] else 80), "BULLISH", "4H+1H+15m Bull Align"
    if bear_15m and bear_1h and h1["adx"] >= 18:
        return "SELL", (88 if h4["price"] < h4["ema50"] else 80), "BEARISH", "4H+1H+15m Bear Align"
    return "HOLD", 52, "NEUTRAL", "Awaiting MTF Cross"


def get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key or genai is None:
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
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"), contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=TradeSignal, temperature=0.1))
        data = json.loads(res.text)
        act = data.get("action", "HOLD").upper()
        if act == "HOLD":
            return quant_mtf_engine(m15, h1, h4)
        return act, int(data.get("confidence", 0)), data.get("news_sentiment", "NEUTRAL").upper(), data.get("reason", "MTF A+ Setup")
    except Exception as e:
        print("AI error:", e)
        return quant_mtf_engine(m15, h1, h4)


def log_trade(row):
    pd.DataFrame([row]).to_csv(CSV_FILE, mode="a", header=not os.path.exists(CSV_FILE), index=False)


def main():
    usd_inr = get_usd_inr()
    state = load_state()
    reqs = load_close_requests()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["daily_pnl"], state["last_day"], state["loss_streak"] = 0.0, today, 0

    market_cards = []
    now_ts = time.time()
    btc_dumping, btc_regime = False, "NORMAL"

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
            m15, h1 = compute_indicators(df15), compute_indicators(df1h)
            h4 = compute_indicators(df4h_res) if len(df4h_res) > 50 else h1

            if pair == "BTC-USD":
                if h1["pct_change"] <= -1.8:
                    btc_dumping, btc_regime = True, f"DUMPING ({h1['pct_change']:.2f}%)"
                elif h1["pct_change"] >= 1.5:
                    btc_regime = f"SURGING (+{h1['pct_change']:.2f}%)"

            t_4h = "BULL" if h4["price"] >= h4["ema50"] else "BEAR"
            t_1h = "BULL" if h1["price"] >= h1["ema21"] else "BEAR"
            t_15m = "BULL" if m15["ema9"] >= m15["ema21"] else "BEAR"
            overall_bias = "BULL" if (t_4h == "BULL" and t_1h == "BULL") else ("BEAR" if (t_4h == "BEAR" and t_1h == "BEAR") else t_15m)

            headlines = get_live_news(pair)
            live_usd = get_live_usd(sym)
            spot_inr = (live_usd if live_usd else m15["price"]) * usd_inr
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
                pos.setdefault("tp1", pos["entry"] * (1.010 if side == "LONG" else 0.990))
                pos.setdefault("tp2", pos["entry"] * (1.020 if side == "LONG" else 0.980))
                pos.setdefault("tp3", pos["entry"] * (1.036 if side == "LONG" else 0.964))
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0

                exit_fill = spot_inr * (1 - SLIPPAGE_RATE) if side == "LONG" else spot_inr * (1 + SLIPPAGE_RATE)
                zero_loss_be = pos["entry"] * (1.0020 if side == "LONG" else 0.9980)

                if side == "LONG":
                    pos["peak"] = max(pos["peak"], spot_inr)
                    roe_pct = ((exit_fill - pos["entry"]) / pos["entry"]) * 100 * LEVERAGE
                    hit_sl = spot_inr <= pos["sl"]
                    hit_tp3 = spot_inr >= pos["tp3"]
                else:
                    pos["peak"] = min(pos["peak"], spot_inr)
                    roe_pct = ((pos["entry"] - exit_fill) / pos["entry"]) * 100 * LEVERAGE
                    hit_sl = spot_inr >= pos["sl"]
                    hit_tp3 = spot_inr <= pos["tp3"]

                def book_partial(frac, tag):
                    bq = pos["qty"] * frac
                    fee = (exit_fill * bq) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * bq if side == "LONG" else (pos["entry"] - exit_fill) * bq) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    pos["qty"] -= bq
                    pos["margin"] *= (1 - frac)
                    log_trade({"time": now_ist.strftime("%H:%M"), "pair": label, "side": f"{tag} {side}",
                               "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})

                if roe_pct >= 5.0 and not pos["tp1_done"]:
                    book_partial(0.35, "TP1")
                    pos["sl"] = max(pos["sl"], zero_loss_be) if side == "LONG" else min(pos["sl"], zero_loss_be)
                    pos["tp1_done"] = True

                if roe_pct >= 10.0 and not pos["tp2_done"]:
                    book_partial(0.40, "TP2")
                    pos["sl"] = max(pos["sl"], pos["tp1"]) if side == "LONG" else min(pos["sl"], pos["tp1"])
                    pos["tp2_done"] = True

                manual = is_close_requested(reqs.get(pair, []), pos)
                stale_exit = (hours_open >= 8.0 and abs(roe_pct) < 1.5)

                if hit_sl or hit_tp3 or stale_exit or manual:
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
                        if not manual:
                            state["cooldown"][pair] = now_ts + 1800
                    if manual:
                        exit_tag = "MANUAL"
                    elif hit_tp3:
                        exit_tag = "TP3 HIT"
                    elif stale_exit and not hit_sl:
                        exit_tag = "TIME"
                    else:
                        exit_tag = "LOCKED SL" if realized > 0 else "SL HIT"
                    log_trade({"time": now_ist.strftime("%H:%M"), "pair": label, "side": f"{exit_tag} {side}",
                               "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2)})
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
                                "pair": pair, "sym": sym, "label": label, "side": "LONG", "margin": margin_alloc,
                                "init_margin": margin_alloc, "init_qty": qty,
                                "entry": entry_fill, "peak": entry_fill, "qty": qty, "sl": entry_fill - sl_dist,
                                "tp1": entry_fill * 1.010, "tp2": entry_fill * 1.020, "tp3": entry_fill * 1.036,
                                "tp1_done": False, "tp2_done": False, "opened_ts": now_ts, "reason": reason}
                            log_trade({"time": now_ist.strftime("%H:%M"), "pair": label, "side": f"OPEN LONG ({conf}%)",
                                       "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                            status_text = f"ACTIVE LONG ({conf}%)"
                    elif action == "SELL" and conf >= 72 and len(state["positions"]) < 3:
                        entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                        qty = notional_inr / entry_fill
                        entry_fee = notional_inr * EFFECTIVE_FEE
                        state["capital"] -= entry_fee
                        state["daily_pnl"] -= entry_fee
                        state["total_fees"] += entry_fee
                        state["positions"][pair] = {
                            "pair": pair, "sym": sym, "label": label, "side": "SHORT", "margin": margin_alloc,
                            "init_margin": margin_alloc, "init_qty": qty,
                            "entry": entry_fill, "peak": entry_fill, "qty": qty, "sl": entry_fill + sl_dist,
                            "tp1": entry_fill * 0.990, "tp2": entry_fill * 0.980, "tp3": entry_fill * 0.964,
                            "tp1_done": False, "tp2_done": False, "opened_ts": now_ts, "reason": reason}
                        log_trade({"time": now_ist.strftime("%H:%M"), "pair": label, "side": f"OPEN SHORT ({conf}%)",
                                   "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2)})
                        status_text = f"ACTIVE SHORT ({conf}%)"
                    else:
                        status_text = f"{action} ({conf}%) • {reason}"

            market_cards.append({
                "pair": pair, "sym": sym, "label": label, "price": round(spot_inr, 4),
                "rsi": round(m15["rsi"], 1), "adx": round(h1["adx"], 1), "macd": round(h1["macd_hist"], 2),
                "t4h": t_4h, "t1h": t_1h, "t15m": t_15m, "bias": overall_bias, "status": status_text})
        except Exception as e:
            print("Pair error", pair, e)
            market_cards.append({"pair": pair, "sym": sym, "label": label, "price": 0, "rsi": 0, "adx": 0, "macd": 0,
                                 "t4h": "-", "t1h": "-", "t15m": "-", "bias": "ERR", "status": str(e)[:18]})

    cleanup_close_requests(reqs, state)
    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    profit_factor = (state["gross_profit"] / max(state["gross_loss"], 1.0)) if state["gross_profit"] > 0 else 0.0

    import html as _h
    rows_html = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            c = "#00ff9d" if r["pnl"] >= 0 else "#ff4d6d"
            rows_html += (f"<tr><td>{_h.escape(str(r['time'])[-5:])}</td><td><b>{_h.escape(str(r['pair']))}</b></td>"
                          f"<td>{_h.escape(str(r['side']))}</td><td>₹{r['price']:,.2f}</td>"
                          f"<td style='color:#94a3b8'>₹{r.get('fees', 0.0):.2f}</td><td style='color:{c}'>{r['pnl']:+.2f}</td></tr>")
    if not rows_html:
        rows_html = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Awaiting MTF A+ Signal...</td></tr>"

    boot = json.dumps({
        "usd_inr": usd_inr, "capital": state["capital"], "daily_pnl": state["daily_pnl"],
        "total_fees": state["total_fees"], "wins": state["wins"], "total_trades": state["total_trades"],
        "win_rate": round(win_rate, 1), "profit_factor": round(profit_factor, 2), "btc_regime": btc_regime,
        "positions": state["positions"], "cards": market_cards, "sync_ts": int(now_ts * 1000)})

    page = (HTML_TEMPLATE.replace("__BOOT__", boot).replace("__ROWS__", rows_html)
            .replace("__VERSION__", VERSION).replace("__FEE__", str(EFFECTIVE_FEE))
            .replace("__SLIP__", str(SLIPPAGE_RATE)).replace("__CLOCK__", now_ist.strftime('%I:%M:%S %p')))
    with open("index.html", "w", encoding="utf-8") as f:
        f.write(page)
    print(f"ApexQuant {VERSION} updated. capital={state['capital']:.2f} open={len(state['positions'])}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0,maximum-scale=1.0">
<title>SAIF APEXQUANT // __VERSION__</title>
<style>
*{box-sizing:border-box}
html,body{max-width:100vw;overflow-x:hidden}
body{background:#05080f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:10px}
.header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:10px;gap:6px}
.title{font-size:13.5px;font-weight:900;color:#00ff9d}
.sub{font-size:9.5px;color:#38bdf8;margin-top:3px}
.hdr-right{display:flex;align-items:center;gap:5px}
.clock{font-size:9.5px;background:#0f172a;padding:5px 7px;border-radius:8px;border:1px solid #1e293b;text-align:center;line-height:1.2}
.sync-btn{background:#00ff9d;color:#05080f;border:none;border-radius:8px;padding:6px 8px;font-size:10px;font-weight:900;display:flex;flex-direction:column;align-items:center;line-height:1.1;cursor:pointer}
.tok-btn{background:#0f172a;color:#f59e0b;border:1px solid #f59e0b55;border-radius:8px;padding:6px 7px;font-size:9.5px;font-weight:900;display:flex;flex-direction:column;align-items:center;line-height:1.1;cursor:pointer}
.tok-btn.ok{color:#00ff9d;border-color:#00ff9d55}
.sec{font-size:10px;font-weight:800;color:#38bdf8;margin:12px 0 7px;display:flex;justify-content:space-between;align-items:center}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:10px}
.card{background:#0b111e;border:1px solid #1e293b;border-radius:11px;padding:9px;min-width:0;overflow:hidden;position:relative}
.trade-card{cursor:pointer}
.row{display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;gap:4px}
.price{font-size:15px;font-weight:800;color:#fff;margin:2px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.meta{font-size:9.5px;color:#94a3b8;margin-bottom:3px;line-height:1.3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mtf-bar{display:flex;gap:3px;margin:4px 0;flex-wrap:wrap}
.mtf-pill{font-size:8.5px;font-weight:800;padding:2px 4px;border-radius:4px;background:#0f172a;border:1px solid #1e293b}
.bull-p{color:#00ff9d;border-color:#00ff9d44}.bear-p{color:#ff4d6d;border-color:#ff4d6d44}
.badge{display:block;font-size:9px;font-weight:700;padding:4px 6px;border-radius:6px;background:#162032;color:#38bdf8;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lock-tag{display:inline-block;background:#00ff9d22;color:#00ff9d;border:1px solid #00ff9d55;font-size:8px;font-weight:800;padding:1px 4px;border-radius:4px}
.tabs{display:flex;gap:4px;overflow-x:auto;padding-bottom:5px;margin-bottom:5px}
.tab-btn{background:#0f172a;color:#94a3b8;border:1px solid #1e293b;border-radius:7px;padding:5px 8px;font-size:10px;font-weight:800;white-space:nowrap}
.tab-btn.active{background:#00ff9d;color:#05080f;border-color:#00ff9d}
.tf-btn{background:#0f172a;color:#38bdf8;border:1px solid #1e293b;border-radius:6px;padding:3px 7px;font-size:9.5px;font-weight:800}
.tf-btn.active{background:#38bdf8;color:#05080f;border-color:#38bdf8}
.close-btn{margin-top:6px;width:100%;background:#26121c;color:#ff4d6d;border:1px solid #ff4d6d66;border-radius:6px;padding:7px;font-size:10px;font-weight:900;cursor:pointer}
.tbl-wrap{width:100%;overflow-x:auto;border-radius:10px;border:1px solid #1e293b}
table{width:100%;border-collapse:collapse;background:#0b111e;font-size:9.5px}
th,td{padding:6px 4px;text-align:left;border-bottom:1px solid #1e293b;white-space:nowrap}
th{color:#94a3b8;background:#070b14}
#toast{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);background:#0f172a;color:#00ff9d;border:1px solid #00ff9d;padding:8px 14px;border-radius:8px;font-size:10.5px;font-weight:800;z-index:9999;display:none;max-width:92vw;text-align:center}
#modal-bg{position:fixed;inset:0;background:rgba(2,6,23,0.85);z-index:999;display:none;align-items:center;justify-content:center;padding:12px}
.modal-box{background:#0b111e;border:1px solid #38bdf8;border-radius:14px;width:100%;max-width:380px;padding:14px}
.m-hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:8px;margin-bottom:10px}
.m-row{display:flex;justify-content:space-between;padding:6px 8px;background:#0f172a;border-radius:7px;margin-bottom:6px;font-size:11px;border:1px solid #1e293b}
.m-close{background:#1e293b;color:#fff;border:none;border-radius:6px;padding:4px 9px;font-weight:800;cursor:pointer}
</style></head>
<body>
<div id="toast"></div>
<div id="modal-bg" onclick="if(event.target===this)closeModal()"><div class="modal-box" id="modal-content"></div></div>

<div class="header">
  <div>
    <div class="title">SAIF APEXQUANT // __VERSION__</div>
    <div class="sub" id="ws-status">REAL-TIME ENGINE • 5X • 0.04% FEE</div>
  </div>
  <div class="hdr-right">
    <div class="clock" id="clk">__CLOCK__<br>IST</div>
    <button class="tok-btn" id="tok-btn" onclick="configureGitHubToken()"><span>🔑</span><span>CLOUD</span></button>
    <button class="sync-btn" onclick="syncFromGitHub(true)"><span>↻</span><span>SYNC</span></button>
  </div>
</div>

<div class="grid">
  <div class="card"><div class="meta">TOTAL EQUITY (<span id="net-roi">+0.00%</span>)</div>
    <div class="price" style="color:#00ff9d" id="total-eq">-</div>
    <div class="meta">Unr: <span id="unr-pnl">+0.00 ₹</span> | <span id="fx"></span></div></div>
  <div class="card"><div class="meta">MARGIN &amp; WALLET (5X)</div>
    <div class="meta" style="color:#f59e0b;font-weight:700">Used: <span id="used-margin">-</span></div>
    <div class="meta" style="color:#00ff9d;font-weight:700">Free: <span id="free-wallet">-</span></div>
    <div class="meta">Slots: <span id="slot-count">0/3</span> | Isolated</div></div>
  <div class="card"><div class="meta">DAILY P&amp;L (REALIZED)</div>
    <div class="price" id="daily-pnl">-</div>
    <div class="meta"><span id="btc-reg"></span> | Fee: ₹<span id="total-fees">-</span></div></div>
  <div class="card"><div class="meta">WIN RATE (<span id="trade-count">0</span> trades)</div>
    <div class="price" id="wr-pf">-</div>
    <div class="meta" style="color:#00ff9d" id="tick-badge">connecting...</div></div>
</div>

<div class="sec"><span>INR CHART (<span id="active-chart-lbl">BTC/INR • 15m</span>)</span>
  <div style="display:flex;gap:4px">
    <button class="tf-btn active" id="tf-15" onclick="switchTF('15','15m')">15m</button>
    <button class="tf-btn" id="tf-60" onclick="switchTF('60','1H')">1H</button>
    <button class="tf-btn" id="tf-240" onclick="switchTF('240','4H')">4H</button>
  </div></div>
<div class="tabs" id="chart-tabs">
  <button class="tab-btn active" onclick="switchChart('BTC')">BTC/INR</button>
  <button class="tab-btn" onclick="switchChart('ETH')">ETH/INR</button>
  <button class="tab-btn" onclick="switchChart('SOL')">SOL/INR</button>
  <button class="tab-btn" onclick="switchChart('TRX')">TRX/INR</button>
  <button class="tab-btn" onclick="switchChart('XRP')">XRP/INR</button>
  <button class="tab-btn" onclick="switchChart('BNB')">BNB/INR</button>
</div>
<div class="card" style="padding:0;height:260px;margin-bottom:10px">
  <iframe id="tv-frame" style="width:100%;height:100%;border:0"></iframe>
</div>

<div class="sec"><span>ACTIVE 5X INR TRADES (TAP FOR TP1/TP2/TP3)</span><span style="font-size:9px;color:#00ff9d">REAL-TIME SL/TP ACTIVE</span></div>
<div class="grid" id="active-grid"></div>

<div class="sec"><span>4H • 1H • 15m INR SCANNER</span></div>
<div class="grid" id="scanner-grid"></div>

<div class="sec">LIVE LEDGER</div>
<div class="tbl-wrap"><table><thead><tr><th>Time</th><th>Pair</th><th>Action</th><th>Fill</th><th>Fee</th><th>Net P&amp;L</th></tr></thead>
<tbody id="ledger-body">__ROWS__</tbody></table></div>

<script>
let STATE = __BOOT__;
const SYMS = ["BTC","ETH","SOL","TRX","XRP","BNB"];
const EFF_FEE = __FEE__, SLIP = __SLIP__, LEV = 5;
const GH_OWNER = "msaif063-sudo", GH_REPO = "apex-quant-terminal", GH_BRANCH = "main";
const TOKEN_KEY = "apex_gh_pat_v19";

let livePrices = {}, lastTickTs = 0, tickCounter = 0, tickSrc = "-";
let curSym = "BTC", curTF = "15", curTFLabel = "15m", lastTv = "", lastSig = "";
let ghWriteQueue = Promise.resolve();
let busyPairs = {};

function fmtINR(v) {
  const d = Math.abs(v) >= 1000 ? 2 : 4;
  return "₹" + Number(v).toLocaleString("en-IN", {minimumFractionDigits: 2, maximumFractionDigits: d});
}
function showToast(msg, isErr) {
  const t = document.getElementById("toast");
  t.innerText = msg;
  t.style.color = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.borderColor = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.display = "block";
  clearTimeout(t._t);
  t._t = setTimeout(() => { t.style.display = "none"; }, 4500);
}
function updateTokenBadge() {
  const b = document.getElementById("tok-btn");
  const has = !!localStorage.getItem(TOKEN_KEY);
  b.classList.toggle("ok", has);
  b.innerHTML = has ? "<span>☁️</span><span>SYNCED</span>" : "<span>🔑</span><span>CLOUD</span>";
}
updateTokenBadge();

async function configureGitHubToken() {
  const cur = localStorage.getItem(TOKEN_KEY) || "";
  const v = prompt("GitHub Fine-Grained Token paste karein (Contents: Read & Write permission zaroori hai):", cur);
  if (v === null) return;
  const tok = v.trim();
  if (!tok) {
    localStorage.removeItem(TOKEN_KEY);
    updateTokenBadge();
    showToast("Token hata diya gaya", true);
    return;
  }
  showToast("Token verify ho raha hai...");
  try {
    const r = await fetch("https://api.github.com/repos/" + GH_OWNER + "/" + GH_REPO, {
      headers: {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"}
    });
    if (!r.ok) throw new Error("Invalid Token (HTTP " + r.status + ")");
    const repo = await r.json();
    if (!repo.permissions || !repo.permissions.push) {
      throw new Error("Token mein Contents: Read & Write permission nahi hai!");
    }
    localStorage.setItem(TOKEN_KEY, tok);
    updateTokenBadge();
    showToast("✅ Cloud Token Connected & Verified!");
  } catch (e) {
    showToast("❌ Error: " + e.message, true);
  }
}

function b64EncodeUnicode(str) {
  return btoa(encodeURIComponent(str).replace(/%([0-9A-F]{2})/g, (_, p1) => String.fromCharCode("0x" + p1)));
}

function pushStateToGitHub(commitMsg, csvLine) {
  const tok = localStorage.getItem(TOKEN_KEY);
  if (!tok) {
    showToast("⚠️ CLOUD token set nahi hai—sirf local close hua", true);
    return;
  }
  ghWriteQueue = ghWriteQueue.then(async () => {
    const headers = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json", "Content-Type": "application/json"};
    try {
      const sUrl = "https://api.github.com/repos/" + GH_OWNER + "/" + GH_REPO + "/contents/apex_state.json";
      const gRes = await fetch(sUrl + "?t=" + Date.now(), {headers, cache: "no-store"});
      let sha = undefined;
      if (gRes.ok) { const gData = await gRes.json(); sha = gData.sha; }
      const statePayload = {
        version: "v19_1_inr_realtime", currency: "INR", capital: STATE.capital, peak_equity: STATE.capital,
        positions: STATE.positions, daily_pnl: STATE.daily_pnl, last_day: new Date().toLocaleDateString("en-CA", {timeZone: "Asia/Kolkata"}),
        cooldown: {}, wins: STATE.wins, total_trades: STATE.total_trades,
        gross_profit: STATE.gross_profit || 0, gross_loss: STATE.gross_loss || 0,
        total_fees: STATE.total_fees, loss_streak: 0, global_pause_until: 0
      };
      const putRes = await fetch(sUrl, {
        method: "PUT", headers,
        body: JSON.stringify({message: commitMsg, content: b64EncodeUnicode(JSON.stringify(statePayload, null, 2)), sha, branch: GH_BRANCH})
      });
      if (!putRes.ok) throw new Error("State push failed (" + putRes.status + ")");

      if (csvLine) {
        const cUrl = "https://api.github.com/repos/" + GH_OWNER + "/" + GH_REPO + "/contents/apex_trades.csv";
        const cGet = await fetch(cUrl + "?t=" + Date.now(), {headers, cache: "no-store"});
        let cSha = undefined, oldCsv = "time,pair,side,price,fees,pnl\n";
        if (cGet.ok) {
          const cData = await cGet.json();
          cSha = cData.sha;
          oldCsv = decodeURIComponent(escape(atob(cData.content.replace(/\n/g, ""))));
          if (!oldCsv.endsWith("\n")) oldCsv += "\n";
        }
        await fetch(cUrl, {
          method: "PUT", headers,
          body: JSON.stringify({message: "Ledger: " + commitMsg, content: b64EncodeUnicode(oldCsv + csvLine + "\n"), sha: cSha, branch: GH_BRANCH})
        });
      }
      showToast("☁️ GitHub & Dashboard Synced!");
    } catch (err) {
      showToast("Cloud Sync Error: " + err.message, true);
    }
  });
}

async function syncFromGitHub(manualClick) {
  if (manualClick) showToast("GitHub se latest data la raha hoon...");
  try {
    const r = await fetch("https://raw.githubusercontent.com/" + GH_OWNER + "/" + GH_REPO + "/" + GH_BRANCH + "/apex_state.json?t=" + Date.now(), {cache: "no-store"});
    if (r.ok) {
      const remote = await r.json();
      if (remote && typeof remote.capital === "number") {
        STATE.capital = remote.capital;
        STATE.daily_pnl = remote.daily_pnl;
        STATE.total_fees = remote.total_fees;
        STATE.wins = remote.wins;
        STATE.total_trades = remote.total_trades;
        STATE.positions = remote.positions || {};
        lastSig = "";
        renderAll();
        if (manualClick) showToast("✅ Latest Bot State Synced!");
      }
    }
  } catch (e) {
    if (manualClick) showToast("Sync fail: " + e.message, true);
  }
}

function processRealtimeTriggers(key, curPrice) {
  const p = STATE.positions[key];
  if (!p || busyPairs[key]) return;
  const side = p.side;
  const exitFill = side === "LONG" ? curPrice * (1 - SLIP) : curPrice * (1 + SLIP);
  const roe = ((side === "LONG" ? exitFill - p.entry : p.entry - exitFill) / p.entry) * 100 * LEV;
  const tp1 = p.tp1 || (side === "LONG" ? p.entry * 1.010 : p.entry * 0.990);
  const tp2 = p.tp2 || (side === "LONG" ? p.entry * 1.020 : p.entry * 0.980);
  const tp3 = p.tp3 || (side === "LONG" ? p.entry * 1.036 : p.entry * 0.964);
  const zeroLossBE = p.entry * (side === "LONG" ? 1.0020 : 0.9980);
  const timeStr = new Date().toLocaleTimeString("en-GB", {timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit"});
  const label = p.label || (p.sym + "/INR");

  if (roe >= 5.0 && !p.tp1_done) {
    busyPairs[key] = true;
    const bq = p.qty * 0.35;
    const fee = exitFill * bq * EFF_FEE;
    const realized = ((side === "LONG" ? exitFill - p.entry : p.entry - exitFill) * bq) - fee;
    STATE.capital += realized; STATE.daily_pnl += realized; STATE.total_fees += fee;
    STATE.wins += 1; STATE.total_trades += 1;
    p.qty -= bq; p.margin *= 0.65;
    p.sl = side === "LONG" ? Math.max(p.sl, zeroLossBE) : Math.min(p.sl, zeroLossBE);
    p.tp1_done = true; lastSig = "";
    prependLedgerRow(timeStr, label, "TP1 " + side, exitFill, fee, realized);
    showToast("🎯 " + label + " TP1 Hit! +₹" + realized.toFixed(2) + " Booked | SL Locked at Entry");
    pushStateToGitHub("TP1 Hit " + label, timeStr + "," + label + ",TP1 " + side + "," + exitFill.toFixed(2) + "," + fee.toFixed(2) + "," + realized.toFixed(2));
    busyPairs[key] = false;
    return;
  }

  if (roe >= 10.0 && !p.tp2_done) {
    busyPairs[key] = true;
    const bq = p.qty * 0.40;
    const fee = exitFill * bq * EFF_FEE;
    const realized = ((side === "LONG" ? exitFill - p.entry : p.entry - exitFill) * bq) - fee;
    STATE.capital += realized; STATE.daily_pnl += realized; STATE.total_fees += fee;
    STATE.wins += 1; STATE.total_trades += 1;
    p.qty -= bq; p.margin *= 0.60;
    p.sl = side === "LONG" ? Math.max(p.sl, tp1) : Math.min(p.sl, tp1);
    p.tp2_done = true; lastSig = "";
    prependLedgerRow(timeStr, label, "TP2 " + side, exitFill, fee, realized);
    showToast("🚀 " + label + " TP2 Hit! +₹" + realized.toFixed(2) + " Booked | SL Shifted to TP1");
    pushStateToGitHub("TP2 Hit " + label, timeStr + "," + label + ",TP2 " + side + "," + exitFill.toFixed(2) + "," + fee.toFixed(2) + "," + realized.toFixed(2));
    busyPairs[key] = false;
    return;
  }

  const hitSL = side === "LONG" ? curPrice <= p.sl : curPrice >= p.sl;
  const hitTP3 = side === "LONG" ? curPrice >= tp3 : curPrice <= tp3;
  if (hitSL || hitTP3) {
    executeFullClose(key, curPrice, hitTP3 ? "TP3 HIT" : "SL HIT");
  }
}

function executeFullClose(key, curPrice, tag) {
  const p = STATE.positions[key];
  if (!p || busyPairs[key]) return;
  busyPairs[key] = true;
  const side = p.side;
  const exitFill = side === "LONG" ? curPrice * (1 - SLIP) : curPrice * (1 + SLIP);
  const fee = exitFill * p.qty * EFF_FEE;
  const realized = ((side === "LONG" ? exitFill - p.entry : p.entry - exitFill) * p.qty) - fee;
  const timeStr = new Date().toLocaleTimeString("en-GB", {timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit"});
  const label = p.label || (p.sym + "/INR");
  const finalTag = (tag === "SL HIT" && realized > 0) ? "LOCKED SL" : tag;

  STATE.capital += realized; STATE.daily_pnl += realized; STATE.total_fees += fee; STATE.total_trades += 1;
  if (realized > 0) STATE.wins += 1;

  delete STATE.positions[key];
  lastSig = ""; closeModal(); renderAll();
  prependLedgerRow(timeStr, label, finalTag + " " + side, exitFill, fee, realized);
  showToast(finalTag + ": " + label + " (" + (realized >= 0 ? "+" : "") + "₹" + realized.toFixed(2) + ")", realized < 0);
  pushStateToGitHub(finalTag + " " + label, timeStr + "," + label + "," + finalTag + " " + side + "," + exitFill.toFixed(2) + "," + fee.toFixed(2) + "," + realized.toFixed(2));
  busyPairs[key] = false;
}

function manualCloseTrade(e, key) {
  if (e) e.stopPropagation();
  const p = STATE.positions[key];
  if (!p) return;
  const sym = p.sym || key.replace("-USD", "");
  const curPrice = livePrices[sym] || p.entry;
  if (!confirm("Confirm Manual Close: " + sym + "/INR at " + fmtINR(curPrice) + "?")) return;
  executeFullClose(key, curPrice, "MANUAL");
}

function prependLedgerRow(timeStr, pair, action, fill, fee, pnl) {
  const tb = document.getElementById("ledger-body");
  if (!tb) return;
  if (tb.innerText.includes("Awaiting MTF")) tb.innerHTML = "";
  const c = pnl >= 0 ? "#00ff9d" : "#ff4d6d";
  const tr = "<tr><td>" + timeStr + "</td><td><b>" + pair + "</b></td><td>" + action + "</td><td>₹" + fill.toLocaleString("en-IN", {minimumFractionDigits:2, maximumFractionDigits:2}) + "</td><td style='color:#94a3b8'>₹" + fee.toFixed(2) + "</td><td style='color:" + c + "'>" + (pnl >= 0 ? "+" : "") + pnl.toFixed(2) + "</td></tr>";
  tb.insertAdjacentHTML("afterbegin", tr);
}

function openTradeModal(key) {
  const p = STATE.positions[key];
  if (!p) return;
  const sym = p.sym || key.replace("-USD", "");
  const cur = livePrices[sym] || p.entry;
  const side = p.side;
  const tp1 = p.tp1 || (side === "LONG" ? p.entry * 1.010 : p.entry * 0.990);
  const tp2 = p.tp2 || (side === "LONG" ? p.entry * 1.020 : p.entry * 0.980);
  const tp3 = p.tp3 || (side === "LONG" ? p.entry * 1.036 : p.entry * 0.964);

  function calcTargetPnL(targetPx) {
    const fill = side === "LONG" ? targetPx * (1 - SLIP) : targetPx * (1 + SLIP);
    const gross = (side === "LONG" ? fill - p.entry : p.entry - fill) * p.qty;
    const net = gross - (fill * p.qty * EFF_FEE);
    const roe = ((side === "LONG" ? fill - p.entry : p.entry - fill) / p.entry) * 100 * LEV;
    return {net, roe};
  }

  const r1 = calcTargetPnL(tp1), r2 = calcTargetPnL(tp2), r3 = calcTargetPnL(tp3);
  const rSL = calcTargetPnL(p.sl), rCur = calcTargetPnL(cur);
  const slIsProfit = rSL.net >= 0;

  const box = document.getElementById("modal-content");
  box.innerHTML =
    '<div class="m-hdr"><div><b style="font-size:14px;color:#fff">' + sym + '/INR</b> <span style="color:' + (side === "LONG" ? "#00ff9d" : "#f59e0b") + ';font-size:11px;font-weight:800">' + side + ' 5X</span></div><button class="m-close" onclick="closeModal()">✕</button></div>' +
    '<div class="m-row"><span>Entry Price:</span><b>' + fmtINR(p.entry) + '</b></div>' +
    '<div class="m-row"><span>Live Market Price:</span><b style="color:#38bdf8">' + fmtINR(cur) + '</b></div>' +
    '<div class="m-row"><span>Current Live P&L:</span><b style="color:' + (rCur.net>=0?'#00ff9d':'#ff4d6d') + '">' + (rCur.net>=0?'+':'') + '₹' + rCur.net.toFixed(2) + ' (' + rCur.roe.toFixed(1) + '%)</b></div>' +
    '<div style="font-size:10px;color:#38bdf8;font-weight:800;margin:8px 0 4px">PROFIT TARGETS & RATCHET LOCKS</div>' +
    '<div class="m-row" style="border-color:#00ff9d44"><div><b>TP1 (+5.0% ROE)</b> ' + (p.tp1_done ? '✅' : '') + '<div style="font-size:9px;color:#94a3b8">' + fmtINR(tp1) + ' • SL moves to Entry</div></div><b style="color:#00ff9d">+₹' + r1.net.toFixed(2) + '</b></div>' +
    '<div class="m-row" style="border-color:#00ff9d66"><div><b>TP2 (+10.0% ROE)</b> ' + (p.tp2_done ? '✅' : '') + '<div style="font-size:9px;color:#94a3b8">' + fmtINR(tp2) + ' • SL moves to TP1</div></div><b style="color:#00ff9d">+₹' + r2.net.toFixed(2) + '</b></div>' +
    '<div class="m-row" style="border-color:#00ff9d99"><div><b>TP3 (+18.0% ROE)</b><div style="font-size:9px;color:#94a3b8">' + fmtINR(tp3) + ' • Full Target Exit</div></div><b style="color:#00ff9d">+₹' + r3.net.toFixed(2) + '</b></div>' +
    '<div style="font-size:10px;color:' + (slIsProfit?'#00ff9d':'#ff4d6d') + ';font-weight:800;margin:8px 0 4px">STOP LOSS PROTECTION</div>' +
    '<div class="m-row" style="border-color:' + (slIsProfit?'#00ff9d55':'#ff4d6d66') + '"><div><b>' + (slIsProfit ? 'LOCKED PROFIT SL 🔒' : 'STOP LOSS') + '</b><div style="font-size:9px;color:#94a3b8">' + fmtINR(p.sl) + '</div></div><b style="color:' + (slIsProfit?'#00ff9d':'#ff4d6d') + '">' + (rSL.net>=0?'+':'') + '₹' + rSL.net.toFixed(2) + ' (' + rSL.roe.toFixed(1) + '%)</b></div>';

  const btn = document.createElement("button");
  btn.className = "close-btn";
  btn.style.cssText = "padding:10px;font-size:11px;margin-top:8px";
  btn.innerText = "CLOSE TRADE NOW (INSTANT)";
  btn.onclick = (ev) => manualCloseTrade(ev, key);
  box.appendChild(btn);

  document.getElementById("modal-bg").style.display = "flex";
}
function closeModal() { document.getElementById("modal-bg").style.display = "none"; }

function reloadTV() {
  document.getElementById("active-chart-lbl").innerText = curSym + "/INR • " + curTFLabel;
  const sym = encodeURIComponent("BINANCE:" + curSym + "USDT*FX_IDC:USDINR");
  const url = "https://s.tradingview.com/widgetembed/?symbol=" + sym + "&interval=" + curTF +
    "&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0";
  if (url !== lastTv) { lastTv = url; document.getElementById("tv-frame").src = url; }
}
function switchChart(s) {
  curSym = s;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.innerText.startsWith(s)));
  reloadTV();
}
function switchTF(v, l) {
  curTF = v; curTFLabel = l;
  document.querySelectorAll(".tf-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tf-" + v).classList.add("active");
  reloadTV();
}

function setPrice(sym, usd, src) {
  const inr = usd * STATE.usd_inr;
  livePrices[sym] = inr;
  lastTickTs = Date.now(); tickCounter++; tickSrc = src;
  const pairKey = sym + "-USD";
  if (STATE.positions[pairKey]) processRealtimeTriggers(pairKey, inr);
}
function startWS() {
  try {
    const ws = new WebSocket("wss://stream.binance.com/stream?streams=" + SYMS.map(s => s.toLowerCase() + "usdt@ticker").join("/"));
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.data && m.data.s) setPrice(m.data.s.replace("USDT", ""), parseFloat(m.data.c), "WS");
    };
    ws.onclose = () => setTimeout(startWS, 3000);
    ws.onerror = () => { try { ws.close(); } catch (e) {} };
  } catch (e) {}
}
async function pollRest() {
  if (Date.now() - lastTickTs < 4000) return;
  try {
    const q = encodeURIComponent(JSON.stringify(SYMS.map(s => s + "USDT")));
    const r = await fetch("https://api.binance.com/api/v3/ticker/price?symbols=" + q, {cache: "no-store"});
    if (r.ok) { (await r.json()).forEach(i => setPrice(i.symbol.replace("USDT", ""), parseFloat(i.price), "REST")); return; }
  } catch (e) {}
  await Promise.all(SYMS.map(async s => {
    try {
      const r = await fetch("https://api.coinbase.com/v2/prices/" + s + "-USD/spot", {cache: "no-store"});
      setPrice(s, parseFloat((await r.json()).data.amount), "CB");
    } catch (e) {}
  }));
}

function renderScanner() {
  const sg = document.getElementById("scanner-grid");
  sg.innerHTML = "";
  STATE.cards.forEach(c => {
    const bCol = c.bias === "BULL" ? "#00ff9d" : "#ff4d6d";
    const cl = t => t === "BULL" ? "bull-p" : "bear-p";
    const div = document.createElement("div");
    div.className = "card";
    div.onclick = () => switchChart(c.sym);
    div.innerHTML =
      '<div class="row"><b>' + c.label + '</b><span style="color:' + bCol + ';font-size:9.5px;font-weight:900">' + c.bias + '</span></div>' +
      '<div class="price" id="px-' + c.sym + '">' + fmtINR(c.price) + '</div>' +
      '<div class="mtf-bar"><span class="mtf-pill ' + cl(c.t4h) + '">4H:' + c.t4h + '</span><span class="mtf-pill ' + cl(c.t1h) + '">1H:' + c.t1h +
      '</span><span class="mtf-pill ' + cl(c.t15m) + '">15m:' + c.t15m + '</span></div>' +
      '<div class="meta">RSI:' + c.rsi + ' | ADX:' + c.adx + '</div>' +
      '<div class="badge">' + c.status + '</div>';
    sg.appendChild(div);
  });
}
function setText(id, v) { const e = document.getElementById(id); if (e) e.innerText = v; }

function renderAll() {
  let unr = 0, used = 0;
  const keys = Object.keys(STATE.positions);
  const calc = {};
  keys.forEach(k => {
    const p = STATE.positions[k], sym = p.sym || k.replace("-USD", "");
    const cur = livePrices[sym] || p.entry;
    const fill = p.side === "LONG" ? cur * (1 - SLIP) : cur * (1 + SLIP);
    const gross = p.side === "LONG" ? (fill - p.entry) * p.qty : (p.entry - fill) * p.qty;
    const net = gross - fill * p.qty * EFF_FEE;
    const roe = ((p.side === "LONG" ? fill - p.entry : p.entry - fill) / p.entry) * 100 * LEV;
    calc[k] = {sym, cur, net, roe};
    unr += net; used += p.margin;
  });

  const sig = keys.map(k => k + ":" + (STATE.positions[k].tp1_done?1:0) + ":" + (STATE.positions[k].tp2_done?1:0)).join("|");
  const grid = document.getElementById("active-grid");
  if (sig !== lastSig) {
    lastSig = sig;
    grid.innerHTML = "";
    if (!keys.length) {
      grid.innerHTML = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:10.5px">Scanning 4H • 1H • 15m INR setups...</div>';
    } else {
      keys.forEach(k => {
        const p = STATE.positions[k], c = calc[k], sCol = p.side === "LONG" ? "#00ff9d" : "#f59e0b";
        const slLocked = p.side === "LONG" ? p.sl >= p.entry * 1.001 : p.sl <= p.entry * 0.999;
        const lockTag = slLocked ? '<span class="lock-tag">LOCKED 🔒</span>' : "";
        const nextTgt = !p.tp1_done ? ["TP1 (+5%)", p.tp1 || (p.side==="LONG"?p.entry*1.01:p.entry*0.99)]
                      : !p.tp2_done ? ["TP2 (+10%)", p.tp2 || (p.side==="LONG"?p.entry*1.02:p.entry*0.98)]
                      : ["TP3 (+18%)", p.tp3 || (p.side==="LONG"?p.entry*1.036:p.entry*0.964)];
        const card = document.createElement("div");
        card.className = "card trade-card";
        card.style.borderColor = sCol;
        card.onclick = () => openTradeModal(k);
        card.innerHTML =
          '<div class="row"><b>' + c.sym + '/INR ℹ️</b><span style="color:' + sCol + ';font-size:10px;font-weight:800">' + p.side + ' 5x</span></div>' +
          '<div class="price" id="a-pnl-' + k + '">-</div>' +
          '<div class="meta">Live: <b id="a-live-' + k + '">-</b></div>' +
          '<div class="meta">Entry: ' + fmtINR(p.entry) + '</div>' +
          '<div class="meta" style="color:#38bdf8">SL: ' + fmtINR(p.sl) + ' ' + lockTag + '</div>' +
          '<div class="meta" style="color:#00ff9d">' + nextTgt[0] + ': ' + fmtINR(nextTgt[1]) + '</div>';
        const btn = document.createElement("button");
        btn.className = "close-btn";
        btn.innerText = "CLOSE NOW";
        btn.onclick = (ev) => manualCloseTrade(ev, k);
        card.appendChild(btn);
        grid.appendChild(card);
      });
    }
  }
  keys.forEach(k => {
    const c = calc[k], el = document.getElementById("a-pnl-" + k);
    if (el) { el.innerText = (c.net >= 0 ? "+" : "") + c.net.toFixed(2) + " ₹ (" + (c.roe >= 0 ? "+" : "") + c.roe.toFixed(1) + "%)"; el.style.color = c.net >= 0 ? "#00ff9d" : "#ff4d6d"; }
    setText("a-live-" + k, fmtINR(c.cur));
  });

  SYMS.forEach(s => { if (livePrices[s]) setText("px-" + s, fmtINR(livePrices[s])); });

  const eq = STATE.capital + unr, roi = ((eq - 100000) / 100000) * 100;
  setText("total-eq", fmtINR(eq));
  setText("net-roi", (roi >= 0 ? "+" : "") + roi.toFixed(2) + "%");
  const u = document.getElementById("unr-pnl");
  u.innerText = (unr >= 0 ? "+" : "") + unr.toFixed(2) + " ₹"; u.style.color = unr >= 0 ? "#00ff9d" : "#ff4d6d";
  setText("fx", "$1=₹" + STATE.usd_inr.toFixed(2));
  setText("used-margin", fmtINR(used));
  setText("free-wallet", fmtINR(Math.max(STATE.capital - used, 0)));
  setText("slot-count", keys.length + "/3");
  const d = document.getElementById("daily-pnl");
  d.innerText = (STATE.daily_pnl >= 0 ? "+" : "") + STATE.daily_pnl.toFixed(2) + " ₹"; d.style.color = STATE.daily_pnl >= 0 ? "#00ff9d" : "#ff4d6d";
  setText("btc-reg", "BTC: " + STATE.btc_regime);
  setText("total-fees", STATE.total_fees.toFixed(2));
  setText("trade-count", STATE.total_trades);
  const wr = STATE.total_trades > 0 ? Math.round((STATE.wins / STATE.total_trades) * 100) : 0;
  setText("wr-pf", wr + "% / " + STATE.profit_factor.toFixed(2) + "x");
  setText("tick-badge", Date.now() - lastTickTs < 6000 ? "Live " + tickSrc + " • #" + tickCounter : "reconnecting feed...");
}

STATE.cards.forEach(c => { livePrices[c.sym] = c.price; });
renderScanner(); reloadTV(); renderAll();
startWS(); pollRest();
setInterval(pollRest, 2500);
setInterval(renderAll, 1000);
setInterval(() => syncFromGitHub(false), 30000);
setInterval(() => {
  document.getElementById("clk").innerHTML = new Date().toLocaleTimeString("en-IN", {timeZone: "Asia/Kolkata"}) + "<br>IST";
}, 1000);
</script>
</body></html>"""


if __name__ == "__main__":
    main()
# === END OF CODE ===
