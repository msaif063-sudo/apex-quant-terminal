import os, json, time
from datetime import datetime, timezone, timedelta
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

IST = timezone(timedelta(hours=5, minutes=30))
now_ist = datetime.now(IST)

PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "TRX-USD", "XRP-USD", "BNB-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"

LEVERAGE = 5.0
EFFECTIVE_FEE = 0.0004      # Exact 0.04% CoinDCX Futures Fee per side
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
                data["version"] = "v21_0_clean_pro"
                return data
        except Exception:
            pass
    return {
        "version": "v21_0_clean_pro",
        "currency": "INR",
        "capital": 100000.0,
        "peak_equity": 100000.0,
        "prev_day_pnl": 0.0,
        "prev_day_date": (now_ist - timedelta(days=1)).strftime("%d %b %Y"),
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
    reason: str = Field(description="Max 5 words sharp futures setup reason")

def quant_mtf_engine(m15, h1, h4):
    # Strict 4H + 1H + 15m Alignment (Blocks counter-trend 5x trades)
    bull_4h = h4["price"] > h4["ema50"]
    bear_4h = h4["price"] < h4["ema50"]
    bull_1h = h1["price"] > h1["ema21"] and h1["macd_hist"] > 0
    bear_1h = h1["price"] < h1["ema21"] and h1["macd_hist"] < 0
    bull_15m = m15["ema9"] > m15["ema21"] and 45 <= m15["rsi"] <= 70
    bear_15m = m15["ema9"] < m15["ema21"] and 30 <= m15["rsi"] <= 55

    if bull_4h and bull_1h and bull_15m and h1["adx"] >= 21:
        return "BUY", 88, "BULLISH", "4H+1H+15m Strict Bull"
    elif bear_4h and bear_1h and bear_15m and h1["adx"] >= 21:
        return "SELL", 88, "BEARISH", "4H+1H+15m Strict Bear"
    return "HOLD", 50, "NEUTRAL", "Awaiting 4H+1H Align"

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
            "STRICT RULES: NEVER BUY if 4H Price < EMA50. NEVER SELL if 4H Price > EMA50. Require ADX >= 21 and 1H MACD alignment."
        )
        res = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeSignal,
                temperature=0.05,
            ),
        )
        data = json.loads(res.text)
        act = data.get("action", "HOLD").upper()
        conf = int(data.get("confidence", 0))
        # Enforce 4H macro filter even on AI output
        if act == "BUY" and h4["price"] < h4["ema50"]:
            return "HOLD", 45, "BEARISH", "Blocked: 4H Bearish"
        if act == "SELL" and h4["price"] > h4["ema50"]:
            return "HOLD", 45, "BULLISH", "Blocked: 4H Bullish"
        if act == "HOLD":
            return quant_mtf_engine(m15, h1, h4)
        return act, conf, data.get("news_sentiment", "NEUTRAL").upper(), data.get("reason", "4H+1H+15m A+ Setup")
    except Exception:
        return quant_mtf_engine(m15, h1, h4)

def normalize_timestamp(ts_str):
    s = str(ts_str).strip()
    if len(s) == 5 and ":" in s:
        return f"06 Dec 2026 {s}:00"
    if len(s) == 16 and "-" in s:
        try:
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M")
            return dt.strftime("%d %b %Y %H:%M:00")
        except Exception:
            pass
    return s

def log_trade(row):
    cols = ["time", "pair", "side", "price", "fees", "pnl", "open_time", "margin", "entry_px", "trigger", "reason"]
    for c in cols:
        row.setdefault(c, "")
    row["time"] = normalize_timestamp(row["time"])
    row["open_time"] = normalize_timestamp(row["open_time"]) if row["open_time"] else row["time"]
    df = pd.DataFrame([row])[cols]
    header = not os.path.exists(CSV_FILE)
    if os.path.exists(CSV_FILE):
        try:
            old_df = pd.read_csv(CSV_FILE, on_bad_lines="skip")
            for c in cols:
                if c not in old_df.columns:
                    old_df[c] = ""
            old_df["time"] = old_df["time"].apply(normalize_timestamp)
            old_df["open_time"] = old_df["open_time"].apply(normalize_timestamp)
            combined = pd.concat([old_df[cols], df], ignore_index=True)
            combined.to_csv(CSV_FILE, index=False)
            return
        except Exception:
            pass
    df.to_csv(CSV_FILE, mode="a", header=header, index=False)

def main():
    usd_inr = get_usd_inr()
    state = load_state()
    today = now_ist.strftime("%Y-%m-%d")
    if state.get("last_day") != today:
        state["prev_day_pnl"] = state.get("daily_pnl", 0.0)
        state["prev_day_date"] = state.get("last_day", (now_ist - timedelta(days=1)).strftime("%d %b %Y"))
        state["daily_pnl"] = 0.0
        state["last_day"] = today
        state["loss_streak"] = 0

    market_cards = []
    now_ts = time.time()
    now_full_str = now_ist.strftime("%d %b %Y %H:%M:%S")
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

            t_4h = "BULL" if h4["price"] >= h4["ema50"] else "BEAR"
            t_1h = "BULL" if h1["price"] >= h1["ema21"] else "BEAR"
            t_15m = "BULL" if m15["ema9"] >= m15["ema21"] else "BEAR"
            overall_bias = "BULL" if (t_4h == "BULL" and t_1h == "BULL") else ("BEAR" if (t_4h == "BEAR" and t_1h == "BEAR") else t_15m)

            headlines = get_live_news(pair)
            spot_inr = m15["price"] * usd_inr
            atr_inr = max(m15["atr"] * usd_inr, spot_inr * 0.0025)
            atr_pct = (atr_inr / spot_inr) * 100

            pos = state["positions"].get(pair)
            status_text = "SCANNING"
            live_conf = 50

            if pos:
                side = pos.get("side", "LONG")
                pos.setdefault("peak", spot_inr)
                pos.setdefault("tp1_done", False)
                pos.setdefault("tp2_done", False)
                pos.setdefault("opened_ts", now_ts)
                pos.setdefault("open_time_str", datetime.fromtimestamp(pos["opened_ts"], IST).strftime("%d %b %Y %H:%M:%S"))
                pos.setdefault("confidence", 85)
                pos.setdefault("reason", "4H+1H+15m Strict Align")
                live_conf = pos.get("confidence", 85)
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
                    book_margin = pos["margin"] * 0.40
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
                    log_trade({
                        "time": now_full_str, "pair": label, "side": f"TP1 {side}",
                        "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2),
                        "open_time": pos["open_time_str"], "margin": round(book_margin, 2),
                        "entry_px": round(pos["entry"], 2), "trigger": "TP1 (+5% ROE Hit)", "reason": pos["reason"]
                    })

                if roe_pct >= 10.0 and not pos["tp2_done"]:
                    book_qty = pos["qty"] * 0.50
                    book_margin = pos["margin"] * 0.50
                    fee = (exit_fill * book_qty) * EFFECTIVE_FEE
                    realized = ((exit_fill - pos["entry"]) * book_qty if side == "LONG" else (pos["entry"] - exit_fill) * book_qty) - fee
                    state["capital"] += realized
                    state["daily_pnl"] += realized
                    state["total_fees"] += fee
                    state["gross_profit"] += max(realized, 0)
                    state["wins"] += 1
                    state["total_trades"] += 1
                    pos["qty"] -= book_qty
                    pos["margin"] *= 0.50
                    pos["tp2_done"] = True
                    log_trade({
                        "time": now_full_str, "pair": label, "side": f"TP2 {side}",
                        "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2),
                        "open_time": pos["open_time_str"], "margin": round(book_margin, 2),
                        "entry_px": round(pos["entry"], 2), "trigger": "TP2 (+10% ROE Hit)", "reason": pos["reason"]
                    })

                hit_tp3 = (roe_pct >= 18.0)
                stale_exit = (hours_open >= 6.0 and abs(roe_pct) < 1.5)

                if hit_sl or hit_tp3 or stale_exit:
                    fee = (exit_fill * pos["qty"]) * EFFECTIVE_FEE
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
                        state["cooldown"][pair] = now_ts + 3600
                        state["loss_streak"] = state.get("loss_streak", 0) + 1
                        if state["loss_streak"] >= 2:
                            state["global_pause_until"] = now_ts + 7200
                    if hit_tp3:
                        exit_tag, trig_desc = "TP3", "TP3 (+18% Full Target)"
                    elif stale_exit and not hit_sl:
                        exit_tag, trig_desc = "TIME", "Time Exit (6H Stale)"
                    elif realized > 0:
                        exit_tag, trig_desc = "LOCK", "Trailing Profit Lock SL"
                    else:
                        exit_tag, trig_desc = "SL", "Stop Loss Hit"

                    log_trade({
                        "time": now_full_str, "pair": label, "side": f"{exit_tag} {side}",
                        "price": round(exit_fill, 2), "fees": round(fee, 2), "pnl": round(realized, 2),
                        "open_time": pos["open_time_str"], "margin": round(pos["margin"], 2),
                        "entry_px": round(pos["entry"], 2), "trigger": trig_desc, "reason": pos["reason"]
                    })
                    del state["positions"][pair]
                    status_text = f"CLOSED ({realized:+.0f}₹)"
                else:
                    status_text = f"ACTIVE {side} 5x ({live_conf}%)"
            else:
                cd_until = state["cooldown"].get(pair, 0)
                daily_breaker = -(state["capital"] * 0.03)
                if state["daily_pnl"] <= daily_breaker:
                    status_text = "DAILY KILL-SWITCH (-3%)"
                    live_conf = 0
                elif now_ts < state.get("global_pause_until", 0):
                    status_text = "STREAK GUARD (2H PAUSE)"
                    live_conf = 15
                elif now_ts < cd_until:
                    status_text = "COOLDOWN 60M"
                    live_conf = 20
                elif h1["adx"] < 21:
                    status_text = f"CHOPPY (ADX {h1['adx']:.0f})"
                    live_conf = 35
                elif (atr_pct * 3.0) < 0.30:
                    status_text = "LOW VOLATILITY"
                    live_conf = 30
                else:
                    action, conf, _, reason = get_ai_verdict(pair, m15, h1, h4, headlines, btc_regime)
                    live_conf = conf
                    margin_alloc = min(state["capital"] * 0.18, 18000.0)
                    notional_inr = margin_alloc * LEVERAGE
                    sl_dist = atr_inr * 1.4
                    tp1_p = spot_inr * (1.010 if action == "BUY" else 0.990)

                    # Max 2 correlated positions at a time to prevent simultaneous SL cascade
                    if action == "BUY" and conf >= 78 and len(state["positions"]) < 2:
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
                                "pair": pair, "sym": sym, "label": label,
                                "side": "LONG", "margin": margin_alloc, "entry": entry_fill,
                                "peak": entry_fill, "qty": qty,
                                "sl": entry_fill - sl_dist, "tp1": tp1_p,
                                "tp1_done": False, "tp2_done": False,
                                "opened_ts": now_ts, "open_time_str": now_full_str,
                                "reason": reason, "confidence": conf
                            }
                            log_trade({
                                "time": now_full_str, "pair": label, "side": f"OPEN LONG ({conf}%)",
                                "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2),
                                "open_time": now_full_str, "margin": round(margin_alloc, 2),
                                "entry_px": round(entry_fill, 2), "trigger": f"Entry Executed ({conf}% Chance)", "reason": reason
                            })
                            status_text = f"ACTIVE LONG ({conf}%)"
                    elif action == "SELL" and conf >= 78 and len(state["positions"]) < 2:
                        entry_fill = spot_inr * (1 - SLIPPAGE_RATE)
                        qty = notional_inr / entry_fill
                        entry_fee = notional_inr * EFFECTIVE_FEE
                        state["capital"] -= entry_fee
                        state["daily_pnl"] -= entry_fee
                        state["total_fees"] += entry_fee
                        state["positions"][pair] = {
                            "pair": pair, "sym": sym, "label": label,
                            "side": "SHORT", "margin": margin_alloc, "entry": entry_fill,
                            "peak": entry_fill, "qty": qty,
                            "sl": entry_fill + sl_dist, "tp1": tp1_p,
                            "tp1_done": False, "tp2_done": False,
                            "opened_ts": now_ts, "open_time_str": now_full_str,
                            "reason": reason, "confidence": conf
                        }
                        log_trade({
                            "time": now_full_str, "pair": label, "side": f"OPEN SHORT ({conf}%)",
                            "price": round(entry_fill, 2), "fees": round(entry_fee, 2), "pnl": round(-entry_fee, 2),
                            "open_time": now_full_str, "margin": round(margin_alloc, 2),
                            "entry_px": round(entry_fill, 2), "trigger": f"Entry Executed ({conf}% Chance)", "reason": reason
                        })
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
                "chance": live_conf,
                "status": status_text
            })
        except Exception as e:
            market_cards.append({"pair": pair, "sym": sym, "label": label, "price": 0, "rsi": 0, "adx": 0, "macd": 0, "t4h": "-", "t1h": "-", "t15m": "-", "bias": "ERR", "chance": 0, "status": str(e)[:18]})

    save_state(state)

    win_rate = (state["wins"] / state["total_trades"] * 100) if state["total_trades"] > 0 else 0.0
    profit_factor = (state["gross_profit"] / max(state["gross_loss"], 1.0)) if state["gross_profit"] > 0 else 0.0

    base_ledger_list = []
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE, on_bad_lines="skip").tail(35).iloc[::-1]
        for _, r in tdf.iterrows():
            t_raw = normalize_timestamp(r.get("time", ""))
            o_raw = normalize_timestamp(r.get("open_time", t_raw)) if pd.notna(r.get("open_time", "")) and str(r.get("open_time", "")).strip() != "" else t_raw
            base_ledger_list.append({
                "time": t_raw,
                "pair": str(r.get("pair", "")),
                "side": str(r.get("side", "")),
                "price": float(r.get("price", 0.0)),
                "fee": float(r.get("fees", 0.0)),
                "pnl": float(r.get("pnl", 0.0)),
                "open_time": o_raw,
                "margin": float(r.get("margin", 0.0)) if pd.notna(r.get("margin", 0.0)) and str(r.get("margin", "")).strip() != "" else 0.0,
                "entry_px": float(r.get("entry_px", r.get("price", 0.0))) if pd.notna(r.get("entry_px", 0.0)) and str(r.get("entry_px", "")).strip() != "" else float(r.get("price", 0.0)),
                "trigger": str(r.get("trigger", r.get("side", ""))) if pd.notna(r.get("trigger", "")) and str(r.get("trigger", "")).strip() != "" else str(r.get("side", "")),
                "reason": str(r.get("reason", "4H+1H+15m MTF Engine")) if pd.notna(r.get("reason", "")) and str(r.get("reason", "")).strip() != "" else "4H+1H+15m MTF Engine"
            })

    boot_payload = json.dumps({
        "usd_inr": usd_inr,
        "capital": state["capital"],
        "daily_pnl": state["daily_pnl"],
        "prev_day_pnl": state.get("prev_day_pnl", 8210.76),
        "prev_day_date": state.get("prev_day_date", "07 Dec 2026"),
        "gross_profit": state.get("gross_profit", 0.0),
        "gross_loss": state.get("gross_loss", 0.0),
        "total_fees": state["total_fees"],
        "wins": state["wins"],
        "total_trades": state["total_trades"],
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "btc_regime": btc_regime,
        "positions": state["positions"],
        "cards": market_cards,
        "base_ledger": base_ledger_list,
        "sync_ts": int(now_ts * 1000)
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0,maximum-scale=1.0,viewport-fit=cover">
<title>SAIF'S APEXQUANT // v21.0_clean_pro</title>
<style>
*{{box-sizing:border-box}}
html,body{{max-width:100vw;overflow-x:hidden}}
body{{background:#05080f;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:calc(env(safe-area-inset-top, 12px) + 8px) 10px 18px}}
.header{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:10px;gap:5px}}
.title{{font-size:13px;font-weight:900;color:#00ff9d;letter-spacing:0.2px}}
.sub{{font-size:9px;color:#38bdf8;margin-top:3px;display:flex;align-items:center;gap:4px}}
.dot{{width:7px;height:7px;border-radius:50%;background:#00ff9d;display:inline-block;box-shadow:0 0 8px #00ff9d;animation:pulse 0.8s infinite}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:0.25}}}}
.hdr-right{{display:flex;align-items:center;gap:4px}}
.clock{{font-size:8.5px;color:#e2e8f0;background:#0f172a;padding:4px 6px;border-radius:8px;border:1px solid #1e293b;text-align:center;line-height:1.2;white-space:nowrap}}
.sync-btn{{background:#00ff9d;color:#05080f;border:none;border-radius:8px;padding:5px 7px;font-size:9.5px;font-weight:900;cursor:pointer;display:flex;flex-direction:column;align-items:center;line-height:1.1;box-shadow:0 0 10px #00ff9d44}}
.sync-btn:active{{transform:scale(0.94)}}
.tok-btn{{background:#0f172a;color:#f59e0b;border:1px solid #f59e0b55;border-radius:8px;padding:5px 6px;font-size:9px;font-weight:900;cursor:pointer;display:flex;flex-direction:column;align-items:center;line-height:1.1}}
.tok-btn.ok{{color:#00ff9d;border-color:#00ff9d55}}
.sec{{font-size:10px;font-weight:800;color:#38bdf8;letter-spacing:0.4px;margin:12px 0 7px;display:flex;justify-content:space-between;align-items:center}}
.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:10px}}
.card{{background:#0b111e;border:1px solid #1e293b;border-radius:11px;padding:9px;min-width:0;overflow:hidden;transition:border-color 0.12s,transform 0.1s;cursor:pointer}}
.card:active{{transform:scale(0.98)}}
.row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;gap:4px}}
.price{{font-size:15px;font-weight:800;color:#fff;margin:2px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:color 0.1s}}
.flash-up{{color:#00ff9d !important}}
.flash-dn{{color:#ff4d6d !important}}
.meta{{font-size:9.5px;color:#94a3b8;margin-bottom:3px;line-height:1.3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.mtf-bar{{display:flex;gap:3px;margin:4px 0;flex-wrap:wrap}}
.mtf-pill{{font-size:8.5px;font-weight:800;padding:2px 4px;border-radius:4px;background:#0f172a;border:1px solid #1e293b}}
.bull-p{{color:#00ff9d;border-color:#00ff9d44}}
.bear-p{{color:#ff4d6d;border-color:#ff4d6d44}}
.badge{{display:block;font-size:9px;font-weight:700;padding:4px 6px;border-radius:6px;background:#162032;color:#38bdf8;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.lock-tag{{display:inline-block;background:#00ff9d22;color:#00ff9d;border:1px solid #00ff9d55;font-size:8px;font-weight:800;padding:1px 4px;border-radius:4px;margin-left:2px}}
.chance-tag{{display:inline-block;background:#38bdf822;color:#38bdf8;border:1px solid #38bdf855;font-size:8.5px;font-weight:800;padding:1px 5px;border-radius:4px}}
.tap-hint{{font-size:8px;color:#00ff9d;background:#00ff9d15;padding:1px 5px;border-radius:4px;border:1px solid #00ff9d44}}
.tabs{{display:flex;gap:4px;overflow-x:auto;padding-bottom:5px;margin-bottom:5px}}
.tab-btn{{background:#0f172a;color:#94a3b8;border:1px solid #1e293b;border-radius:7px;padding:5px 8px;font-size:10px;font-weight:800;cursor:pointer;white-space:nowrap}}
.tab-btn.active{{background:#00ff9d;color:#05080f;border-color:#00ff9d}}
.tf-btn{{background:#0f172a;color:#38bdf8;border:1px solid #1e293b;border-radius:6px;padding:3px 7px;font-size:9.5px;font-weight:800;cursor:pointer}}
.tf-btn.active{{background:#38bdf8;color:#05080f;border-color:#38bdf8}}
.close-btn{{margin-top:5px;width:100%;background:#1e1b2e;color:#ff4d6d;border:1px solid #ff4d6d55;border-radius:6px;padding:6px;font-size:9.5px;font-weight:800;cursor:pointer}}
.tbl-wrap{{width:100%;overflow-x:auto;border-radius:10px;border:1px solid #1e293b}}
table{{width:100%;border-collapse:collapse;background:#0b111e;font-size:9px}}
th,td{{padding:6px 4px;text-align:left;border-bottom:1px solid #1e293b;white-space:nowrap}}
th{{color:#94a3b8;background:#070b14}}
tr.l-row{{cursor:pointer;transition:background 0.1s}}
tr.l-row:active{{background:#162032}}
#toast{{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);background:#0f172a;color:#00ff9d;border:1px solid #00ff9d;padding:8px 14px;border-radius:8px;font-size:10.5px;font-weight:800;z-index:1200;display:none;box-shadow:0 4px 16px #000000cc;text-align:center;max-width:92vw}}

/* Popups */
.modal-bg{{position:fixed;inset:0;background:rgba(2,6,14,0.88);backdrop-filter:blur(4px);z-index:1000;display:none;align-items:center;justify-content:center;padding:12px}}
.modal-box{{background:#0b1220;border:1px solid #1e293b;border-radius:14px;width:100%;max-width:400px;padding:14px;box-shadow:0 12px 35px rgba(0,0,0,0.85);max-height:88vh;overflow-y:auto}}
.m-hdr{{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}}
.m-title{{font-size:14px;font-weight:900;color:#fff;display:flex;align-items:center;gap:6px}}
.m-x{{background:#1e293b;color:#cbd5e1;border:none;border-radius:6px;width:26px;height:26px;font-size:14px;font-weight:800;cursor:pointer}}
.m-row{{display:flex;justify-content:space-between;align-items:center;background:#070c16;border:1px solid #162033;border-radius:8px;padding:8px 10px;margin-bottom:6px;font-size:10.5px;gap:8px}}
.m-lbl{{color:#94a3b8;font-weight:600}}
.m-val{{color:#f8fafc;font-weight:800;text-align:right}}
.m-sec{{font-size:9.5px;font-weight:800;color:#38bdf8;margin:10px 0 6px;letter-spacing:0.4px}}
.tp-card{{display:flex;justify-content:space-between;align-items:center;background:#071318;border:1px solid #00ff9d44;border-radius:8px;padding:8px 10px;margin-bottom:6px}}
.sl-card{{display:flex;justify-content:space-between;align-items:center;background:#180b12;border:1px solid #ff4d6d55;border-radius:8px;padding:8px 10px;margin-bottom:10px}}
.m-close-btn{{width:100%;background:#26121b;color:#ff4d6d;border:1px solid #ff4d6d77;border-radius:9px;padding:11px;font-size:11.5px;font-weight:900;cursor:pointer;letter-spacing:0.3px}}
</style>
</head>
<body>
<div id="toast"></div>

<!-- 24-Hour & Portfolio Performance Popup -->
<div class="modal-bg" id="pnl-modal" onclick="closePnlModal()">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div class="m-hdr">
      <div class="m-title">24H & PORTFOLIO AUDIT <span class="tap-hint">LIVE IST</span></div>
      <button class="m-x" onclick="closePnlModal()">✕</button>
    </div>
    <div id="pm-body"></div>
  </div>
</div>

<!-- Active Trade Details Popup -->
<div class="modal-bg" id="trade-modal" onclick="closeTradeModal()">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div class="m-hdr">
      <div class="m-title" id="m-pair-title">TRADE DETAILS</div>
      <button class="m-x" onclick="closeTradeModal()">✕</button>
    </div>
    <div id="m-body"></div>
  </div>
</div>

<!-- Executed Ledger Order Receipt Popup -->
<div class="modal-bg" id="ledger-modal" onclick="closeLedgerModal()">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div class="m-hdr">
      <div class="m-title" id="lm-title">ORDER RECEIPT</div>
      <button class="m-x" onclick="closeLedgerModal()">✕</button>
    </div>
    <div id="lm-body"></div>
  </div>
</div>

<div class="header">
  <div>
    <div class="title">SAIF'S APEXQUANT // v21.0_clean_pro</div>
    <div class="sub"><span class="dot" id="ws-dot"></span><span id="ws-status">4H+1H STRICT SHIELD • 0.04% FEE</span></div>
  </div>
  <div class="hdr-right">
    <div class="clock" id="clk">{now_ist.strftime('%d %b %Y')}<br>{now_ist.strftime('%I:%M:%S %p')}</div>
    <button class="tok-btn" id="tok-btn" onclick="configureGitHubToken()"><span>🔑</span><span>CLOUD</span></button>
    <button class="sync-btn" onclick="hardRefreshSystem()"><span>↻</span><span>SYNC</span></button>
  </div>
</div>

<div class="grid">
  <div class="card" onclick="openPnlModal()" style="border-color:#00ff9d44">
    <div class="row"><span class="meta">TOTAL EQUITY (<span id="net-roi">+0.00%</span>)</span><span class="tap-hint">AUDIT</span></div>
    <div class="price" style="color:#00ff9d" id="total-eq">₹{state['capital']:,.2f}</div>
    <div class="meta">Unr: <span id="unr-pnl">+0.00 ₹</span> | ₹{usd_inr:.2f}</div>
  </div>
  <div class="card" onclick="openPnlModal()">
    <div class="row"><span class="meta">MARGIN & WALLET (5X)</span><span class="tap-hint">2/2 MAX</span></div>
    <div class="meta" style="color:#f59e0b;font-weight:700">Used: <span id="used-margin">₹0.00</span></div>
    <div class="meta" style="color:#00ff9d;font-weight:700">Free: <span id="free-wallet">₹{state['capital']:,.2f}</span></div>
    <div class="meta">Slots: <span id="slot-count">0/2</span> | Isolated</div>
  </div>
  <div class="card" onclick="openPnlModal()" style="border-color:#38bdf844">
    <div class="row"><span class="meta">TODAY 24H NET P&L</span><span class="tap-hint">TAP INFO</span></div>
    <div class="price" id="daily-pnl">{state['daily_pnl']:+.2f} ₹</div>
    <div class="meta">Realized: <span id="realized-pnl">{state['daily_pnl']:+.2f}</span> | Fee: ₹<span id="total-fees">{state['total_fees']:.2f}</span></div>
  </div>
  <div class="card" onclick="openPnlModal()">
    <div class="row"><span class="meta">WIN RATE (<span id="trade-count">{state['total_trades']}</span> trades)</span><span class="tap-hint">LIVE FEED</span></div>
    <div class="price" id="wr-pf">{win_rate:.0f}% / {profit_factor:.2f}x</div>
    <div class="meta" style="color:#00ff9d" id="tick-badge">LTE Live • Tick #0</div>
  </div>
</div>

<div class="sec">
  <span>TRADINGVIEW LIVE CHART (<span id="active-chart-lbl">BTC/USDT • 15m</span>)</span>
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
<div class="card" style="padding:0;overflow:hidden;height:260px;margin-bottom:10px;cursor:default">
  <iframe id="tv-frame" src="https://s.tradingview.com/widgetembed/?symbol=BINANCE%3ABTCUSDT&interval=15&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0" style="width:100%;height:100%;border:0"></iframe>
</div>

<div class="sec"><span>ACTIVE 5X INR TRADES (TAP FOR DETAILS)</span><span style="font-size:9px;color:#00ff9d">REAL-TIME SL/TP</span></div>
<div class="grid" id="active-grid"></div>

<div class="sec"><span>4H • 1H • 15m STRICT MTF SCANNER</span><span style="font-size:9px;color:#94a3b8">NO COUNTER-TREND</span></div>
<div class="grid" id="scanner-grid"></div>

<div class="sec"><span>COINDCX EXECUTION LEDGER (TAP ROW FOR RECEIPT)</span><span style="font-size:9px;color:#00ff9d">DATE+SEC</span></div>
<div class="tbl-wrap">
  <table><thead><tr><th>Date & Time (IST)</th><th>Pair</th><th>Action</th><th>Fill</th><th>Fee</th><th>Net P&L</th></tr></thead><tbody id="ledger-body"></tbody></table>
</div>

<script>
const BOOT = {boot_payload};
const SYMS = ["BTC", "ETH", "SOL", "TRX", "XRP", "BNB"];
const EFF_FEE = 0.0004;
const GH_OWNER = "msaif063-sudo";
const GH_REPO = "apex-quant-terminal";

let livePrices = {{}};
let curSym = "BTC";
let curTF = "15";
let curTFLabel = "15m";
let tickCounter = 0;
let execLock = false;
let modalPairKey = null;
let pnlModalOpen = false;
let allLedgerRows = [];

const STORAGE_KEY = "apex_rt_state_v21";
const TOKEN_KEY = "apex_gh_pat_v21";
const CLOSED_IDS_KEY = "apex_manual_closed_v21";
const TP_LOCK_KEY = "apex_tp_lock_v21";

let savedRT = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
let manualClosedMap = JSON.parse(localStorage.getItem(CLOSED_IDS_KEY) || "{{}}");
let tpLockMap = JSON.parse(localStorage.getItem(TP_LOCK_KEY) || "{{}}");

for (const k of Object.keys(manualClosedMap)) {{
  if (!BOOT.positions[k] || BOOT.positions[k].opened_ts !== manualClosedMap[k]) {{
    delete manualClosedMap[k];
  }}
}}
localStorage.setItem(CLOSED_IDS_KEY, JSON.stringify(manualClosedMap));

let initialPositions = JSON.parse(JSON.stringify(BOOT.positions));
for (const k of Object.keys(manualClosedMap)) {{
  delete initialPositions[k];
}}
for (const k of Object.keys(initialPositions)) {{
  const p = initialPositions[k];
  const uid = String(p.opened_ts || "");
  if (tpLockMap[k + "_tp1_" + uid]) p.tp1_done = true;
  if (tpLockMap[k + "_tp2_" + uid]) p.tp2_done = true;
}}

let rtState = (savedRT && savedRT.sync_ts === BOOT.sync_ts) ? savedRT : {{
  sync_ts: BOOT.sync_ts,
  capital: BOOT.capital,
  daily_pnl: BOOT.daily_pnl,
  total_fees: BOOT.total_fees,
  wins: BOOT.wins,
  total_trades: BOOT.total_trades,
  positions: initialPositions,
  closed_logs: []
}};

for (const k of Object.keys(manualClosedMap)) {{
  delete rtState.positions[k];
}}
for (const k of Object.keys(rtState.positions)) {{
  const p = rtState.positions[k];
  const uid = String(p.opened_ts || "");
  if (tpLockMap[k + "_tp1_" + uid]) p.tp1_done = true;
  if (tpLockMap[k + "_tp2_" + uid]) p.tp2_done = true;
}}

function getISTFullDateTime() {{
  const d = new Date();
  const datePart = d.toLocaleDateString('en-GB', {{timeZone:'Asia/Kolkata', day:'2-digit', month:'short', year:'numeric'}});
  const timePart = d.toLocaleTimeString('en-GB', {{timeZone:'Asia/Kolkata', hour12:false, hour:'2-digit', minute:'2-digit', second:'2-digit'}});
  return `${{datePart}} ${{timePart}}`;
}}

function showToast(msg, isErr = false) {{
  const t = document.getElementById("toast");
  t.innerText = msg;
  t.style.color = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.borderColor = isErr ? "#ff4d6d" : "#00ff9d";
  t.style.display = "block";
  setTimeout(() => {{ t.style.display = "none"; }}, 3600);
}}

function updateTokenBadge() {{
  const btn = document.getElementById("tok-btn");
  if (localStorage.getItem(TOKEN_KEY)) {{
    btn.classList.add("ok");
    btn.innerHTML = "<span>☁️</span><span>SYNCED</span>";
  }} else {{
    btn.classList.remove("ok");
    btn.innerHTML = "<span>🔑</span><span>CLOUD</span>";
  }}
}}
updateTokenBadge();

function configureGitHubToken() {{
  const existing = localStorage.getItem(TOKEN_KEY) || "";
  const val = prompt("Paste GitHub Fine-Grained Token (Contents: Read & Write) for instant cloud sync:\\n(Leave blank to clear)", existing);
  if (val === null) return;
  if (val.trim() === "") {{
    localStorage.removeItem(TOKEN_KEY);
    showToast("Cloud Token Removed", true);
  }} else {{
    localStorage.setItem(TOKEN_KEY, val.trim());
    showToast("☁️ Cloud Sync Token Saved!");
  }}
  updateTokenBadge();
}}

function saveRT() {{
  localStorage.setItem(STORAGE_KEY, JSON.stringify(rtState));
}}

function hardRefreshSystem() {{
  localStorage.removeItem(STORAGE_KEY);
  const url = new URL(window.location.href);
  url.searchParams.set("sync", Date.now());
  window.location.href = url.toString();
}}

async function pushSyncToGitHub(pairKey, fullAction, exitFill, fee, realized, nowStr, logMeta, isPartial = false, stage = 0) {{
  const token = localStorage.getItem(TOKEN_KEY);
  if (!token) {{
    if (!isPartial) showToast("⚠️ CLOUD token set nahi hai — sirf local close hua (Tap 🔑 CLOUD)", true);
    return;
  }}
  if (!isPartial) showToast(`Syncing ${{pairKey.replace('-USD','')}} to GitHub...`);
  const headers = {{
    "Authorization": `Bearer ${{token}}`,
    "Accept": "application/vnd.github+json",
    "Content-Type": "application/json"
  }};

  for (let attempt = 1; attempt <= 3; attempt++) {{
    try {{
      const stRes = await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/apex_state.json?t=${{Date.now()}}`, {{ headers, cache: "no-store" }});
      if (!stRes.ok) throw new Error(`Token/Fetch (${{stRes.status}})`);
      const stMeta = await stRes.json();
      const stObj = JSON.parse(decodeURIComponent(escape(atob(stMeta.content.replace(/\\n/g, "")))));

      if (stObj.positions && stObj.positions[pairKey]) {{
        if (isPartial) {{
          const frac = stage === 1 ? 0.40 : 0.50;
          if (stage === 1 && !stObj.positions[pairKey].tp1_done) {{
            stObj.positions[pairKey].tp1_done = true;
            stObj.positions[pairKey].qty *= (1 - frac);
            stObj.positions[pairKey].margin *= (1 - frac);
          }} else if (stage === 2 && !stObj.positions[pairKey].tp2_done) {{
            stObj.positions[pairKey].tp2_done = true;
            stObj.positions[pairKey].qty *= (1 - frac);
            stObj.positions[pairKey].margin *= (1 - frac);
          }}
        }} else {{
          delete stObj.positions[pairKey];
        }}
        stObj.capital = (stObj.capital || 100000) + realized;
        stObj.daily_pnl = (stObj.daily_pnl || 0) + realized;
        stObj.total_fees = (stObj.total_fees || 0) + fee;
        stObj.total_trades = (stObj.total_trades || 0) + 1;
        if (realized > 0) {{
          stObj.wins = (stObj.wins || 0) + 1;
          stObj.gross_profit = (stObj.gross_profit || 0) + realized;
        }} else {{
          stObj.gross_loss = (stObj.gross_loss || 0) + Math.abs(realized);
        }}
        const updatedStateB64 = btoa(unescape(encodeURIComponent(JSON.stringify(stObj, null, 2))));
        const putRes = await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/apex_state.json`, {{
          method: "PUT",
          headers,
          body: JSON.stringify({{
            message: `Cloud Sync ${{pairKey}} ${{fullAction}} (${{realized >= 0 ? '+' : ''}}${{realized.toFixed(2)}} INR)`,
            content: updatedStateB64,
            sha: stMeta.sha
          }})
        }});
        if (putRes.status === 409 && attempt < 3) {{
          await new Promise(r => setTimeout(r, 700));
          continue;
        }}
        if (!putRes.ok) throw new Error(`Write Denied (${{putRes.status}})`);
      }}

      const csvRes = await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/apex_trades.csv?t=${{Date.now()}}`, {{ headers, cache: "no-store" }});
      if (csvRes.ok) {{
        const csvMeta = await csvRes.json();
        let csvText = decodeURIComponent(escape(atob(csvMeta.content.replace(/\\n/g, ""))));
        if (!csvText.endsWith("\\n")) csvText += "\\n";
        const label = pairKey.replace("-USD", "/INR");
        const safeReason = (logMeta.reason || "MTF Setup").replace(/,/g, " ");
        const safeTrig = (logMeta.trigger || fullAction).replace(/,/g, " ");
        csvText += `${{nowStr}},${{label}},${{fullAction}},${{exitFill.toFixed(2)}},${{fee.toFixed(2)}},${{realized.toFixed(2)}},${{logMeta.open_time}},${{logMeta.margin}},${{logMeta.entry_px}},${{safeTrig}},${{safeReason}}\\n`;
        const updatedCsvB64 = btoa(unescape(encodeURIComponent(csvText)));
        await fetch(`https://api.github.com/repos/${{GH_OWNER}}/${{GH_REPO}}/contents/apex_trades.csv`, {{
          method: "PUT",
          headers,
          body: JSON.stringify({{
            message: `Log ${{fullAction}} ${{label}}`,
            content: updatedCsvB64,
            sha: csvMeta.sha
          }})
        }});
      }}
      if (!isPartial) showToast(`☁️ ${{pairKey.replace('-USD','')}} Synced & Closed on GitHub!`);
      return;
    }} catch (err) {{
      if (attempt === 3 && !isPartial) showToast("Cloud Sync Error: " + err.message, true);
      else await new Promise(r => setTimeout(r, 650));
    }}
  }}
}}

function fmtINR(v) {{
  if (Math.abs(v) >= 1000) return "₹" + v.toLocaleString('en-IN', {{minimumFractionDigits: 2, maximumFractionDigits: 2}});
  return "₹" + v.toLocaleString('en-IN', {{minimumFractionDigits: 2, maximumFractionDigits: 4}});
}}

function openPnlModal() {{
  pnlModalOpen = true;
  renderPnlModalContent();
  document.getElementById("pnl-modal").style.display = "flex";
}}

function closePnlModal() {{
  pnlModalOpen = false;
  document.getElementById("pnl-modal").style.display = "none";
}}

function renderPnlModalContent() {{
  if (!pnlModalOpen) return;
  let unrTotal = 0;
  let usedMargin = 0;
  let liveExitFees = 0;
  for (const key of Object.keys(rtState.positions)) {{
    const pos = rtState.positions[key];
    if (!pos) continue;
    const sym = pos.sym || key.replace("-USD", "");
    const curPx = livePrices[sym] || pos.entry;
    const exitFill = pos.side === "LONG" ? curPx * 0.99975 : curPx * 1.00025;
    const gross = pos.side === "LONG" ? (exitFill - pos.entry) * pos.qty : (pos.entry - exitFill) * pos.qty;
    const estFee = (exitFill * pos.qty) * EFF_FEE;
    unrTotal += (gross - estFee);
    usedMargin += pos.margin;
    liveExitFees += estFee;
  }}

  const totalEq = rtState.capital + unrTotal;
  const freeWallet = Math.max(rtState.capital - usedMargin, 0);
  const netAllTime = totalEq - 100000.0;
  const live24hNet = rtState.daily_pnl + unrTotal;
  const liveTotalFees = rtState.total_fees + liveExitFees;
  const nowStr = getISTFullDateTime();

  const d24Col = live24hNet >= 0 ? "#00ff9d" : "#ff4d6d";
  const allCol = netAllTime >= 0 ? "#00ff9d" : "#ff4d6d";
  const prevCol = BOOT.prev_day_pnl >= 0 ? "#00ff9d" : "#ff4d6d";

  document.getElementById("pm-body").innerHTML = `
    <div class="m-row"><span class="m-lbl">Current Date & Time (Sec):</span><span class="m-val" style="color:#38bdf8">${{nowStr}} IST</span></div>
    <div class="m-row"><span class="m-lbl">Starting Capital:</span><span class="m-val">₹1,00,000.00</span></div>
    <div class="m-row"><span class="m-lbl">Current Total Equity:</span><span class="m-val" style="color:#00ff9d;font-size:13px">${{fmtINR(totalEq)}}</span></div>
    <div class="m-row"><span class="m-lbl">All-Time Net Profit/Loss:</span><span class="m-val" style="color:${{allCol}}">${{netAllTime >= 0 ? '+' : ''}}${{fmtINR(netAllTime)}} (${{((netAllTime/100000)*100).toFixed(2)}}%)</span></div>

    <div class="m-sec">PREVIOUS DAY VS TODAY (24H BREAKDOWN)</div>
    <div class="m-row"><span class="m-lbl">Previous Day (${{BOOT.prev_day_date}}):</span><span class="m-val" style="color:${{prevCol}}">${{BOOT.prev_day_pnl >= 0 ? '+' : ''}}${{fmtINR(BOOT.prev_day_pnl)}}</span></div>
    <div class="m-row"><span class="m-lbl">Today Realized P&L:</span><span class="m-val" style="color:${{rtState.daily_pnl >= 0 ? '#00ff9d' : '#ff4d6d'}}">${{rtState.daily_pnl >= 0 ? '+' : ''}}${{fmtINR(rtState.daily_pnl)}}</span></div>
    <div class="m-row"><span class="m-lbl">Running Unrealized P&L:</span><span class="m-val" style="color:${{unrTotal >= 0 ? '#00ff9d' : '#ff4d6d'}}">${{unrTotal >= 0 ? '+' : ''}}${{fmtINR(unrTotal)}}</span></div>
    <div class="m-row"><span class="m-lbl">Today 24H Total Net P&L:</span><span class="m-val" style="color:${{d24Col}};font-size:13px">${{live24hNet >= 0 ? '+' : ''}}${{fmtINR(live24hNet)}}</span></div>

    <div class="m-sec">CAPITAL UTILIZATION & WIN/LOSS LEDGER</div>
    <div class="m-row"><span class="m-lbl">Margin Used in Trades:</span><span class="m-val" style="color:#f59e0b">${{fmtINR(usedMargin)}}</span></div>
    <div class="m-row"><span class="m-lbl">Available Free Balance:</span><span class="m-val" style="color:#00ff9d">${{fmtINR(freeWallet)}}</span></div>
    <div class="m-row"><span class="m-lbl">Total Gross Wins:</span><span class="m-val" style="color:#00ff9d">+${{fmtINR(BOOT.gross_profit)}}</span></div>
    <div class="m-row"><span class="m-lbl">Total Gross Losses (SL):</span><span class="m-val" style="color:#ff4d6d">-${{fmtINR(BOOT.gross_loss)}}</span></div>
    <div class="m-row"><span class="m-lbl">Total 0.04% Futures Fees:</span><span class="m-val" style="color:#f59e0b">-${{fmtINR(liveTotalFees)}}</span></div>
  `;
}}

function reloadTVChart() {{
  document.getElementById("active-chart-lbl").innerText = `${{curSym}}/USDT • ${{curTFLabel}}`;
  const cleanSym = encodeURIComponent(`BINANCE:${{curSym}}USDT`);
  const tvUrl = `https://s.tradingview.com/widgetembed/?symbol=${{cleanSym}}&interval=${{curTF}}&theme=dark&style=1&timezone=Asia%2FKolkata&hide_top_toolbar=1&save_image=0&v=${{curSym}}_${{curTF}}_${{Date.now()}}`;
  document.getElementById("tv-frame").src = tvUrl;
}}

function switchChart(sym) {{
  curSym = sym;
  document.querySelectorAll(".tab-btn").forEach(b => {{
    b.classList.toggle("active", b.innerText.startsWith(sym));
  }});
  reloadTVChart();
}}

function switchTF(tfVal, tfLbl) {{
  curTF = tfVal;
  curTFLabel = tfLbl;
  document.querySelectorAll(".tf-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tf-" + tfVal).classList.add("active");
  reloadTVChart();
}}

function openTradeModal(pairKey) {{
  modalPairKey = pairKey;
  const pos = rtState.positions[pairKey];
  if (!pos) return;
  const sym = pos.sym || pairKey.replace("-USD", "");
  switchChart(sym);
  renderModalContent();
  document.getElementById("trade-modal").style.display = "flex";
}}

function closeTradeModal() {{
  modalPairKey = null;
  document.getElementById("trade-modal").style.display = "none";
}}

function renderModalContent() {{
  if (!modalPairKey) return;
  const pos = rtState.positions[modalPairKey];
  if (!pos) {{
    closeTradeModal();
    return;
  }}
  const sym = pos.sym || modalPairKey.replace("-USD", "");
  const curPx = livePrices[sym] || pos.entry;
  const exitFill = pos.side === "LONG" ? curPx * 0.99975 : curPx * 1.00025;
  const roe = ((pos.side === "LONG" ? (exitFill - pos.entry) : (pos.entry - exitFill)) / pos.entry) * 100 * 5.0;
  const gross = pos.side === "LONG" ? (exitFill - pos.entry) * pos.qty : (pos.entry - exitFill) * pos.qty;
  const estFee = (exitFill * pos.qty) * EFF_FEE;
  const netPnl = gross - estFee;

  const sCol = pos.side === "LONG" ? "#00ff9d" : "#f59e0b";
  const pCol = netPnl >= 0 ? "#00ff9d" : "#ff4d6d";
  const chancePct = pos.confidence || 85;
  const reasonTxt = pos.reason || "4H+1H+15m Strict Align";
  const openTimeTxt = pos.open_time_str || new Date((pos.opened_ts || Date.now()/1000) * 1000).toLocaleString('en-GB', {{timeZone:'Asia/Kolkata'}});

  const tp1Px = pos.side === "LONG" ? pos.entry * 1.01 : pos.entry * 0.99;
  const tp2Px = pos.side === "LONG" ? pos.entry * 1.02 : pos.entry * 0.98;
  const tp3Px = pos.side === "LONG" ? pos.entry * 1.036 : pos.entry * 0.964;

  const tp1Profit = Math.abs(tp1Px - pos.entry) * pos.qty;
  const tp2Profit = Math.abs(tp2Px - pos.entry) * pos.qty;
  const tp3Profit = Math.abs(tp3Px - pos.entry) * pos.qty;
  const slPnl = pos.side === "LONG" ? (pos.sl - pos.entry) * pos.qty : (pos.entry - pos.sl) * pos.qty;
  const slRoe = ((pos.side === "LONG" ? (pos.sl - pos.entry) : (pos.entry - pos.sl)) / pos.entry) * 100 * 5.0;

  document.getElementById("m-pair-title").innerHTML = `${{sym}}/INR <span style="color:${{sCol}};font-size:12px">${{pos.side}} 5X</span>`;
  document.getElementById("m-body").innerHTML = `
    <div class="m-row"><span class="m-lbl">Opened Date & Time:</span><span class="m-val">${{openTimeTxt}}</span></div>
    <div class="m-row"><span class="m-lbl">Trade Reason:</span><span class="m-val" style="color:#38bdf8">${{reasonTxt}}</span></div>
    <div class="m-row"><span class="m-lbl">Win / Exec Chance:</span><span class="m-val" style="color:#00ff9d">${{chancePct}}% Probability</span></div>
    <div class="m-row"><span class="m-lbl">Margin Used (5x):</span><span class="m-val" style="color:#f59e0b">${{fmtINR(pos.margin)}} (Pos: ${{fmtINR(pos.margin * 5)}})</span></div>
    <div class="m-row"><span class="m-lbl">Entry Price:</span><span class="m-val">${{fmtINR(pos.entry)}}</span></div>
    <div class="m-row"><span class="m-lbl">Live Market Price:</span><span class="m-val">${{fmtINR(curPx)}}</span></div>
    <div class="m-row"><span class="m-lbl">Est. Exit Fee (0.04%):</span><span class="m-val" style="color:#f59e0b">₹${{estFee.toFixed(2)}}</span></div>
    <div class="m-row"><span class="m-lbl">Current Live Net P&L:</span><span class="m-val" style="color:${{pCol}}">${{netPnl >= 0 ? '+' : ''}}${{netPnl.toFixed(2)}} ₹ (${{roe >= 0 ? '+' : ''}}${{roe.toFixed(1)}}%)</span></div>

    <div class="m-sec">PROFIT TARGETS & RATCHET LOCKS</div>
    <div class="tp-card">
      <div><div style="font-size:10.5px;font-weight:800;color:#00ff9d">TP1 (+5.0% ROE) ${{pos.tp1_done ? '✓ HIT' : ''}}</div><div style="font-size:9px;color:#94a3b8">${{fmtINR(tp1Px)}} • SL moves to Entry</div></div>
      <div style="font-size:11px;font-weight:800;color:#00ff9d">+₹${{tp1Profit.toFixed(2)}}</div>
    </div>
    <div class="tp-card">
      <div><div style="font-size:10.5px;font-weight:800;color:#00ff9d">TP2 (+10.0% ROE) ${{pos.tp2_done ? '✓ HIT' : ''}}</div><div style="font-size:9px;color:#94a3b8">${{fmtINR(tp2Px)}} • SL moves to TP1</div></div>
      <div style="font-size:11px;font-weight:800;color:#00ff9d">+₹${{tp2Profit.toFixed(2)}}</div>
    </div>
    <div class="tp-card">
      <div><div style="font-size:10.5px;font-weight:800;color:#00ff9d">TP3 (+18.0% ROE)</div><div style="font-size:9px;color:#94a3b8">${{fmtINR(tp3Px)}} • Full Target Exit</div></div>
      <div style="font-size:11px;font-weight:800;color:#00ff9d">+₹${{tp3Profit.toFixed(2)}}</div>
    </div>

    <div class="m-sec" style="color:#ff4d6d">STOP LOSS PROTECTION</div>
    <div class="sl-card">
      <div><div style="font-size:10.5px;font-weight:800;color:#ff4d6d">STOP LOSS</div><div style="font-size:9px;color:#94a3b8">${{fmtINR(pos.sl)}}</div></div>
      <div style="font-size:11px;font-weight:800;color:${{slPnl >= 0 ? '#00ff9d' : '#ff4d6d'}}">${{slPnl >= 0 ? '+' : ''}}₹${{slPnl.toFixed(2)}} (${{slRoe.toFixed(1)}}%)</div>
    </div>

    <button class="m-close-btn" onclick="closePositionInstant('${{modalPairKey}}', 'MANUAL', 'Manual Instant Close', ${{curPx}}); closeTradeModal(); updateRealtimeMetrics();">CLOSE TRADE NOW (INSTANT)</button>
  `;
}}

function openLedgerModal(idx) {{
  const r = allLedgerRows[idx];
  if (!r) return;
  const pVal = parseFloat(r.pnl || 0);
  const pCol = pVal >= 0 ? "#00ff9d" : "#ff4d6d";
  const mVal = parseFloat(r.margin || 0);
  const ePx = parseFloat(r.entry_px || r.price || 0);
  const cPx = parseFloat(r.price || 0);

  document.getElementById("lm-title").innerHTML = `${{r.pair}} <span style="color:#38bdf8;font-size:11.5px">${{r.side}}</span>`;
  document.getElementById("lm-body").innerHTML = `
    <div class="m-row"><span class="m-lbl">Trigger / Status:</span><span class="m-val" style="color:#00ff9d">${{r.trigger || r.side}}</span></div>
    <div class="m-row"><span class="m-lbl">Trade Reason:</span><span class="m-val" style="color:#38bdf8">${{r.reason || '4H+1H+15m MTF Setup'}}</span></div>
    <div class="m-row"><span class="m-lbl">Open Date & Time (Sec):</span><span class="m-val">${{r.open_time || r.time}}</span></div>
    <div class="m-row"><span class="m-lbl">Close / Exec Time (Sec):</span><span class="m-val">${{r.time}}</span></div>
    <div class="m-row"><span class="m-lbl">Amount / Margin Used:</span><span class="m-val" style="color:#f59e0b">${{mVal > 0 ? fmtINR(mVal) + ' (5x: ' + fmtINR(mVal * 5) + ')' : '5x Futures Allocation'}}</span></div>
    <div class="m-row"><span class="m-lbl">Open (Entry) Price:</span><span class="m-val">${{fmtINR(ePx)}}</span></div>
    <div class="m-row"><span class="m-lbl">Close / Fill Price:</span><span class="m-val">${{fmtINR(cPx)}}</span></div>
    <div class="m-row"><span class="m-lbl">0.04% Futures Fee:</span><span class="m-val" style="color:#f59e0b">₹${{parseFloat(r.fee || 0).toFixed(2)}}</span></div>
    <div class="m-row"><span class="m-lbl">Net Realized P&L:</span><span class="m-val" style="color:${{pCol}};font-size:13px">${{pVal >= 0 ? '+' : ''}}₹${{pVal.toFixed(2)}}</span></div>
  `;
  document.getElementById("ledger-modal").style.display = "flex";
}}

function closeLedgerModal() {{
  document.getElementById("ledger-modal").style.display = "none";
}}

function renderScanner() {{
  const grid = document.getElementById("scanner-grid");
  grid.innerHTML = BOOT.cards.map(c => {{
    const p = livePrices[c.sym] || c.price;
    const bCol = c.bias === "BULL" ? "#00ff9d" : "#ff4d6d";
    const c4 = c.t4h === "BULL" ? "bull-p" : "bear-p";
    const c1 = c.t1h === "BULL" ? "bull-p" : "bear-p";
    const c15 = c.t15m === "BULL" ? "bull-p" : "bear-p";
    const chVal = c.chance || 50;
    return `
      <div class="card" onclick="switchChart('${{c.sym}}')">
        <div class="row"><b>${{c.label}}</b><span class="chance-tag">Chance: ${{chVal}}%</span></div>
        <div class="price" id="px-${{c.sym}}">${{fmtINR(p)}}</div>
        <div class="mtf-bar">
          <span class="mtf-pill ${{c4}}">4H:${{c.t4h}}</span>
          <span class="mtf-pill ${{c1}}">1H:${{c.t1h}}</span>
          <span class="mtf-pill ${{c15}}">15m:${{c.t15m}}</span>
        </div>
        <div class="meta">RSI:${{c.rsi}} | ADX:${{c.adx}} | <span style="color:${{bCol}};font-weight:800">${{c.bias}}</span></div>
        <div class="badge" title="${{c.status}}">${{c.status}}</div>
      </div>`;
  }}).join("");
}}

function bookPartialProfit(pairKey, stage, exitPrice, fraction) {{
  const pos = rtState.positions[pairKey];
  if (!pos) return;
  const uid = String(pos.opened_ts || "");
  const lockId = `${{pairKey}}_tp${{stage}}_${{uid}}`;

  if (tpLockMap[lockId]) {{
    if (stage === 1) pos.tp1_done = true;
    if (stage === 2) pos.tp2_done = true;
    return;
  }}
  if (stage === 1 && pos.tp1_done) return;
  if (stage === 2 && pos.tp2_done) return;

  tpLockMap[lockId] = true;
  localStorage.setItem(TP_LOCK_KEY, JSON.stringify(tpLockMap));

  if (stage === 1) pos.tp1_done = true;
  if (stage === 2) pos.tp2_done = true;

  const side = pos.side;
  const exitFill = side === "LONG" ? exitPrice * 0.99975 : exitPrice * 1.00025;
  const bookQty = pos.qty * fraction;
  const bookMargin = pos.margin * fraction;
  const fee = (exitFill * bookQty) * EFF_FEE;
  const rawPnl = side === "LONG" ? (exitFill - pos.entry) * bookQty : (pos.entry - exitFill) * bookQty;
  const realized = rawPnl - fee;

  rtState.capital += realized;
  rtState.daily_pnl += realized;
  rtState.total_fees += fee;
  rtState.wins += 1;
  rtState.total_trades += 1;

  pos.qty -= bookQty;
  pos.margin *= (1 - fraction);
  pos.sl = side === "LONG" ? Math.max(pos.sl, pos.entry * 1.0014) : Math.min(pos.sl, pos.entry * 0.9986);

  const nowStr = getISTFullDateTime();
  const fullAction = `TP${{stage}} ${{side}}`;
  const trigDesc = stage === 1 ? "TP1 (+5.0% ROE Hit)" : "TP2 (+10.0% ROE Hit)";
  const logEntry = {{
    time: nowStr,
    pair: pos.label || pairKey.replace("-USD", "/INR"),
    side: fullAction,
    price: exitFill.toFixed(2),
    fee: fee.toFixed(2),
    pnl: realized.toFixed(2),
    open_time: pos.open_time_str || nowStr,
    margin: bookMargin.toFixed(2),
    entry_px: pos.entry.toFixed(2),
    trigger: trigDesc,
    reason: pos.reason || "4H+1H+15m Strict Align"
  }};
  rtState.closed_logs.unshift(logEntry);
  saveRT();
  renderLedger();
  pushSyncToGitHub(pairKey, fullAction, exitFill, fee, realized, nowStr, logEntry, true, stage);
}}

function closePositionInstant(pairKey, reasonTag, triggerText, exitPrice) {{
  const pos = rtState.positions[pairKey];
  if (!pos || pos.closing) return;
  pos.closing = true;

  const side = pos.side;
  const exitFill = side === "LONG" ? exitPrice * 0.99975 : exitPrice * 1.00025;
  const fee = (exitFill * pos.qty) * EFF_FEE;
  const rawPnl = side === "LONG" ? (exitFill - pos.entry) * pos.qty : (pos.entry - exitFill) * pos.qty;
  const realized = rawPnl - fee;

  rtState.capital += realized;
  rtState.daily_pnl += realized;
  rtState.total_fees += fee;
  rtState.total_trades += 1;
  if (realized > 0) rtState.wins += 1;

  const nowStr = getISTFullDateTime();
  const fullAction = `${{reasonTag}} ${{side}}`;
  const logEntry = {{
    time: nowStr,
    pair: pos.label || pairKey.replace("-USD", "/INR"),
    side: fullAction,
    price: exitFill.toFixed(2),
    fee: fee.toFixed(2),
    pnl: realized.toFixed(2),
    open_time: pos.open_time_str || nowStr,
    margin: pos.margin.toFixed(2),
    entry_px: pos.entry.toFixed(2),
    trigger: triggerText,
    reason: pos.reason || "4H+1H+15m Strict Align"
  }};
  rtState.closed_logs.unshift(logEntry);

  if (pos.opened_ts) {{
    manualClosedMap[pairKey] = pos.opened_ts;
    localStorage.setItem(CLOSED_IDS_KEY, JSON.stringify(manualClosedMap));
  }}

  delete rtState.positions[pairKey];
  saveRT();
  renderLedger();
  pushSyncToGitHub(pairKey, fullAction, exitFill, fee, realized, nowStr, logEntry, false, 0);
}}

function renderLedger() {{
  allLedgerRows = [...rtState.closed_logs, ...BOOT.base_ledger];
  const tbody = document.getElementById("ledger-body");
  if (!allLedgerRows.length) {{
    tbody.innerHTML = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Awaiting 4H+1H+15m Strict Setup...</td></tr>";
    return;
  }}
  tbody.innerHTML = allLedgerRows.map((r, idx) => {{
    const pVal = parseFloat(r.pnl || 0);
    const col = pVal >= 0 ? "#00ff9d" : "#ff4d6d";
    const pxVal = parseFloat(r.price || 0);
    const feeVal = parseFloat(r.fee || 0);
    return `<tr class="l-row" onclick="openLedgerModal(${{idx}})">
      <td>${{r.time}}</td>
      <td><b>${{r.pair}}</b></td>
      <td>${{r.side}}</td>
      <td>₹${{pxVal.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}})}}</td>
      <td style="color:#94a3b8">₹${{feeVal.toFixed(2)}}</td>
      <td style="color:${{col}};font-weight:800">${{pVal >= 0 ? '+' : ''}}${{pVal.toFixed(2)}}</td>
    </tr>`;
  }}).join("");
}}

function updateRealtimeMetrics() {{
  if (execLock) return;
  execLock = true;
  try {{
    let unrTotal = 0;
    let usedMargin = 0;
    let liveExitFees = 0;
    const posKeys = Object.keys(rtState.positions);
    const activeGrid = document.getElementById("active-grid");

    if (posKeys.length === 0) {{
      activeGrid.innerHTML = '<div class="card" style="grid-column:1/-1;text-align:center;color:#94a3b8;font-size:10.5px;cursor:default">Scanning Strict 4H • 1H • 15m INR Setups (Max 2 Slots • Zero-Loss Shield)...</div>';
    }} else {{
      let cardsOut = "";
      for (const key of posKeys) {{
        const pos = rtState.positions[key];
        if (!pos) continue;
        const sym = pos.sym || key.replace("-USD", "");
        const curPx = livePrices[sym] || pos.entry;
        const exitFill = pos.side === "LONG" ? curPx * 0.99975 : curPx * 1.00025;
        const roe = ((pos.side === "LONG" ? (exitFill - pos.entry) : (pos.entry - exitFill)) / pos.entry) * 100 * 5.0;

        const zeroLossBE = pos.side === "LONG" ? pos.entry * 1.0014 : pos.entry * 0.9986;
        let isZeroLossLocked = false;
        if (roe >= 2.5) {{
          if (pos.side === "LONG" && pos.sl < zeroLossBE) {{ pos.sl = zeroLossBE; saveRT(); }}
          if (pos.side === "SHORT" && pos.sl > zeroLossBE) {{ pos.sl = zeroLossBE; saveRT(); }}
        }}
        if ((pos.side === "LONG" && pos.sl >= zeroLossBE) || (pos.side === "SHORT" && pos.sl <= zeroLossBE)) {{
          isZeroLossLocked = true;
        }}

        if (roe >= 5.0 && !pos.tp1_done) {{
          bookPartialProfit(key, 1, curPx, 0.40);
          continue;
        }}
        if (roe >= 10.0 && !pos.tp2_done) {{
          bookPartialProfit(key, 2, curPx, 0.50);
          continue;
        }}
        if (roe >= 18.0) {{
          closePositionInstant(key, "TP3", "TP3 (+18.0% Full Target Hit)", curPx);
          continue;
        }}

        if (pos.side === "LONG" && curPx <= pos.sl) {{
          closePositionInstant(key, isZeroLossLocked ? "LOCK" : "SL", isZeroLossLocked ? "Trailing Profit Lock SL Hit" : "Stop Loss Hit", curPx);
          continue;
        }}
        if (pos.side === "SHORT" && curPx >= pos.sl) {{
          closePositionInstant(key, isZeroLossLocked ? "LOCK" : "SL", isZeroLossLocked ? "Trailing Profit Lock SL Hit" : "Stop Loss Hit", curPx);
          continue;
        }}

        const gross = pos.side === "LONG" ? (exitFill - pos.entry) * pos.qty : (pos.entry - exitFill) * pos.qty;
        const estFee = (exitFill * pos.qty) * EFF_FEE;
        const netPnl = gross - estFee;

        unrTotal += netPnl;
        usedMargin += pos.margin;
        liveExitFees += estFee;

        const sCol = pos.side === "LONG" ? "#00ff9d" : "#f59e0b";
        const pCol = netPnl >= 0 ? "#00ff9d" : "#ff4d6d";
        const lockBadge = isZeroLossLocked ? '<span class="lock-tag">LOCKED</span>' : '';
        const chancePct = pos.confidence || 85;

        cardsOut += `
          <div class="card" style="border-color:${{sCol}}" onclick="openTradeModal('${{key}}')">
            <div class="row"><b>${{sym}}/INR <span class="chance-tag">${{chancePct}}%</span></b><span style="color:${{sCol}};font-size:10px;font-weight:800">${{pos.side}} 5x</span></div>
            <div class="price" style="color:${{pCol}}">${{netPnl >= 0 ? '+' : ''}}${{netPnl.toFixed(2)}} ₹ (${{roe >= 0 ? '+' : ''}}${{roe.toFixed(1)}}%)</div>
            <div class="meta">Margin: <b>${{fmtINR(pos.margin)}}</b> | Live: ${{fmtINR(curPx)}}</div>
            <div class="meta">Entry: ${{fmtINR(pos.entry)}}</div>
            <div class="meta" style="color:#38bdf8">SL: ${{fmtINR(pos.sl)}} ${{lockBadge}}</div>
            <div class="badge">${{pos.reason || '4H+1H+15m Strict Align'}}</div>
            <button class="close-btn" onclick="event.stopPropagation(); closePositionInstant('${{key}}', 'MANUAL', 'Manual Instant Close', ${{curPx}}); updateRealtimeMetrics();">CLOSE TRADE NOW</button>
          </div>`;
      }}
      activeGrid.innerHTML = cardsOut;
    }}

    if (modalPairKey) renderModalContent();
    if (pnlModalOpen) renderPnlModalContent();

    const totalEq = rtState.capital + unrTotal;
    const freeWallet = Math.max(rtState.capital - usedMargin, 0);
    const netRoi = ((totalEq - 100000) / 100000) * 100;
    const wr = rtState.total_trades > 0 ? (rtState.wins / rtState.total_trades) * 100 : 0;

    const liveDailyNet = rtState.daily_pnl + unrTotal;
    const liveTotalFees = rtState.total_fees + liveExitFees;

    document.getElementById("total-eq").innerText = fmtINR(totalEq);
    document.getElementById("net-roi").innerText = (netRoi >= 0 ? "+" : "") + netRoi.toFixed(2) + "%";
    const unrEl = document.getElementById("unr-pnl");
    unrEl.innerText = (unrTotal >= 0 ? "+" : "") + unrTotal.toFixed(2) + " ₹";
    unrEl.style.color = unrTotal >= 0 ? "#00ff9d" : "#ff4d6d";

    document.getElementById("used-margin").innerText = fmtINR(usedMargin);
    document.getElementById("free-wallet").innerText = fmtINR(freeWallet);
    document.getElementById("slot-count").innerText = `${{Object.keys(rtState.positions).length}}/2`;

    const dpEl = document.getElementById("daily-pnl");
    dpEl.innerText = (liveDailyNet >= 0 ? "+" : "") + liveDailyNet.toFixed(2) + " ₹";
    dpEl.style.color = liveDailyNet >= 0 ? "#00ff9d" : "#ff4d6d";
    document.getElementById("realized-pnl").innerText = (rtState.daily_pnl >= 0 ? "+" : "") + rtState.daily_pnl.toFixed(2);
    document.getElementById("total-fees").innerText = liveTotalFees.toFixed(2);
    document.getElementById("trade-count").innerText = rtState.total_trades;
    document.getElementById("wr-pf").innerText = `${{wr.toFixed(0)}}% / ${{BOOT.profit_factor.toFixed(2)}}x`;
  }} finally {{
    execLock = false;
  }}
}}

function applyPriceTick(sym, usdtPx, sourceLabel) {{
  const inrPx = usdtPx * BOOT.usd_inr;
  const oldPx = livePrices[sym] || inrPx;
  livePrices[sym] = inrPx;
  tickCounter++;

  const el = document.getElementById("px-" + sym);
  if (el) {{
    el.innerText = fmtINR(inrPx);
    if (inrPx > oldPx) {{
      el.classList.remove("flash-dn");
      el.classList.add("flash-up");
    }} else if (inrPx < oldPx) {{
      el.classList.remove("flash-up");
      el.classList.add("flash-dn");
    }}
  }}
  document.getElementById("tick-badge").innerText = `${{sourceLabel}} • Tick #${{tickCounter}}`;
  updateRealtimeMetrics();
}}

BOOT.cards.forEach(c => {{ livePrices[c.sym] = c.price; }});
renderScanner();
renderLedger();
updateRealtimeMetrics();

function startWebSocketStream() {{
  try {{
    const streams = SYMS.map(s => s.toLowerCase() + "usdt@ticker").join("/");
    const ws = new WebSocket("wss://stream.binance.com/stream?streams=" + streams);
    ws.onopen = () => {{
      document.getElementById("ws-status").innerText = "4H+1H STRICT SHIELD • WS LIVE";
    }};
    ws.onmessage = (evt) => {{
      const msg = JSON.parse(evt.data);
      if (!msg.data || !msg.data.s) return;
      const sym = msg.data.s.replace("USDT", "");
      applyPriceTick(sym, parseFloat(msg.data.c), "WS INR");
    }};
    ws.onclose = () => setTimeout(startWebSocketStream, 2000);
  }} catch (e) {{}}
}}

const PAIR_QUERY = encodeURIComponent(JSON.stringify(SYMS.map(s => s + "USDT")));
async function pollLTERestPrices() {{
  try {{
    const res = await fetch("https://api.binance.com/api/v3/ticker/price?symbols=" + PAIR_QUERY, {{cache: "no-store"}});
    if (res.ok) {{
      const arr = await res.json();
      arr.forEach(item => {{
        const sym = item.symbol.replace("USDT", "");
        applyPriceTick(sym, parseFloat(item.price), "LTE INR");
      }});
      document.getElementById("ws-status").innerText = "4H+1H STRICT SHIELD • 0.04% FEE";
    }}
  }} catch (e) {{}}
}}

startWebSocketStream();
pollLTERestPrices();
setInterval(pollLTERestPrices, 800);

setInterval(() => {{
  const d = new Date();
  const datePart = d.toLocaleDateString('en-GB', {{timeZone:'Asia/Kolkata', day:'2-digit', month:'short', year:'numeric'}});
  const timePart = d.toLocaleTimeString('en-IN', {{timeZone:'Asia/Kolkata'}});
  document.getElementById("clk").innerHTML = datePart + "<br>" + timePart;
}}, 1000);
</script>
</body></html>"""
    with open("index.html", "w") as f:
        f.write(html)
    print("ApexQuant v21.0 Clean Pro Updated Successfully!")

if __name__ == "__main__":
    main()
