import os
import json
import time
import html
import urllib.request
import xml.etree.ElementTree as ET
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

PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "TRX-USD"]
STATE_FILE = "apex_state.json"
CSV_FILE = "apex_trades.csv"
VERSION = "v13.1_quantum_pro"

LEVERAGE = 5
# CHANGE 5: CoinDCX futures taker (~0.05%) + 18% GST. Fees page se confirm karna.
FEE_RATE = 0.0006
SLIPPAGE_RATE = 0.0001
START_CAPITAL_INR = 100000.0

# India VDA tax switch (0.30 = 30% on profit only, no loss offset). Default off.
TAX_RATE = 0.0

CYCLES = 11
CYCLE_SECONDS = 45
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash-lite")
FALLBACK_USD_INR = 92.95


def http_json(url, timeout=6):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def clean_df(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def get_usd_inr():
    try:
        fx = clean_df(yf.download("USDINR=X", period="5d", interval="1h", progress=False))
        if not fx.empty:
            return float(fx["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return FALLBACK_USD_INR


def get_live_prices_usd():
    out = {}
    for pair in PAIRS:
        sym = pair.replace("-USD", "")
        try:
            out[sym] = float(http_json(f"https://api.coinbase.com/v2/prices/{sym}-USD/spot")["data"]["amount"])
            continue
        except Exception:
            pass
        try:
            kr = {"BTC": "XBTUSD"}.get(sym, f"{sym}USD")
            j = http_json(f"https://api.kraken.com/0/public/Ticker?pair={kr}")
            k = next(iter(j["result"]))
            out[sym] = float(j["result"][k]["c"][0])
        except Exception:
            pass
    return out


def get_news():
    items = []
    for name, url in [("CoinTelegraph", "https://cointelegraph.com/rss"),
                      ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/")]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as r:
                root = ET.fromstring(r.read())
            for it in root.findall(".//item")[:4]:
                t, l = it.find("title"), it.find("link")
                if t is not None and t.text:
                    link = l.text.strip() if (l is not None and l.text) else "#"
                    items.append({"source": name, "title": t.text.strip(), "link": link})
        except Exception as e:
            # CHANGE 7: feed fail ho to naam aur error dikhao
            print(f"News feed fail [{name}]: {e}")
            continue
    return items[:8]


def new_state(usd_inr):
    start_usd = round(START_CAPITAL_INR / usd_inr, 4)
    return {
        "version": VERSION, "currency": "USD", "start_capital_usd": start_usd,
        "capital": start_usd, "peak_equity": start_usd,
        "positions": {}, "daily_pnl": 0.0, "last_day": datetime.now(IST).strftime("%Y-%m-%d"),
        "cooldown": {}, "wins": 0, "total_trades": 0, "gross_profit": 0.0, "gross_loss": 0.0,
        "total_fees_paid": 0.0, "total_tax_paid": 0.0, "equity_history": [start_usd],
        "loss_streak": 0, "global_pause_until": 0,
    }


def load_state(usd_inr):
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                data = json.load(f)
            if data.get("version") == VERSION:
                base = new_state(usd_inr)
                base.update(data)
                return base
            # Sirf version badalne par (accounting change) CSV reset hoti hai
            print("Version badla, fresh start (CSV reset).")
            if os.path.exists(CSV_FILE):
                try:
                    os.remove(CSV_FILE)
                except Exception:
                    pass
        except Exception as e:
            # CHANGE 4: corrupt state par sirf backup, CSV delete nahi
            print("State corrupt, backup bana raha hoon:", e)
            try:
                os.replace(STATE_FILE, STATE_FILE + ".bak")
            except Exception:
                pass
    return new_state(usd_inr)


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def log_trade(row):
    pd.DataFrame([row]).to_csv(CSV_FILE, mode="a", header=not os.path.exists(CSV_FILE), index=False)


def wilder(s, n=14):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def compute_indicators(df, live_price=None):
    close = df["Close"].astype(float).copy()
    high = df["High"].astype(float).copy()
    low = df["Low"].astype(float).copy()
    open_s = df["Open"].astype(float).copy()
    if live_price and live_price > 0:
        close.iloc[-1] = live_price
        high.iloc[-1] = max(high.iloc[-1], live_price)
        low.iloc[-1] = min(low.iloc[-1], live_price)
    vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=close.index)

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_hist = macd - macd.ewm(span=9, adjust=False).mean()

    delta = close.diff()
    rs = wilder(delta.clip(lower=0)) / wilder((-delta.clip(upper=0))).replace(0, 1e-9)
    rsi = 100 - 100 / (1 + rs)

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = wilder(tr)
    atr_val = float(atr.iloc[-1]) if not pd.isna(atr.iloc[-1]) else float(high.iloc[-1] - low.iloc[-1])
    spike_ratio = float(high.iloc[-1] - low.iloc[-1]) / max(atr_val, 1e-9)

    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr_safe = atr.replace(0, 1e-9)
    plus_di = 100 * wilder(plus_dm) / atr_safe
    minus_di = 100 * wilder(minus_dm) / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1e-9)
    adx = wilder(dx)

    vol_avg = vol.rolling(20).mean().replace(0, 1e-9)
    vol_ratio = float(vol.iloc[-1] / vol_avg.iloc[-1]) if not pd.isna(vol_avg.iloc[-1]) else 1.0

    c0, c1, c2 = float(close.iloc[-1]), float(close.iloc[-2]), float(close.iloc[-3])
    o0 = float(open_s.iloc[-1])
    e21, e21p = float(ema21.iloc[-1]), float(ema21.iloc[-2])
    mh0, mh1 = float(macd_hist.iloc[-1]), float(macd_hist.iloc[-2])

    if c0 > e21 and c1 <= e21p and c0 >= o0:
        pattern = "EMA21 Bullish Reclaim"
    elif c0 < e21 and c1 >= e21p and c0 <= o0:
        pattern = "EMA21 Bearish Rejection"
    elif c0 > c1 > c2 and mh0 > mh1:
        pattern = "Higher-Low Breakout"
    elif c0 < c1 < c2 and mh0 < mh1:
        pattern = "Lower-High Breakdown"
    else:
        pattern = "EMA Trend Continuation"

    return {
        "price": c0, "ema9": float(ema9.iloc[-1]), "ema21": e21, "ema50": float(ema50.iloc[-1]),
        "ema200": float(ema200.iloc[-1]), "rsi": float(rsi.iloc[-1]), "atr": atr_val,
        "adx": float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 20.0,
        "macd_hist": mh0, "vol_ratio": vol_ratio, "spike_ratio": spike_ratio,
        "pct_change": (c0 - c1) / c1 * 100, "ema21_dist_pct": (c0 - e21) / e21 * 100,
        "pattern": pattern,
    }


class NewsVeto(BaseModel):
    veto: bool = Field(description="True agar news is trade ke against ho")
    reason: str = Field(description="Max 8 words")


def ai_news_veto(pair, side, news):
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key or genai is None or not news:
        return False, "Rule-Confirmed Setup"
    txt = " | ".join(f"[{n['source']}] {n['title']}" for n in news[:6])
    prompt = (f"Crypto headlines: {txt}\n"
              f"Proposed 15m-1h {side} trade on {pair}. Veto ONLY if headlines show a clear "
              f"negative catalyst for this direction (hack, ban, ETF rejection, crash, lawsuit). "
              f"Otherwise veto=false.")
    try:
        client = genai.Client(api_key=key)
        res = client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json",
                                               response_schema=NewsVeto, temperature=0.0))
        d = json.loads(res.text)
        return bool(d.get("veto", False)), str(d.get("reason", "Clean News Wire"))[:60]
    except Exception as e:
        print("AI error:", e)
        return False, "AI unavailable"


def book(state, pos, label, qty, price_usd, tag, why, now, usd_inr):
    pos.setdefault("realized", 0.0)
    pos.setdefault("tp1", False)
    pos.setdefault("tp2", False)
    pos.setdefault("peak", pos["entry"])
    pos.setdefault("opened_ts", time.time())

    side = pos["side"]
    lev = pos.get("leverage", LEVERAGE)
    fee_usd = price_usd * qty * FEE_RATE
    gross_usd = (price_usd - pos["entry"]) * qty if side == "LONG" else (pos["entry"] - price_usd) * qty
    net_before_tax_usd = gross_usd - fee_usd

    tax_usd = max(net_before_tax_usd, 0.0) * TAX_RATE
    realized_usd = net_before_tax_usd - tax_usd

    state["capital"] += realized_usd
    state["daily_pnl"] += realized_usd
    state["total_fees_paid"] += fee_usd
    state["total_tax_paid"] = state.get("total_tax_paid", 0.0) + tax_usd
    pos["realized"] += realized_usd
    pos["qty"] -= qty

    log_trade({
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "pair": label,
        "side": tag,
        "lev": f"{lev}x",
        "margin": round((price_usd * qty / lev) * usd_inr, 2),
        "price": round(price_usd * usd_inr, 2),
        "fees": round((fee_usd + tax_usd) * usd_inr, 2),
        "pnl": round(realized_usd * usd_inr, 2),
        "why": why
    })


def finalize(state, pair, pos, now_ts):
    total_usd = pos.get("realized", 0.0)
    state["total_trades"] += 1
    if total_usd > 0:
        state["wins"] += 1
        state["gross_profit"] += total_usd
        state["loss_streak"] = 0
    else:
        state["gross_loss"] += abs(total_usd)
        state["cooldown"][pair] = now_ts + 5400
        state["loss_streak"] += 1
        if state["loss_streak"] >= 2:
            state["global_pause_until"] = now_ts + 7200
    del state["positions"][pair]
    return total_usd


def entry_signal(m15, h1, h4):
    """Returns (signal, reason, trends). signal None ho to reason batata hai kyun nahi."""
    t15 = "BULL" if m15["price"] > m15["ema21"] else "BEAR"
    t1h = "BULL" if h1["price"] > h1["ema21"] else "BEAR"
    t4h = "BULL" if h4["price"] > h4["ema50"] else "BEAR"
    trends = (t15, t1h, t4h)

    # CHANGE 6: asli wajah return karo
    if h1["adx"] < 25:
        return None, f"LOW ADX {h1['adx']:.0f}", trends
    if not (36 <= m15["rsi"] <= 65):
        return None, f"RSI {m15['rsi']:.0f} OUT OF 36-65", trends
    if abs(m15["ema21_dist_pct"]) > 1.65:
        return None, f"FAR FROM EMA21 ({m15['ema21_dist_pct']:+.1f}%)", trends
    if not (t15 == t1h == t4h):
        return None, "TF MISMATCH " + "/".join(trends), trends

    if t15 == "BULL":
        if h1["macd_hist"] <= 0:
            return None, "MACD AGAINST LONG", trends
        if m15["pattern"] in ("Lower-High Breakdown", "EMA21 Bearish Rejection"):
            return None, f"PATTERN BLOCK ({m15['pattern']})", trends
        return "LONG", "OK", trends

    if h1["macd_hist"] >= 0:
        return None, "MACD AGAINST SHORT", trends
    if m15["pattern"] in ("Higher-Low Breakout", "EMA21 Bullish Reclaim"):
        return None, f"PATTERN BLOCK ({m15['pattern']})", trends
    return "SHORT", "OK", trends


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
    c = "#00ff9d" if vals[-1] >= vals[0] else "#ff4d6d"
    return f'<svg viewBox="0 0 300 48" style="width:100%;height:46px"><polyline fill="none" stroke="{c}" stroke-width="2.5" points="{" ".join(pts)}"/></svg>'


CSS = """
body{background:#03060c;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,monospace;margin:0;padding:14px}
.header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #0f293a;padding-bottom:12px;margin-bottom:14px}
.title{font-size:15px;font-weight:900;color:#00ff9d;letter-spacing:0.8px}
.sub{font-size:10px;font-weight:700;color:#38bdf8;letter-spacing:1px;margin-top:2px}
.right-hdr{display:flex;gap:8px;align-items:center}
.clock{font-size:11px;color:#00ff9d;background:#07131f;padding:6px 9px;border-radius:8px;border:1px solid #0f293a}
.sync-btn{font-size:11px;font-weight:800;color:#03060c;background:#00ff9d;border:none;padding:6px 10px;border-radius:8px;cursor:pointer}
.sec{font-size:11px;font-weight:800;color:#38bdf8;letter-spacing:1px;margin:14px 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:12px}
.card{background:linear-gradient(145deg,#07111e,#040912);border:1px solid #132a3e;border-radius:12px;padding:12px;box-shadow:0 4px 20px rgba(0,0,0,0.4)}
.row{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.price{font-size:18px;font-weight:800;margin:4px 0;transition:color 0.1s}
.meta{font-size:11px;color:#94a3b8;margin-bottom:4px}
.badge{display:inline-block;font-size:10.5px;font-weight:700;padding:4px 8px;border-radius:6px;background:#0c1e30;color:#00ff9d;border:1px solid #163854}
table{width:100%;border-collapse:collapse;background:#07111e;border-radius:12px;overflow:hidden;font-size:11px;border:1px solid #132a3e}
th,td{padding:7px;text-align:left;border-bottom:1px solid #132a3e;vertical-align:top}th{color:#38bdf8;background:#040912}
.pill-bar{display:flex;gap:6px;overflow-x:auto;padding-bottom:8px;margin-bottom:8px}
.pill{background:#0b192c;color:#e2e8f0;border:1px solid #1e3a5f;border-radius:8px;padding:5px 10px;font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap}
.pill.active{background:#00ff9d;color:#03060c;border-color:#00ff9d}
a{color:#e2e8f0;text-decoration:none}
"""


def col(v):
    return "#00ff9d" if v >= 0 else "#ff4d6d"


def esc(x):
    return html.escape(str(x), quote=True)


def render_html(state, now, usd_inr, equity_usd, unrl_usd, margin_dep_usd, active, ticker_cards, matrix, news, btc_regime):
    start_usd = state.get("start_capital_usd", START_CAPITAL_INR / usd_inr)
    equity_inr = equity_usd * usd_inr
    unrl_inr = unrl_usd * usd_inr
    margin_dep_inr = margin_dep_usd * usd_inr
    free_inr = max((state["capital"] - margin_dep_usd) * usd_inr, 0.0)
    daily_pnl_inr = state["daily_pnl"] * usd_inr
    fees_inr = state["total_fees_paid"] * usd_inr
    tax_inr = state.get("total_tax_paid", 0.0) * usd_inr

    wr = state["wins"] / state["total_trades"] * 100 if state["total_trades"] else 0.0
    # CHANGE 2: USD mein 1.0 floor galat tha
    pf = state["gross_profit"] / max(state["gross_loss"], 1e-9) if state["gross_profit"] > 0 else 0.0
    roi = (equity_usd - start_usd) / max(start_usd, 1e-9) * 100
    spark_inr = [v * usd_inr for v in state["equity_history"]]
    spark_svg = build_sparkline(spark_inr)

    act = ""
    for a in active:
        scol = "#00ff9d" if a["side"] == "LONG" else "#f59e0b"
        entry_inr = a["entry_usd"] * usd_inr
        sl_inr = a["sl_usd"] * usd_inr
        tp1_inr = a["tp1_usd"] * usd_inr
        tp2_inr = a["tp2_usd"] * usd_inr
        margin_inr = a["margin_usd"] * usd_inr
        notional_inr = a["notional_usd"] * usd_inr
        sl_pnl_inr = a["sl_pnl_usd"] * usd_inr
        tp1_pnl_inr = a["tp1_pnl_usd"] * usd_inr
        tp2_pnl_inr = a["tp2_pnl_usd"] * usd_inr
        pnl_inr = a["pnl_usd"] * usd_inr
        sl_col = col(sl_pnl_inr)
        act += (
            f"<div class='card active-pos' onclick=\"loadTV('{esc(a['sym'])}')\" "
            f"data-sym='{esc(a['sym'])}' data-side='{esc(a['side'])}' data-entry='{entry_inr}' "
            f"data-qty='{a['qty']}' data-margin='{margin_inr}' data-sl='{sl_inr}' data-tp1='{tp1_inr}' "
            f"style='border-color:{scol};cursor:pointer'>"
            f"<div class='row'><div><b>{esc(a['pair'])}</b> <span style='background:#132a3e;color:#38bdf8;font-size:10px;padding:2px 6px;border-radius:5px;font-weight:800'>{a['lev']}x ISOLATED</span></div>"
            f"<span class='pos-badge' style='color:{scol};font-weight:800'>{esc(a['side'])}</span></div>"
            f"<div class='price pos-pnl' style='color:{col(pnl_inr)}'>{pnl_inr:+.2f} ₹ ({a['roe']:+.1f}% ROE)</div>"
            f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:6px;background:#040912;border:1px solid #163047;border-radius:8px;padding:7px;margin:6px 0;font-size:10.5px'>"
            f"<div><span style='color:#94a3b8'>Margin Used:</span><br><b style='color:#fff'>₹{margin_inr:,.2f}</b></div>"
            f"<div><span style='color:#94a3b8'>Trade Size ({a['lev']}x):</span><br><b style='color:#38bdf8'>₹{notional_inr:,.2f}</b></div>"
            f"<div><span style='color:#94a3b8'>Stop-Loss (₹{sl_inr:,.2f}):</span><br><b style='color:{sl_col}'>{sl_pnl_inr:+.2f} ₹</b></div>"
            f"<div><span style='color:#94a3b8'>TP1 / TP2 Profit:</span><br><b style='color:#00ff9d'>+{tp1_pnl_inr:,.0f}₹ / +{tp2_pnl_inr:,.0f}₹</b></div>"
            f"</div>"
            f"<div class='meta'>Entry: ₹{entry_inr:,.2f} (${a['entry_usd']:,.2f}) | <b style='color:#00ff9d'>{esc(a['pattern'])}</b></div></div>"
        )
    if not act:
        act = "<div class='card' style='grid-column:1/-1;text-align:center'>QUANTUM PRO 5x SNIPER ACTIVE — Scanning Tier-1 Pairs (BTC, ETH, SOL, XRP, BNB, TRX) for A+ Setups...</div>"

    tcards = "".join(
        f"<div class='card' onclick=\"loadTV('{esc(c['sym'])}')\" style='cursor:pointer'>"
        f"<div class='row'><b>{esc(c['pair'])}</b><span style='color:{'#00ff9d' if c['trend4h']=='BULL' else '#ff4d6d'};font-size:11px;font-weight:700'>{c['trend4h']}</span></div>"
        f"<div class='price live-px' data-sym='{esc(c['sym'])}'>₹{c['price_inr']:,.2f}</div>"
        f"<div class='meta'>RSI: {c['rsi']:.1f} | ADX: {c['adx']:.1f} | {esc(c['pattern'])}</div>"
        f"<div class='badge'>{esc(c['status'])}</div></div>" for c in ticker_cards
    )

    mrows = "".join(
        f"<tr onclick=\"loadTV('{esc(m['sym'])}')\" style='cursor:pointer'><td><b>{esc(m['sym'])}</b></td>"
        + "".join(f"<td style='color:{'#00ff9d' if t == 'BULL' else '#ff4d6d'};font-weight:700'>{t}</td>" for t in m["trend"])
        + f"<td>{m['rsi']:.0f}</td><td>{m['adx']:.0f}</td><td style='color:#38bdf8'>{esc(m['status'])}</td></tr>"
        for m in matrix)

    nws = "".join(
        f"<div style='padding:6px 0;border-bottom:1px solid #1e293b'><b style='color:#38bdf8'>[{esc(n['source'])}]</b> "
        f"<a href='{esc(n['link'])}' target='_blank' rel='noopener'>{esc(n['title'])}</a></div>" for n in news[:6]
    ) or "<div class='meta'>Syncing news wire...</div>"

    trades = ""
    if os.path.exists(CSV_FILE):
        tdf = pd.read_csv(CSV_FILE).tail(15).iloc[::-1]
        for _, r in tdf.iterrows():
            lev_c = r.get("lev", "5x")
            mrg_c = float(r.get("margin", 0))
            trades += (f"<tr><td>{esc(r['time'])}</td><td><b>{esc(r['pair'])}</b><div class='meta'>{esc(lev_c)} • ₹{mrg_c:,.0f}</div></td>"
                       f"<td>{esc(r['side'])}<div class='meta'>{esc(r.get('why', ''))}</div></td>"
                       f"<td>₹{r['price']:,.2f}</td><td>-₹{r['fees']:.2f}</td>"
                       f"<td style='color:{col(r['pnl'])};font-weight:700'>{r['pnl']:+.2f} ₹</td></tr>")
    if not trades:
        trades = "<tr><td colspan='6' style='text-align:center;color:#64748b'>Fresh ₹1,00,000 Wallet Ready — Scanning Live Market...</td></tr>"

    pills = "".join(
        f"<button class='pill {'active' if i==0 else ''}' onclick=\"loadTV('{p.split('-')[0]}',this)\">{p.split('-')[0]}/INR</button>"
        for i, p in enumerate(PAIRS)
    )

    js = f"""
const FX = {usd_inr};
const FEE = {FEE_RATE};
const BASE_CAP_INR = {state['capital'] * usd_inr};
const START_CAP_INR = {START_CAPITAL_INR};
const prevPrices = {{}};
const latchedStops = {{}};

setInterval(()=>{{document.getElementById('clk').innerText=new Date().toLocaleTimeString('en-IN',{{timeZone:'Asia/Kolkata'}})+' IST'}},1000);

function loadTV(sym, btn){{
  if(btn){{
    document.querySelectorAll('.pill').forEach(p=>p.classList.remove('active'));
    btn.classList.add('active');
  }}
  document.getElementById('tv').innerHTML='<div id="tvi" style="height:290px"></div>';
  if(window.TradingView){{
    new TradingView.widget({{autosize:true,symbol:'BINANCE:'+sym+'USDT',interval:'15',
    timezone:'Asia/Kolkata',theme:'dark',style:'1',locale:'en',backgroundColor:'#040912',
    gridColor:'#0f2236',hide_top_toolbar:true,container_id:'tvi'}});
  }}
}}
loadTV('BTC');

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
    const cur = prevPrices[s];
    if(cur){{
      if(!latchedStops[s]){{
        if(side === 'LONG' && cur <= sl) latchedStops[s] = sl;
        if(side === 'SHORT' && cur >= sl) latchedStops[s] = sl;
      }}
      const eff = latchedStops[s] || cur;
      const gross = side === 'LONG' ? (eff - entry)*qty : (entry - eff)*qty;
      const net = gross - (eff * qty * FEE);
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
    const eq = BASE_CAP_INR + totUnrl;
    const roi = ((eq - START_CAP_INR)/START_CAP_INR)*100;
    document.getElementById('live-eq').innerText = '₹' + eq.toLocaleString('en-IN', {{minimumFractionDigits:2, maximumFractionDigits:2}});
    document.getElementById('roi-lbl').innerText = "TOTAL PORTFOLIO EQUITY (" + (roi>=0?'+':'') + roi.toFixed(2) + '%)';
    document.getElementById('unrl-lbl').innerText = 'Unrealized Net: ' + (totUnrl>=0?'+':'') + totUnrl.toFixed(2) + ' ₹ | Live (1.5s poll)';
  }}
}}

async function fetchCB(sym){{
  const c = new AbortController(); setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.coinbase.com/v2/prices/'+sym+'-USD/spot', {{signal:c.signal, cache:'no-store'}});
  const j = await r.json();
  if(j && j.data && j.data.amount) return parseFloat(j.data.amount);
  throw new Error('cb');
}}
async function fetchKR(sym){{
  const m = {{BTC:'XBTUSD',ETH:'ETHUSD',SOL:'SOLUSD',XRP:'XRPUSD',TRX:'TRXUSD'}};
  if(!m[sym]) throw new Error('kr');
  const c = new AbortController(); setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.kraken.com/0/public/Ticker?pair='+m[sym], {{signal:c.signal, cache:'no-store'}});
  const j = await r.json();
  const k = Object.keys(j.result || {{}})[0];
  if(k && j.result[k].c) return parseFloat(j.result[k].c[0]);
  throw new Error('kr');
}}
async function fetchKC(sym){{
  const c = new AbortController(); setTimeout(()=>c.abort(), 2200);
  const r = await fetch('https://api.kucoin.com/api/v1/market/orderbook/level1?symbol='+sym+'-USDT', {{signal:c.signal, cache:'no-store'}});
  const j = await r.json();
  if(j && j.data && j.data.price) return parseFloat(j.data.price);
  throw new Error('kc');
}}
async function pollPrices(){{
  const syms = ["BTC","ETH","SOL","XRP","BNB","TRX"];
  let ok = false;
  await Promise.all(syms.map(async s => {{
    try{{
      const px = await Promise.any([fetchCB(s), fetchKR(s), fetchKC(s)]);
      if(px > 0){{ applyTick(s, px); ok = true; }}
    }}catch(e){{}}
  }}));
  if(ok) document.getElementById('ws-st').innerText = 'Live (1.5s poll) • ' + new Date().getSeconds() + 's';
}}
setInterval(pollPrices, 1500);
pollPrices();
"""

    tax_lbl = f" | Tax ({int(TAX_RATE*100)}%): ₹{tax_inr:,.2f}" if TAX_RATE > 0 else " | Tax: Off"

    # CHANGE 8: version aur fee header mein dynamic, TDS label nahi
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0"><meta http-equiv="refresh" content="120">
<title>SAIF'S APEXQUANT // {VERSION}</title><style>{CSS}</style></head><body>
<div class="header">
  <div>
    <div class="title">SAIF'S APEXQUANT // {VERSION}</div>
    <div class="sub">{esc(now.strftime('%Y-%m-%d %H:%M:%S IST'))} • {LEVERAGE}x ISOLATED • {FEE_RATE*100:.2f}% FEE • PAPER</div>
  </div>
  <div class="right-hdr">
    <div class="clock" id="clk">{esc(now.strftime('%H:%M:%S IST'))}</div>
    <button class="sync-btn" onclick="window.location.href=window.location.pathname+'?t='+Date.now()">↻ SYNC</button>
  </div>
</div>

<div class="grid">
  <div class="card" style="border-color:#00ff9d44">
    <div class="meta" id="roi-lbl">TOTAL PORTFOLIO EQUITY ({roi:+.2f}%)</div>
    <div class="price" id="live-eq" style="color:{col(roi)}">₹{equity_inr:,.2f}</div>
    {spark_svg}
    <div class="meta" id="unrl-lbl">Unrealized Net: {unrl_inr:+.2f} ₹ | 1$ = ₹{usd_inr:.2f}</div>
  </div>
  <div class="card" style="border-color:#38bdf844">
    <div class="meta">WALLET &amp; TRADE ALLOCATION</div>
    <div style="font-size:13px;font-weight:800;color:#f59e0b;margin:4px 0">In Trades: ₹{margin_dep_inr:,.2f}</div>
    <div style="font-size:13px;font-weight:800;color:#00ff9d;margin:4px 0">Free Wallet: ₹{free_inr:,.2f}</div>
    <div class="meta">Leverage: {LEVERAGE}x Isolated | Slots: {len(state['positions'])}/3</div>
  </div>
  <div class="card">
    <div class="meta">DAILY NET P&amp;L (AFTER FEES)</div>
    <div class="price" style="color:{col(daily_pnl_inr)}">{daily_pnl_inr:+.2f} ₹</div>
    <div class="meta">BTC: {esc(btc_regime)} | Fees: ₹{fees_inr:,.2f}{tax_lbl}</div>
  </div>
  <div class="card">
    <div class="meta">WIN RATE / PF ({state['total_trades']} trades)</div>
    <div class="price">{wr:.0f}% / {pf:.2f}x</div>
    <div class="meta"><span id="ws-st" style="color:#00ff9d">Live (1.5s poll)</span></div>
  </div>
</div>

<div class="sec">LIVE CANDLESTICK CHART</div>
<div class="card"><div class="pill-bar">{pills}</div><div id="tv"></div></div>

<div class="sec">ACTIVE TRADES (MARGIN, {LEVERAGE}x LEVERAGE, SL RISK &amp; TP PROFIT)</div>
<div class="grid">{act}</div>

<div class="sec">MULTI-TIMEFRAME REGIME MATRIX</div>
<table><tr><th>Coin</th><th>15m</th><th>1H</th><th>4H</th><th>RSI</th><th>ADX</th><th>Quantum Radar</th></tr>{mrows}</table>

<div class="sec">24x7 REAL-TIME INR LIVE TICKER STREAM</div>
<div class="grid">{tcards}</div>

<div class="sec">LIVE GLOBAL CRYPTO NEWS WIRE</div>
<div class="card" style="font-size:11px">{nws}</div>

<div class="sec">EXECUTION &amp; PROFIT LEDGER</div>
<table><tr><th>Time</th><th>Pair &amp; Lev</th><th>Action &amp; Rationale</th><th>Fill</th><th>Fee/Tax</th><th>Net P&amp;L</th></tr>{trades}</table>

<script src="https://s3.tradingview.com/tv.js"></script><script>{js}</script></body></html>"""


def main():
    usd_inr = get_usd_inr()
    news = get_news()
    state = load_state(usd_inr)

    hist = {}
    for pair in PAIRS:
        try:
            d15 = clean_df(yf.download(pair, period="5d", interval="15m", progress=False))
            d1h = clean_df(yf.download(pair, period="1mo", interval="1h", progress=False))
            d4 = clean_df(yf.download(pair, period="3mo", interval="1h", progress=False))
            d4 = d4.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                        "Close": "last", "Volume": "sum"}).dropna()
            if len(d15) > 60 and len(d1h) > 60 and len(d4) > 55:
                hist[pair] = (d15, d1h, d4)
        except Exception as e:
            print("Data fail", pair, e)

    veto_cache = {}

    for cycle in range(CYCLES):
        now = datetime.now(IST)
        now_ts = time.time()
        live = get_live_prices_usd()

        today = now.strftime("%Y-%m-%d")
        if state["last_day"] != today:
            state["daily_pnl"], state["last_day"], state["loss_streak"] = 0.0, today, 0

        active, ticker_cards, matrix = [], [], []
        unrl_usd, margin_dep_usd = 0.0, 0.0
        btc_dumping, btc_regime = False, "NORMAL"

        if "BTC-USD" in hist:
            b1 = compute_indicators(hist["BTC-USD"][1], live.get("BTC"))
            if b1["pct_change"] <= -1.5:
                btc_dumping, btc_regime = True, f"DUMPING ({b1['pct_change']:.2f}%)"
            elif b1["pct_change"] >= 1.5:
                btc_regime = f"SURGING (+{b1['pct_change']:.2f}%)"

        for pair in PAIRS:
            if pair not in hist:
                continue
            sym = pair.replace("-USD", "")
            label = f"{sym}/INR"
            d15, d1h, d4 = hist[pair]
            lu = live.get(sym)
            m15 = compute_indicators(d15, lu)
            h1 = compute_indicators(d1h, lu)
            h4 = compute_indicators(d4, lu)

            spot_usd = lu if lu else m15["price"]
            atr_usd = max(m15["atr"], spot_usd * 0.0022)
            signal, why_no, trends = entry_signal(m15, h1, h4)
            status = "SCANNING"

            pos = state["positions"].get(pair)
            if pos:
                pos.setdefault("realized", 0.0)
                pos.setdefault("tp1", False)
                pos.setdefault("tp2", False)
                pos.setdefault("peak", pos["entry"])
                pos.setdefault("opened_ts", now_ts)

                side, lev = pos["side"], pos.get("leverage", LEVERAGE)
                long = side == "LONG"
                slip = (1 - SLIPPAGE_RATE) if long else (1 + SLIPPAGE_RATE)
                fill_usd = spot_usd * slip
                pos["peak"] = max(pos["peak"], spot_usd) if long else min(pos["peak"], spot_usd)
                hours_open = (now_ts - pos["opened_ts"]) / 3600.0
                pct = ((fill_usd - pos["entry"]) / pos["entry"] * 100) if long else ((pos["entry"] - fill_usd) / pos["entry"] * 100)

                if pct >= 0.40:
                    lock = pos["entry"] * (1.0014 if long else 0.9986)
                    chand = pos["peak"] - atr_usd * 1.05 if long else pos["peak"] + atr_usd * 1.05
                    pos["sl"] = max(pos["sl"], lock, chand) if long else min(pos["sl"], lock, chand)

                # CHANGE 1: SL kabhi peeche nahi hatega (long max, short min)
                if pct >= 0.85 and not pos["tp1"]:
                    book(state, pos, label, pos["qty"] * 0.5, fill_usd, f"TP1 {side} (+0.85%)", "50% banked, SL +0.42%", now, usd_inr)
                    new_sl = pos["entry"] * (1.0042 if long else 0.9958)
                    pos["sl"] = max(pos["sl"], new_sl) if long else min(pos["sl"], new_sl)
                    pos["tp1"] = True
                if pct >= 1.70 and not pos["tp2"]:
                    book(state, pos, label, pos["qty"] * 0.5, fill_usd, f"TP2 {side} (+1.70%)", "50% of rest banked", now, usd_inr)
                    new_sl = pos["entry"] * (1.010 if long else 0.990)
                    pos["sl"] = max(pos["sl"], new_sl) if long else min(pos["sl"], new_sl)
                    pos["tp2"] = True

                hit_sl = spot_usd <= pos["sl"] if long else spot_usd >= pos["sl"]
                stale = hours_open >= 3.5 and abs(pct) < 0.35

                if hit_sl or stale:
                    if hit_sl:
                        px_usd = (min(pos["sl"], spot_usd) if long else max(pos["sl"], spot_usd)) * slip
                    else:
                        px_usd = fill_usd
                    tag = f"EXIT {side}" if hit_sl else "TIME EXIT"
                    book(state, pos, label, pos["qty"], px_usd, tag, "Stop/trail hit" if hit_sl else "Stale trade", now, usd_inr)
                    total_usd = finalize(state, pair, pos, now_ts)
                    status = f"CLOSED ({total_usd * usd_inr:+.0f}₹)"
                else:
                    gross_usd = (fill_usd - pos["entry"]) * pos["qty"] if long else (pos["entry"] - fill_usd) * pos["qty"]
                    net_usd = gross_usd - fill_usd * pos["qty"] * FEE_RATE
                    notional_usd = pos["entry"] * pos["qty"]
                    margin_usd = notional_usd / lev
                    unrl_usd += net_usd
                    margin_dep_usd += margin_usd
                    e = pos["entry"]
                    tp1_p = e * (1.0085 if long else 0.9915)
                    tp2_p = e * (1.017 if long else 0.983)
                    sl_diff = (pos["sl"] - e) if long else (e - pos["sl"])
                    sl_pnl_usd = (sl_diff * pos["qty"]) - (pos["sl"] * pos["qty"] * FEE_RATE)
                    tp1_pnl_usd = (abs(tp1_p - e) * pos["qty"]) - (tp1_p * pos["qty"] * FEE_RATE)
                    tp2_pnl_usd = (abs(tp2_p - e) * pos["qty"]) - (tp2_p * pos["qty"] * FEE_RATE)
                    status = f"{side} {lev}x ({net_usd / max(margin_usd, 1e-9) * 100:+.1f}% ROE)"
                    active.append({
                        "sym": sym, "pair": label, "side": side, "lev": lev,
                        "entry_usd": e, "qty": pos["qty"], "sl_usd": pos["sl"], "tp1_usd": tp1_p, "tp2_usd": tp2_p,
                        "margin_usd": margin_usd, "notional_usd": notional_usd, "sl_pnl_usd": sl_pnl_usd,
                        "tp1_pnl_usd": tp1_pnl_usd, "tp2_pnl_usd": tp2_pnl_usd,
                        "pnl_usd": net_usd, "roe": net_usd / max(margin_usd, 1e-9) * 100, "pattern": pos.get("pattern", "")
                    })
            else:
                cd = state["cooldown"].get(pair, 0)
                longs = sum(1 for p in state["positions"].values() if p["side"] == "LONG")
                shorts = sum(1 for p in state["positions"].values() if p["side"] == "SHORT")

                if state["daily_pnl"] <= -(state["capital"] * 0.025):
                    status = "DAILY BREAKER"
                elif now_ts < state["global_pause_until"]:
                    status = "STREAK SHIELD 2H"
                elif now_ts < cd:
                    status = "COOLDOWN 90M"
                elif m15["spike_ratio"] >= 2.8:
                    status = "VOLATILITY SPIKE"
                elif signal is None:
                    status = f"NO SETUP: {why_no}"
                elif len(state["positions"]) >= 3:
                    status = "MAX 3 SLOTS"
                elif signal == "LONG" and btc_dumping and pair != "BTC-USD":
                    status = "BTC DUMP GUARD"
                elif signal == "LONG" and longs >= 2:
                    status = "MAX 2 LONGS"
                elif signal == "SHORT" and shorts >= 2:
                    status = "MAX 2 SHORTS"
                else:
                    key = (pair, signal)
                    if key not in veto_cache or now_ts - veto_cache[key][0] > 900:
                        veto_cache[key] = (now_ts, ai_news_veto(pair, signal, news))
                    veto, why_ai = veto_cache[key][1]
                    if veto:
                        status = f"NEWS VETO: {why_ai}"
                    else:
                        long = signal == "LONG"
                        dd = 0.5 if state["capital"] < state["peak_equity"] * 0.96 else 1.0
                        # CHANGE 3: risk 0.38% aur cap Rs 400 wapas; max notional = capital*0.25*dd
                        risk_usd = min(state["capital"] * 0.0038 * dd, 400.0 / usd_inr)
                        sl_dist_usd = atr_usd * 1.15
                        fill_usd = spot_usd * ((1 + SLIPPAGE_RATE) if long else (1 - SLIPPAGE_RATE))

                        risk_qty = risk_usd / sl_dist_usd
                        max_notional_usd = state["capital"] * 0.25 * dd
                        qty = min(risk_qty, max_notional_usd / fill_usd)

                        notional_usd = fill_usd * qty
                        margin_usd = notional_usd / LEVERAGE
                        free_usd = state["capital"] - margin_dep_usd
                        if margin_usd > free_usd:
                            status = "NO FREE MARGIN"
                        else:
                            fee_usd = notional_usd * FEE_RATE
                            state["capital"] -= fee_usd
                            state["daily_pnl"] -= fee_usd
                            state["total_fees_paid"] += fee_usd
                            margin_dep_usd += margin_usd
                            sl_usd = fill_usd - sl_dist_usd if long else fill_usd + sl_dist_usd
                            tp1_p = fill_usd * (1.0085 if long else 0.9915)
                            tp2_p = fill_usd * (1.017 if long else 0.983)
                            sl_pnl_usd = -(sl_dist_usd * qty) - (sl_usd * qty * FEE_RATE)
                            tp1_pnl_usd = (abs(tp1_p - fill_usd) * qty) - (tp1_p * qty * FEE_RATE)
                            tp2_pnl_usd = (abs(tp2_p - fill_usd) * qty) - (tp2_p * qty * FEE_RATE)
                            state["positions"][pair] = {
                                "side": signal, "leverage": LEVERAGE, "entry": fill_usd, "peak": fill_usd, "qty": qty,
                                "sl": sl_usd, "tp1": False, "tp2": False, "opened_ts": now_ts,
                                "pattern": m15["pattern"], "realized": -fee_usd
                            }
                            log_trade({
                                "time": now.strftime("%Y-%m-%d %H:%M:%S"), "pair": label,
                                "side": f"OPEN {signal}", "lev": f"{LEVERAGE}x",
                                "margin": round(margin_usd * usd_inr, 2),
                                "price": round(fill_usd * usd_inr, 2),
                                "fees": round(fee_usd * usd_inr, 2),
                                "pnl": round(-fee_usd * usd_inr, 2),
                                "why": f"{m15['pattern']} | {why_ai}"
                            })
                            status = f"OPENED {signal}"
                            active.append({
                                "sym": sym, "pair": label, "side": signal, "lev": LEVERAGE,
                                "entry_usd": fill_usd, "qty": qty, "sl_usd": sl_usd, "tp1_usd": tp1_p, "tp2_usd": tp2_p,
                                "margin_usd": margin_usd, "notional_usd": notional_usd, "sl_pnl_usd": sl_pnl_usd,
                                "tp1_pnl_usd": tp1_pnl_usd, "tp2_pnl_usd": tp2_pnl_usd,
                                "pnl_usd": -fee_usd, "roe": -fee_usd / margin_usd * 100, "pattern": m15["pattern"]
                            })

            ticker_cards.append({
                "sym": sym, "pair": label, "price_inr": spot_usd * usd_inr, "trend4h": trends[2],
                "rsi": m15["rsi"], "adx": h1["adx"], "pattern": m15["pattern"], "status": status
            })
            matrix.append({"sym": sym, "trend": trends, "rsi": m15["rsi"], "adx": h1["adx"], "status": status})

        equity_usd = state["capital"] + unrl_usd
        state["peak_equity"] = max(state["peak_equity"], equity_usd)
        if cycle == 0:
            state["equity_history"] = (state["equity_history"] + [round(equity_usd, 4)])[-60:]
        save_state(state)

        with open("index.html", "w", encoding="utf-8") as f:
            f.write(render_html(state, now, usd_inr, equity_usd, unrl_usd, margin_dep_usd, active, ticker_cards, matrix, news, btc_regime))
        print(f"[{now.strftime('%H:%M:%S')}] cycle {cycle + 1}/{CYCLES} equity ₹{equity_usd * usd_inr:,.2f} (${equity_usd:,.2f}) open={len(state['positions'])}")

        if cycle < CYCLES - 1:
            time.sleep(CYCLE_SECONDS)


if __name__ == "__main__":
    main()
