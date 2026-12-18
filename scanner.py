#!/usr/bin/env python3
"""
M-R-M-H scalp scanner (1m + 3m) on OKX spot USDT pairs.
Entry = the indicator line JUST TURNED blue (long) / red (short) on the last closed
candle of BOTH 1m and 3m (on each timeframe it was the other colour before).

Usage:
  python scanner.py                 # one scan
  python scanner.py --loop 29       # scan every minute for 29 minutes
"""
import os, sys, time, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests

BASE = "https://www.okx.com"

# ---- indicator settings (same as Pine defaults) ----
BB_LEN, BB_MULT, MIN_BB_WIDTH = 20, 2.0, 0.5
LONG_TH, SHORT_TH = 55.0, 45.0
RMA_LEN, ATR_LEN = 15, 20

STABLES = {"USDC", "DAI", "TUSD", "FDUSD", "USDD", "PYUSD", "USDP", "EURT", "USDG"}
BAR_MS = {"1m": 60_000, "3m": 180_000}

_lock = threading.Lock()
_next = [0.0]
MIN_GAP = 0.06  # ~16 req/s (OKX limit is 20/s on candles)


def throttle():
    with _lock:
        t = max(time.time(), _next[0])
        _next[0] = t + MIN_GAP
    d = t - time.time()
    if d > 0:
        time.sleep(d)


def get(path, params, tries=4):
    for k in range(tries):
        throttle()
        try:
            r = requests.get(BASE + path, params=params, timeout=10)
            if r.status_code == 429:
                time.sleep(1 + k)
                continue
            r.raise_for_status()
            j = r.json()
            if j.get("code") == "0":
                return j["data"]
        except Exception:
            time.sleep(0.5 * (k + 1))
    return None


def universe(top, min_vol):
    data = get("/api/v5/market/tickers", {"instType": "SPOT"}) or []
    rows = []
    for t in data:
        inst = t["instId"]
        if not inst.endswith("-USDT"):
            continue
        if inst.split("-")[0] in STABLES:
            continue
        try:
            vol = float(t["volCcy24h"])  # quote (USDT) volume on spot
        except Exception:
            continue
        if vol >= min_vol:
            rows.append((vol, inst))
    rows.sort(reverse=True)
    return [i for _, i in rows[:top]]


def candles(inst, bar):
    d = get("/api/v5/market/candles", {"instId": inst, "bar": bar, "limit": 300})
    if not d:
        return None
    d = [x for x in d if x[8] == "1"]          # closed candles only
    if len(d) < 60:
        return None
    d.reverse()                                 # oldest -> newest
    df = pd.DataFrame(d).iloc[:, :6]
    df.columns = ["ts", "open", "high", "low", "close", "vol"]
    df = df.astype(float)
    if time.time() * 1000 - df.ts.iloc[-1] > 4 * BAR_MS[bar]:
        return None                             # dead / stale pair
    return df


def rma(x, n):
    return x.ewm(alpha=1 / n, adjust=False).mean()


def signals(df):
    """(sig, fade): sig = +1 buy / -1 sell / 0 per bar; fade = the oscillator line."""
    o, h, l, c = df.open, df.high, df.low, df.close
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = rma(tr, ATR_LEN)
    base = rma(c, RMA_LEN)
    long_f = (c > base + atr).to_numpy()
    short_f = (c < base - atr).to_numpy()

    state = np.zeros(len(df))                   # Pine 'var score/sig'
    s = 0
    for i in range(len(df)):
        if long_f[i] and not short_f[i]:
            s = 1
        if short_f[i]:
            s = -1
        state[i] = s

    mid = c.rolling(BB_LEN).mean()
    sd = c.rolling(BB_LEN).std(ddof=0)
    width = (2 * BB_MULT * sd) / mid * 100
    src = (o + h + l + c) / 4
    basis = src.rolling(BB_LEN).mean()
    dev = BB_MULT * src.rolling(BB_LEN).std(ddof=0)
    pos = 100 * (src - (basis - dev)) / (2 * dev)
    bb = np.where(pos > LONG_TH, 1, np.where(pos < SHORT_TH, -1, 0))
    wide = (width > MIN_BB_WIDTH).to_numpy()

    buy = (bb == 1) & (state == 1) & wide
    sell = (bb == -1) & (state == -1) & wide
    sig = np.where(buy, 1, np.where(sell, -1, 0))
    fade = np.zeros(len(sig))
    f = 0.0
    for i, v in enumerate(sig):                 # Pine fadeSignal (10% decay per bar)
        f = float(v) if v != 0 else f * 0.9
        fade[i] = f
    return sig, fade                            # fade > 0 = blue line, < 0 = red line


def turned(df):
    """Direction (+1 blue / -1 red) if the line JUST changed colour on the last closed candle, else 0."""
    sig, fade = signals(df)
    cur = int(sig[-1])
    if cur == 0 or fade[-2] * cur > 0:          # no signal, or line was already that colour
        return 0, 0.0
    return cur, float(fade[-1])


def check_1m(inst):
    df = candles(inst, "1m")
    if df is None:
        return None
    d, _ = turned(df)
    if d == 0:
        return None
    return inst, d, float(df.close.iloc[-1]), int(df.ts.iloc[-1])


def check_3m(args):
    inst, d1, price, ts = args
    df = candles(inst, "3m")
    if df is None:
        return None
    d3, _ = turned(df)
    if d3 != d1:
        return None
    return inst, d1, price, ts


def scan(top, min_vol):
    coins = universe(top, min_vol)
    with ThreadPoolExecutor(6) as ex:
        c1 = [r for r in ex.map(check_1m, coins) if r]
        hits = [r for r in ex.map(check_3m, c1) if r]
    return len(coins), hits


def tg(text):
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("Telegram: secrets missing", flush=True)
        return
    try:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          json={"chat_id": chat, "text": text}, timeout=10)
        print("Telegram: sent" if r.ok else f"Telegram error {r.status_code}: {r.text[:200]}", flush=True)
    except Exception as e:
        print("Telegram exception:", type(e).__name__, flush=True)


def fmt(hit):
    inst, d, price, ts = hit
    side = "🟢 LONG" if d == 1 else "🔴 SHORT"
    col = "BLUE" if d == 1 else "RED"
    t = time.strftime("%H:%M:%S", time.gmtime(ts / 1000 + 60))
    return (f"{side} {inst}\nPrice {price:g}\n"
            f"1m line just turned {col} ✓\n3m line just turned {col} ✓\n"
            f"1m candle closed {t} UTC")


def run_once(args, seen):
    t0 = time.time()
    n, hits = scan(args.top, args.min_vol)
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{stamp}] scanned {n} coins in {time.time()-t0:.1f}s -> {len(hits)} hit(s)", flush=True)
    for h in hits:
        key = (h[0], h[1], h[3])
        if key in seen:
            continue
        seen.add(key)
        msg = fmt(h)
        print(msg + "\n", flush=True)
        tg(msg)
    if not hits:
        tg(f"Scan {stamp} UTC: no coin just flipped on both 1m and 3m.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=float, default=0, help="minutes to keep scanning (0 = once)")
    ap.add_argument("--top", type=int, default=250, help="top N coins by 24h volume")
    ap.add_argument("--min-vol", type=float, default=300_000, help="min 24h USDT volume")
    args = ap.parse_args()

    seen = set()
    if args.loop <= 0:
        run_once(args, seen)
        return
    end = time.time() + args.loop * 60
    while time.time() < end:
        # wake 4s after each minute so the 1m candle is confirmed
        wait = 60 - (time.time() % 60) + 4
        if time.time() + wait > end:
            break
        time.sleep(wait)
        run_once(args, seen)


if __name__ == "__main__":
    main()
