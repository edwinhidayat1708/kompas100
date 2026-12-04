#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KOMPAS100 SWING SCANNER V8.1
============================
V8 UTUH (7 filter, 18 fitur, pencarian threshold OOF, kalibrasi isotonic) + empat perbaikan:

  A. Selaraskan backtest dengan live (inti)
     1. Satu aturan entry: sinyal dari close T, entry di OPEN T+1. Jika open > close + ENTRY_CHASE_ATR x ATR
        trade DILEWATI - aturan ini sekarang ikut di label training, evaluasi OOF, dan forward-test log
        (dulu hanya ada di pesan Telegram, tidak pernah diuji).
     2. Pesan Telegram memberi stop/target sebagai JARAK dari entry aktual (bukan harga mati dari close).
        Aturan "geser stop ke breakeven" dihapus karena tidak pernah disimulasikan.
     3. Evaluasi OOF (select_threshold) memakai aturan pemilihan yang SAMA dengan live: maksimal MAX_SIGNALS
        per hari, filter korelasi 60 hari, dan kunci posisi (saham yang masih berjalan tidak dipilih lagi;
        lama posisi = hari keluar sebenarnya, bukan HORIZON penuh).
  B. Perbaikan data
     4. CA_DOWN 0,70 -> 0,60: crash nyata (ARB, rasio ~0,65) tidak lagi dianggap aksi korporasi dan dihapus.
     5. fix_volume_units dibatasi: band 80-125x (bukan 60-170x), jendela median 20 hari, dan HANYA diterapkan
        jika >= UNIT_CONFIRM_MIN saham menunjukkan pergeseran searah di sekitar tanggal yang sama
        (pergeseran satuan Yahoo itu massal; lonjakan volume nyata itu per-saham).
  C. Operasional
     6. Bug Telegram: '<' mentah di parse_mode=HTML diganti &lt;; jika Telegram tetap menolak (400 parse),
        pesan dikirim ulang sebagai teks polos. Kegagalan kirim -> exit code 2.
     7. Kalender libur BEI (HOLIDAYS + holidays.txt) dipakai di expected_trading_day, diagnosa data basi,
        dan guard 'hari ini libur' (tidak mengirim ulang sinyal kemarin).
  D. Shadow log
     8. Semua kandidat lolos threshold yang TIDAK dikirim (kena korelasi / batas jumlah) dicatat di log
        dengan sent=0. Saat regime RISK-OFF, kandidat tetap dicatat (tag=RISKOFF) sehingga nilai gerbang
        regime bisa diukur. Ringkasan forward-test memisahkan sinyal terkirim dan shadow.
     9. Sinyal PENDING tidak lagi tersangkut jika sahamnya tersaring filter spekulatif.

Dependensi : pip install pandas numpy yfinance xgboost scikit-learn requests
Env        : TELEGRAM_TOKEN, TELEGRAM_CHAT_ID (opsional)
Jalankan   : python scanner_v8.py            (live)
             python scanner_v8.py --dry-run  (cetak pesan, tidak kirim Telegram, tidak tulis log)
             python scanner_v8.py --force    (abaikan cek libur / data belum update)
"""
from __future__ import annotations

import argparse
import html
import logging
import os
import re
import sys
import time
import warnings
from datetime import datetime, time as dtime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
import yfinance as yf
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore", category=FutureWarning)
log = logging.getLogger("scanner")

# =============================================================================
# KONFIGURASI
# =============================================================================
# KOMPAS100 periode efektif 3 Agustus 2026 - 29 Januari 2027 (Peng-00148/BEI.POP/07-2026).
# PERBARUI tiap Februari & Agustus (evaluasi berikutnya diumumkan akhir Januari 2027).
KOMPAS100 = [
    "AADI", "ACES", "ADMR", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ARCI", "ARTO",
    "ASII", "BBCA", "BBNI", "BBRI", "BBTN", "BBYB", "BFIN", "BIPI", "BKSL", "BMRI",
    "BNBR", "BRIS", "BRMS", "BRPT", "BSDE", "BUKA", "BULL", "BUMI", "BUVA", "CBDK",
    "CMRY", "COIN", "CPIN", "CTRA", "CUAN", "DEWA", "DSNG", "ELSA", "EMAS", "EMTK",
    "ENRG", "ERAA", "ESSA", "EXCL", "GGRM", "GOTO", "HEAL", "HRTA", "HRUM", "ICBP",
    "IMPC", "INCO", "INDF", "INDY", "INET", "INKP", "ISAT", "ITMG", "JPFA", "JSMR",
    "KIJA", "KLBF", "KPIG", "LSIP", "MAPA", "MAPI", "MBMA", "MDKA", "MEDC", "MIKA",
    "MINA", "MYOR", "NCKL", "PANI", "PGAS", "PGEO", "PNLF", "PSAB", "PTBA", "PTRO",
    "PWON", "RAJA", "RATU", "RMKE", "SCMA", "SGER", "SMGR", "SMIL", "SMRA", "SSIA",
    "TAPG", "TINS", "TLKM", "TOBA", "TOWR", "TPIA", "UNTR", "UNVR", "WIFI", "WIRG",
]
BIG4 = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK"]

# --- Data
YEARS_BACK = 7
SCAN_TIME_WIB = "18:00"        # jadwal run (diatur di .github/workflows/scanner.yml, cron 11:00 UTC)


def history_window():
    """(start, end) eksplisit. 'period=7y' bukan period resmi yfinance, jadi dipakai tanggal."""
    today = datetime.now(ZoneInfo("Asia/Jakarta")).date()
    start = (pd.Timestamp(today) - pd.DateOffset(years=YEARS_BACK)).date()
    return start.isoformat(), None


MIN_HISTORY = 260
MIN_UNIVERSE_OK = 0.70
WIB = ZoneInfo("Asia/Jakarta")
MARKET_FINAL_TIME = dtime(16, 30)
RETRY_ATTEMPTS = 3
RETRY_WAIT_SEC = 8 * 60
MAX_MISSING_BARS_OK = 2
FETCH_DIAG: dict = {}

# --- Kalender libur BEI. Isi/lengkapi dari kalender resmi BEI (libur nasional + cuti bersama).
# Cara termudah: buat file holidays.txt di repo, satu tanggal per baris (YYYY-MM-DD), '#' = komentar.
HOLIDAYS_FILE = "holidays.txt"


def _load_holidays(path: str = HOLIDAYS_FILE) -> set:
    hs = {"2026-12-25", "2027-01-01"}                 # hanya yang pasti; sisanya lewat holidays.txt
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.split("#")[0].strip()
                if not ln:
                    continue
                try:
                    hs.add(pd.Timestamp(ln).date().isoformat())
                except Exception:                      # noqa: BLE001
                    pass
    return hs


HOLIDAYS = _load_holidays()


def is_trading_day(d) -> bool:
    return d.weekday() < 5 and d.isoformat() not in HOLIDAYS


# --- Label triple-barrier (semua dalam kelipatan ATR14 pada hari sinyal)
TP_ATR = 2.5
SL_ATR = 1.25
HORIZON = 7
COST_ROUNDTRIP = 0.004

# --- Filter IDX
ADJUST_DIVIDENDS = False
LOT_SIZE = 100
ANCHORS = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "TLKM.JK", "ASII.JK"]
ANCHOR_MIN_VALUE = 2e10
# CA_DOWN 0,70 -> 0,60: ARB maksimum 35% (rasio 0,65). Dengan 0,70 crash nyata dianggap glitch dan dihapus
# dari data (ekor kiri hilang). Split 3:2 (rasio 0,667) tidak tertangkap; Yahoo biasanya sudah meng-adjust-nya.
CA_DOWN, CA_UP = 0.60, 1.40
SPLIT_FACTORS = [2, 3, 4, 5, 8, 10, 20, 25, 40, 50, 100]
MAX_CA_EVENTS = 6
# Koreksi satuan volume per-saham (lot <-> lembar = x100), dibatasi:
UNIT_BAND = (80, 125)          # rasio median sesudah/sebelum harus ~100x (dulu 60-170x)
UNIT_WIN = 20                  # jendela median (hari bursa)
UNIT_CONFIRM_MIN = 3           # minimal saham (termasuk dirinya) dengan pergeseran searah di sekitar tanggal yang sama
UNIT_CONFIRM_DAYS = 7          # toleransi tanggal (hari kalender)
MIN_LIQUID_WARN = 25
MIN_PRICE = 150
MIN_VALUE_IDR = 5e9
SPEC_EXCLUDE_PCT = 0.10
SPEC_JUMP = 0.09
REGIME_GATE = True
BREADTH_MIN = 0.35

# --- Validasi walk-forward
WF_FOLDS = 5
WF_TEST_DAYS = 120
MIN_TRAIN_ROWS = 15000
MIN_OOF_TRADES = 60
MIN_EXP_R = 0.10

# --- Output & eksekusi (aturan SAMA untuk label, OOF, live, dan log)
MAX_SIGNALS = 5
CORR_MAX = 0.75
CORR_WIN = 60
ENTRY_CHASE_ATR = 0.5          # open > close + 0,5 ATR => trade dilewati
SHADOW_MAX = 15                # maksimal kandidat shadow yang dicatat per hari
FALLBACK_Q = 0.90              # saat validasi gagal: kandidat shadow memakai persentil ke-90 skor OOF (hanya dicatat)
LOG_PATH = "signals_log.csv"

FEATURES = [
    "Dist_MA200", "MA50_Slope", "ATR_Pct",
    "ATR_Compress", "BB_Width_Rel", "Dist_High20_ATR",
    "Range_Expansion", "Value_Ratio", "CLV",
    "RS20", "RS60", "RS_Rank",
    "Ext_MA20_ATR",
    "IHSG_vs_MA50", "Breadth50", "Cross_Asset_Div", "SP500_Ret5", "USDIDR_Ret5",
]
OPTIONAL_MACRO = ["SP500_Ret5", "USDIDR_Ret5", "Cross_Asset_Div"]
REQUIRED = [f for f in FEATURES if f not in OPTIONAL_MACRO]

LOG_COLS = ["signal_date", "ticker", "prob", "sent", "tag", "close", "atr", "entry_date", "entry_price",
            "tp", "sl", "status", "exit_date", "exit_price", "R_net", "days_held"]
DONE = ["TP", "SL", "TIMEOUT"]


# =============================================================================
# UTILITAS DATA
# =============================================================================
def clean_index(idx) -> pd.DatetimeIndex:
    idx = pd.to_datetime(idx)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        for lvl in range(df.columns.nlevels):
            if "Close" in df.columns.get_level_values(lvl):
                df = df.copy()
                df.columns = df.columns.get_level_values(lvl)
                break
    return df


def _tidy_ohlcv(df):
    if df is None or len(df) == 0:
        return None
    df = _flatten(df)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in cols):
        return None
    df = df[cols].copy()
    df.index = clean_index(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) == 0:
        return None
    raw_last = df.index[-1]
    raw_tail = "; ".join(f"{i:%d %b} C={r['Close']:.0f} V={r['Volume']:.0f}" for i, r in df.tail(3).iterrows())
    df = df[df["Volume"] > 0]
    df = df[df["High"] >= df["Low"]]
    df.attrs["raw_last"] = raw_last
    df.attrs["raw_tail"] = raw_tail
    return df


def drop_partial_bar(obj):
    """Buang bar hari ini jika run terjadi sebelum bursa final."""
    if obj is None or len(obj) == 0:
        return obj
    now = datetime.now(WIB)
    if now.weekday() < 5 and obj.index[-1].date() == now.date() and now.time() < MARKET_FINAL_TIME:
        return obj.iloc[:-1]
    return obj


def fetch_universe(tickers):
    out, failed, raw_last = {}, [], {}
    raw = None
    try:
        start, end = history_window()
        raw = yf.download(tickers, start=start, end=end, interval="1d", group_by="ticker",
                          auto_adjust=ADJUST_DIVIDENDS, progress=False, threads=True)
    except Exception as e:                      # noqa: BLE001
        log.error("Download batch gagal: %s", e)
    for t in tickers:
        df = None
        try:
            if raw is not None and isinstance(raw.columns, pd.MultiIndex) \
                    and t in raw.columns.get_level_values(0):
                df = _tidy_ohlcv(raw[t])
        except Exception as e:                  # noqa: BLE001
            log.warning("Parse batch %s gagal: %s", t, e)
        if df is None or len(df) < MIN_HISTORY:
            try:
                df = _tidy_ohlcv(yf.Ticker(t).history(start=history_window()[0], end=history_window()[1],
                                                     interval="1d", auto_adjust=ADJUST_DIVIDENDS))
            except Exception as e:              # noqa: BLE001
                log.warning("Retry %s gagal: %s", t, e)
        if df is not None:
            if df.attrs.get("raw_last") is not None:
                raw_last[t] = df.attrs["raw_last"]
            if t == "BBCA.JK":
                FETCH_DIAG["raw_tail"] = df.attrs.get("raw_tail")
        if df is None or len(df) < MIN_HISTORY:
            failed.append(t)
            continue
        out[t] = drop_partial_bar(df)
    FETCH_DIAG["raw_last"] = raw_last
    return out, failed


def expected_trading_day(now=None) -> pd.Timestamp:
    """Hari bursa terakhir yang SEHARUSNYA sudah punya bar final, memperhitungkan akhir pekan DAN HOLIDAYS."""
    now = now or datetime.now(WIB)
    d = now.date()
    if (not is_trading_day(d)) or now.time() < MARKET_FINAL_TIME:
        d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return pd.Timestamp(d)


def diagnose_freshness(global_last, expected, ihsg, diag):
    """Return (status, penjelasan). status: 'fresh' | 'holiday_or_lag' | 'problem'."""
    if global_last >= expected:
        return "fresh", ""
    ihsg_last = ihsg.index[-1] if ihsg is not None and len(ihsg) else None
    raw_last = [d for d in (diag.get("raw_last") or {}).values() if d is not None]
    raw_max = max(raw_last) if raw_last else None
    missing = int(np.busday_count((global_last + pd.Timedelta(days=1)).date(),
                                  (expected + pd.Timedelta(days=1)).date(), holidays=sorted(HOLIDAYS)))
    lines = [f"Seharusnya bar terakhir: {expected:%d %b %Y}",
             f"Bar saham terakhir (dipakai): {global_last:%d %b %Y} ({missing} hari bursa tertinggal)",
             f"Bar IHSG terakhir: {ihsg_last:%d %b %Y}" if ihsg_last is not None else "Bar IHSG: n/a",
             f"Bar mentah Yahoo sebelum filter volume: {raw_max:%d %b %Y}" if raw_max is not None else "Bar mentah: n/a"]
    if diag.get("raw_tail"):
        lines.append(f"Contoh BBCA mentah: {diag['raw_tail']}")
    if raw_max is not None and raw_max > global_last:
        lines.append("Penyebab: Yahoo mengirim bar terbaru tetapi volumenya kosong/0, sehingga dibuang filter volume.")
        return "problem", "\n".join(lines)
    if ihsg_last is not None and ihsg_last >= expected:
        lines.append("Penyebab: IHSG sudah punya bar terbaru, data saham Yahoo belum -> data saham tertinggal.")
        return "problem", "\n".join(lines)
    if missing > MAX_MISSING_BARS_OK:
        lines.append(f"Penyebab: {missing} hari bursa tertinggal sekaligus - terlalu panjang untuk libur biasa.")
        return "problem", "\n".join(lines)
    lines.append(f"Kemungkinan: libur/cuti bersama yang belum ada di {HOLIDAYS_FILE}, atau Yahoo belum memperbarui.")
    return "holiday_or_lag", "\n".join(lines)


def fetch_close(symbol: str):
    start, end = history_window()
    df = yf.download(symbol, start=start, end=end, interval="1d", auto_adjust=True, progress=False)
    df = _flatten(df)
    s = df["Close"].dropna()
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    s.index = clean_index(s.index)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


# =============================================================================
# SANITASI DATA: aksi korporasi & satuan volume
# =============================================================================
def _snap_split(ratio: float):
    inv = 1.0 / ratio if ratio < 1 else ratio
    f = min(SPLIT_FACTORS, key=lambda x: abs(inv / x - 1))
    if abs(inv / f - 1) <= 0.12:
        return ((1.0 / f) if ratio < 1 else float(f)), True
    return float(ratio), False


def fix_corporate_actions(df: pd.DataFrame):
    """Lonjakan close-to-close di luar [CA_DOWN, CA_UP] dianggap aksi korporasi/data error -> back-adjust.
    CA_DOWN=0,60 supaya ARB nyata (rasio ~0,65) TIDAK dihapus dari data. Return (df_baru|None, events)."""
    c = df["Close"].values
    ratio = np.r_[np.nan, c[1:] / c[:-1]]
    ev = np.where((ratio < CA_DOWN) | (ratio > CA_UP))[0]
    ev = ev[ev > 0]
    if len(ev) == 0:
        return df, []
    if len(ev) > MAX_CA_EVENTS:
        return None, [(df.index[i], float(ratio[i]), np.nan) for i in ev]
    a = np.ones(len(df))
    av = np.ones(len(df))
    for i in ev:
        a[i], snapped = _snap_split(float(ratio[i]))
        if snapped:
            av[i] = a[i]
    rc = np.cumprod(a[::-1])[::-1]
    f = np.r_[rc[1:], 1.0]
    rcv = np.cumprod(av[::-1])[::-1]
    fv = np.r_[rcv[1:], 1.0]
    out = df.copy()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = df[col].values * f
    out["Volume"] = df["Volume"].values / fv
    return out, [(df.index[i], float(ratio[i]), float(a[i])) for i in ev]


def detect_volume_shifts(df: pd.DataFrame):
    """Deteksi kandidat pergeseran satuan volume (x100 / x0,01). Return [(posisi_bar, faktor)].
    Hanya kandidat: penerapan menunggu konfirmasi lintas-saham di sanitize_universe."""
    v = df["Volume"].astype(float)
    before = v.rolling(UNIT_WIN).median().shift(1)
    after = v[::-1].rolling(UNIT_WIN).median()[::-1]
    ratio = (after / before).replace([np.inf, -np.inf], np.nan)
    lo, hi = UNIT_BAND
    flag = ((ratio >= lo) & (ratio <= hi)) | ((ratio <= 1 / lo) & (ratio >= 1 / hi))
    pos = np.where(flag.values)[0]
    if len(pos) == 0:
        return []
    clusters, cur = [], [pos[0]]
    for x in pos[1:]:
        if x - cur[-1] <= 1:
            cur.append(x)
        else:
            clusters.append(cur)
            cur = [x]
    clusters.append(cur)
    va = v.values
    lv = np.log10(va + 1.0)
    events = []
    for cl in clusters:
        mid = cl[len(cl) // 2]
        seg_b, seg_a = lv[max(0, mid - 12):max(1, mid - 5)], lv[mid + 5:mid + 12]
        if len(seg_b) == 0 or len(seg_a) == 0:
            continue
        lb, la = float(np.median(seg_b)), float(np.median(seg_a))
        closer_after = np.abs(lv - la) < np.abs(lv - lb)
        w0, w1 = max(1, mid - 6), min(len(va) - 1, mid + 7)
        errs = [closer_after[w0:c].sum() + (~closer_after[c:w1]).sum() for c in range(w0, w1 + 1)]
        best = w0 + int(np.argmin(errs))
        events.append((best, 100.0 if la > lb else 0.01))
    return events


def apply_volume_shifts(df: pd.DataFrame, events) -> pd.DataFrame:
    g = np.ones(len(df))
    for best, r in events:
        g[:best] *= r
    out = df.copy()
    out["Volume"] = df["Volume"].values * g
    return out


def sanitize_universe(frames: dict):
    """1) koreksi aksi korporasi per saham; 2) deteksi pergeseran satuan volume per saham;
    3) terapkan HANYA yang dikonfirmasi >= UNIT_CONFIRM_MIN saham searah pada tanggal berdekatan."""
    clean, notes_ca, dropped, cand = {}, [], [], {}
    for t, df in frames.items():
        d, ev = fix_corporate_actions(df)
        if d is None:
            dropped.append(t)
            log.warning("%s dibuang: %d lonjakan harga di luar batas wajar (data rusak).", t, len(ev))
            continue
        for dt, r, a in ev:
            log.warning("%s aksi korporasi/data error %s: rasio %.3f -> koreksi x%.4f", t, dt.date(), r, a)
            notes_ca.append(t.replace(".JK", ""))
        clean[t] = d
        cand[t] = detect_volume_shifts(d)

    pts = [(t, clean[t].index[b], r) for t, evs in cand.items() for b, r in evs]
    notes_vol = []
    for t, evs in cand.items():
        keep = []
        for b, r in evs:
            dt = clean[t].index[b]
            n_conf = 1 + len({t2 for t2, d2, r2 in pts      # saham UNIK, bukan jumlah event
                              if t2 != t and (r2 > 1) == (r > 1) and abs((d2 - dt).days) <= UNIT_CONFIRM_DAYS})
            if n_conf >= UNIT_CONFIRM_MIN:
                keep.append((b, r))
                log.warning("%s pergeseran satuan volume %s (x%g) DIKONFIRMASI %d saham -> histori dikoreksi.",
                            t, dt.date(), r, n_conf)
            else:
                log.info("%s pergeseran volume %s (x%g) diabaikan: hanya %d saham (kemungkinan lonjakan nyata).",
                         t, dt.date(), r, n_conf)
        if keep:
            clean[t] = apply_volume_shifts(clean[t], keep)
            notes_vol.append(t.replace(".JK", ""))
    return clean, sorted(set(notes_ca)), sorted(set(notes_vol)), dropped


def normalize_lot_units(frames: dict):
    vals = []
    for t in ANCHORS:
        if t in frames:
            d = frames[t].tail(60)
            vals.append(float((d["Close"] * d["Volume"]).median()))
    if len(vals) < 2:
        log.warning("Anchor satuan volume < 2 saham - pengecekan dilewati.")
        return 1, float("nan")
    med = float(np.median(vals))
    if med < ANCHOR_MIN_VALUE:
        for df in frames.values():
            df["Volume"] = df["Volume"] * LOT_SIZE
        log.warning("Median nilai transaksi anchor Rp %.2e < %.0e -> volume dianggap LOT, dikali %d.",
                    med, ANCHOR_MIN_VALUE, LOT_SIZE)
        return LOT_SIZE, med * LOT_SIZE
    return 1, med


def speculative_filter(frames: dict):
    rows = {}
    for t, df in frames.items():
        ret = df["Close"].pct_change().tail(250)
        rows[t] = {"vol": ret.std() * np.sqrt(245), "jumps": float((ret.abs() >= SPEC_JUMP).sum())}
    s = pd.DataFrame(rows).T
    score = 0.5 * s["vol"].rank(pct=True) + 0.5 * s["jumps"].rank(pct=True)
    drop = score[score > (1.0 - SPEC_EXCLUDE_PCT)].index.tolist()
    return drop, s


# =============================================================================
# MACRO (tanpa look-ahead)
# =============================================================================
def asof_prev(feature: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    left = pd.DataFrame({"date": target_index}).sort_values("date")
    right = feature.dropna().rename("v").reset_index()
    right.columns = ["date", "v"]
    merged = pd.merge_asof(left, right.sort_values("date"), on="date",
                           direction="backward", allow_exact_matches=False)
    return pd.Series(merged["v"].values, index=left["date"].values).reindex(target_index)


def build_macro(ihsg, sp, idr, frames):
    m = pd.DataFrame(index=ihsg.index)
    m["IHSG_Ret5"] = ihsg.pct_change(5)
    m["IHSG_Ret20"] = ihsg.pct_change(20)
    m["IHSG_Ret60"] = ihsg.pct_change(60)
    m["IHSG_vs_MA50"] = ihsg / ihsg.rolling(50).mean() - 1

    big4 = [t for t in BIG4 if t in frames]
    if big4:
        b4 = pd.concat({t: frames[t]["Close"].pct_change(5) for t in big4}, axis=1).mean(axis=1)
        m["Big4_Ret5"] = b4.reindex(m.index)
        m["Cross_Asset_Div"] = m["Big4_Ret5"] - m["IHSG_Ret5"]
    else:
        m["Cross_Asset_Div"] = np.nan

    m["SP500_Ret5"] = asof_prev(sp.pct_change(5), m.index) if sp is not None else np.nan
    m["USDIDR_Ret5"] = asof_prev(idr.pct_change(5), m.index) if idr is not None else np.nan
    return m


# =============================================================================
# LABEL TRIPLE-BARRIER (vektor) & simulasi trade (skalar) - harus konsisten
# =============================================================================
def triple_barrier(o, h, l, c, atr):
    """Entry = OPEN bar t+1. TP = entry + TP_ATR*ATR_t, SL = entry - SL_ATR*ATR_t, horizon HORIZON bar.
    TP & SL di bar yang sama -> SL menang. Gap melewati level -> exit di open.
    Return: entry, outcome (1=TP, -1=SL, 0=timeout, NaN), exit price, hold (bar dari hari sinyal sampai keluar).
    Penolakan entry karena gap (open > close + ENTRY_CHASE_ATR*ATR) diterapkan oleh pemanggil."""
    n = len(c)
    out = np.full(n, np.nan)
    exitp = np.full(n, np.nan)
    entry = np.full(n, np.nan)
    hold = np.full(n, np.nan)
    entry[:-1] = o[1:]
    tp = entry + TP_ATR * atr
    sl = entry - SL_ATR * atr

    valid = np.zeros(n, bool)
    if n - HORIZON > 0:
        valid[: n - HORIZON] = True
    valid &= ~np.isnan(entry) & ~np.isnan(atr) & (atr > 0)
    done = np.zeros(n, bool)

    def sh(x, k):
        r = np.full(n, np.nan)
        if n - k > 0:
            r[: n - k] = x[k:]
        return r

    for k in range(1, HORIZON + 1):
        ok_, hk, lk, ck = sh(o, k), sh(h, k), sh(l, k), sh(c, k)
        active = valid & ~done & ~np.isnan(hk)
        if k > 1:
            g_sl = active & (ok_ <= sl)
            out[g_sl] = -1; exitp[g_sl] = ok_[g_sl]; hold[g_sl] = k; done |= g_sl; active &= ~g_sl
            g_tp = active & (ok_ >= tp)
            out[g_tp] = 1; exitp[g_tp] = ok_[g_tp]; hold[g_tp] = k; done |= g_tp; active &= ~g_tp
        h_sl = active & (lk <= sl)
        out[h_sl] = -1; exitp[h_sl] = sl[h_sl]; hold[h_sl] = k; done |= h_sl; active &= ~h_sl
        h_tp = active & (hk >= tp)
        out[h_tp] = 1; exitp[h_tp] = tp[h_tp]; hold[h_tp] = k; done |= h_tp
        if k == HORIZON:
            to = valid & ~done
            out[to] = 0; exitp[to] = ck[to]; hold[to] = k; done |= to
    return entry, out, exitp, hold


def simulate_trade(entry, atr, o, h, l, c, complete):
    """Versi skalar dari aturan yang sama, dipakai forward-test. Bar ke-0 = hari entry."""
    tp = entry + TP_ATR * atr
    sl = entry - SL_ATR * atr
    for i in range(len(o)):
        if i > 0:
            if o[i] <= sl:
                return "SL", i, float(o[i])
            if o[i] >= tp:
                return "TP", i, float(o[i])
        if l[i] <= sl:
            return "SL", i, float(sl)
        if h[i] >= tp:
            return "TP", i, float(tp)
    if complete:
        return "TIMEOUT", len(o) - 1, float(c[-1])
    return "OPEN", None, None


def r_multiple(entry, exit_px, atr):
    return ((exit_px / entry - 1.0) - COST_ROUNDTRIP) / (SL_ATR * atr / entry)


# =============================================================================
# FITUR & PANEL
# =============================================================================
def build_stock_frame(df: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.index.name = "date"
    c, h, l, o, v = d["Close"], d["High"], d["Low"], d["Open"], d["Volume"]

    ma20, ma50, ma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14, atr5, atr20 = tr.rolling(14).mean(), tr.rolling(5).mean(), tr.rolling(20).mean()
    value = c * v

    d["MA50"], d["MA200"], d["ATR14"] = ma50, ma200, atr14
    d["ValueMA20"] = value.rolling(20).mean()

    d["Dist_MA200"] = c / ma200 - 1
    d["MA50_Slope"] = ma50 / ma50.shift(10) - 1
    d["ATR_Pct"] = atr14 / c
    d["ATR_Compress"] = atr5 / atr20
    bbw = 4 * c.rolling(20).std() / ma20
    d["BB_Width_Rel"] = bbw / bbw.rolling(60).mean()
    d["Dist_High20_ATR"] = (h.rolling(20).max() - c) / atr14
    dr = (h - l) / c
    d["Range_Expansion"] = dr / dr.rolling(5).mean().shift(1)
    d["Value_Ratio"] = value / value.rolling(20).mean().shift(1)
    rng = (h - l).where((h - l) > 0)
    d["CLV"] = (((c - l) - (h - c)) / rng).fillna(0.0)
    d["Ext_MA20_ATR"] = (c - ma20) / atr14

    d = d.join(macro, how="left")
    mcols = list(macro.columns)
    d[mcols] = d[mcols].ffill()
    d["RS20"] = c.pct_change(20) - d["IHSG_Ret20"]
    d["RS60"] = c.pct_change(60) - d["IHSG_Ret60"]

    d["Elig_Stock"] = (c > ma200) & (c >= MIN_PRICE) & (d["ValueMA20"] >= MIN_VALUE_IDR)

    # label - aturan IDENTIK dengan live: open besok > close + 0,5 ATR => tidak ada trade
    entry, out, exitp, hold = triple_barrier(o.values, h.values, l.values, c.values, atr14.values)
    skip = entry > (c.values + ENTRY_CHASE_ATR * atr14.values)
    out = np.where(skip, np.nan, out)
    exitp = np.where(skip, np.nan, exitp)
    hold = np.where(skip, np.nan, hold)
    d["Entry"], d["Outcome"], d["Exit"], d["Hold"] = entry, out, exitp, hold
    d["Skip_Gap"] = skip
    d["R_Net"] = r_multiple(d["Entry"], d["Exit"], d["ATR14"])
    d["Y"] = np.where(np.isnan(out), np.nan, (out == 1).astype(float))
    return d.replace([np.inf, -np.inf], np.nan)


def build_panel(frames: dict, macro: pd.DataFrame) -> pd.DataFrame:
    per = {t: build_stock_frame(df, macro) for t, df in frames.items()}

    rs20 = pd.concat({t: d["RS20"] for t, d in per.items()}, axis=1)
    rs_rank = rs20.rank(axis=1, pct=True)
    above = pd.concat({t: (d["Close"] > d["MA50"]).astype(float).where(d["MA50"].notna())
                       for t, d in per.items()}, axis=1)
    breadth = above.mean(axis=1)
    for t, d in per.items():
        d["RS_Rank"] = rs_rank[t].reindex(d.index)
        d["Breadth50"] = breadth.reindex(d.index)
        d["Regime_OK"] = (d["IHSG_vs_MA50"] >= 0) & (d["Breadth50"] >= BREADTH_MIN)

    panel = pd.concat([d.assign(ticker=t) for t, d in per.items()]).reset_index()
    all_dates = np.sort(panel["date"].unique())
    panel["dpos"] = np.searchsorted(all_dates, panel["date"].values)
    return panel


# =============================================================================
# PEMILIHAN SINYAL - SATU LOGIKA untuk OOF (backtest) dan live
# =============================================================================
class CorrCache:
    """Korelasi return CORR_WIN hari antar saham pada tiap hari (indeks = dpos panel), di-cache."""

    def __init__(self, frames: dict, all_dates):
        self.rets = pd.concat({t: f["Close"].pct_change() for t, f in frames.items()}, axis=1).reindex(all_dates)
        self._c: dict = {}

    def get(self, dp: int) -> pd.DataFrame:
        if dp not in self._c:
            self._c[dp] = self.rets.iloc[max(0, dp - CORR_WIN + 1): dp + 1].corr()
        return self._c[dp]


def _corr_val(corr: pd.DataFrame, a: str, b: str) -> float:
    try:
        v = corr.at[a, b]
    except KeyError:
        return 0.0
    return 0.0 if pd.isna(v) else float(v)


def pick_day(tickers: list, corr, max_n) -> list:
    """tickers urut skor menurun (sudah bebas posisi terbuka). Greedy dengan filter korelasi dan batas jumlah.
    Return indeks posisi (di list) yang dipilih."""
    chosen = []
    for i, t in enumerate(tickers):
        if corr is not None and any(_corr_val(corr, t, tickers[j]) > CORR_MAX for j in chosen):
            continue
        chosen.append(i)
        if max_n and len(chosen) >= max_n:
            break
    return chosen


def select_trades(df: pd.DataFrame, corr_cache=None, max_n=MAX_SIGNALS) -> pd.DataFrame:
    """Simulasi pemilihan harian seperti live: per hari ambil skor tertinggi, buang yang berkorelasi,
    maksimal max_n, dan lewati saham yang posisinya masih berjalan (bebas lagi pada hari keluar sebenarnya).
    df wajib punya: dpos, ticker, p, Hold."""
    if df.empty:
        return df
    d = df.sort_values(["dpos", "p"], ascending=[True, False])
    dpos, tick, hold = d["dpos"].to_numpy(), d["ticker"].to_numpy(), d["Hold"].to_numpy()
    keep, free_at = [], {}
    n, i = len(d), 0
    while i < n:
        j = i
        while j < n and dpos[j] == dpos[i]:
            j += 1
        dp = int(dpos[i])
        ks = [k for k in range(i, j) if free_at.get(tick[k], -1) <= dp]
        if ks:
            corr = corr_cache.get(dp) if (corr_cache is not None and len(ks) > 1) else None
            for s in pick_day([tick[k] for k in ks], corr, max_n):
                k = ks[s]
                keep.append(k)
                free_at[tick[k]] = dp + int(hold[k])
        i = j
    return d.iloc[keep]


# =============================================================================
# MODEL, WALK-FORWARD, KALIBRASI, THRESHOLD
# =============================================================================
def fit_model(X, y):
    m = xgb.XGBClassifier(
        n_estimators=250, max_depth=3, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=40, reg_lambda=5.0, tree_method="hist", eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    m.fit(X, y)
    return m


def trade_stats(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return dict(n=0, tp=np.nan, sl=np.nan, to=np.nan, expR=np.nan, pf=np.nan)
    r = df["R_Net"].values
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return dict(
        n=n, tp=float((df["Outcome"] == 1).mean()), sl=float((df["Outcome"] == -1).mean()),
        to=float((df["Outcome"] == 0).mean()), expR=float(r.mean()),
        pf=float(gains / losses) if losses > 0 else np.inf,
    )


def walk_forward(train_df: pd.DataFrame):
    last = int(train_df["dpos"].max())
    gap = HORIZON + 2
    oof, rows = [], []
    for f in range(WF_FOLDS):
        te_end = last - (WF_FOLDS - 1 - f) * WF_TEST_DAYS
        te_start = te_end - WF_TEST_DAYS + 1
        tr = train_df[train_df["dpos"] <= te_start - gap]
        te = train_df[(train_df["dpos"] >= te_start) & (train_df["dpos"] <= te_end)]
        if len(tr) < MIN_TRAIN_ROWS or len(te) == 0 or tr["Y"].sum() < 50:
            log.warning("Fold %d dilewati (train=%d, test=%d)", f + 1, len(tr), len(te))
            continue
        assert int(tr["dpos"].max()) + HORIZON < te_start, "purge gap tidak cukup (label bocor ke test)"
        m = fit_model(tr[FEATURES], tr["Y"].astype(int))
        p = m.predict_proba(te[FEATURES])[:, 1]
        t2 = te[["date", "dpos", "ticker", "Y", "Outcome", "R_Net", "Hold", "Regime_OK"]].copy()
        t2["p"], t2["fold"] = p, f + 1
        oof.append(t2)
        y = te["Y"].astype(int).values
        auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        top = p >= np.quantile(p, 0.9)
        rows.append(dict(fold=f + 1, n_test=len(te), base=y.mean(), auc=auc,
                         brier=brier_score_loss(y, p), prec_top10=y[top].mean(),
                         lift_top10=y[top].mean() / y.mean() if y.mean() > 0 else np.nan))
    if not oof:
        return None, pd.DataFrame()
    return pd.concat(oof, ignore_index=True), pd.DataFrame(rows)


def select_threshold(oof: pd.DataFrame, corr_cache):
    """Threshold dipilih dari expectancy OOF yang disimulasikan dengan ATURAN LIVE
    (maks MAX_SIGNALS/hari, filter korelasi, kunci posisi)."""
    gate = oof["Regime_OK"].astype(bool) if REGIME_GATE else pd.Series(True, index=oof.index)
    if gate.sum() == 0:
        return None, trade_stats(oof.iloc[0:0])
    base = trade_stats(select_trades(oof[gate], None, max_n=None))       # semua kandidat, hanya kunci posisi
    best, scan = None, []
    for thr in np.unique(np.quantile(oof.loc[gate, "p"], np.linspace(0.50, 0.995, 100))):
        st = trade_stats(select_trades(oof[gate & (oof["p"] >= thr)], corr_cache))
        scan.append((float(thr), st["n"], st["expR"]))
        if st["n"] < MIN_OOF_TRADES or not st["expR"] >= MIN_EXP_R:
            continue
        score = st["expR"] * np.sqrt(st["n"])
        if best is None or score > best["score"]:
            best = dict(st, thr=float(thr), score=float(score))
    base["scan"] = scan                      # diagnosa: seberapa dekat threshold terbaik dengan gerbang
    return best, base


def pick_signals(cands: pd.DataFrame, corr_cache, last_dp: int, open_tickers: set):
    """Return (terkirim, shadow). Memakai pick_day yang sama dengan backtest."""
    c = cands.sort_values("p", ascending=False)
    free = c[~c["ticker"].isin(open_tickers)]
    if free.empty:
        return free, free
    corr = corr_cache.get(last_dp) if len(free) > 1 else None
    sel = pick_day(free["ticker"].tolist(), corr, MAX_SIGNALS)
    sent = free.iloc[sel]
    rest = free[~free["ticker"].isin(sent["ticker"])].head(SHADOW_MAX)
    return sent, rest


# =============================================================================
# TICK SIZE, FORMAT, TELEGRAM
# =============================================================================
def tick_size(p: float) -> int:
    if p < 200: return 1
    if p < 500: return 2
    if p < 2000: return 5
    if p < 5000: return 10
    return 25


def round_tick(p: float, mode: str = "near") -> float:
    t = tick_size(p)
    q = p / t
    if mode == "down":
        return float(np.floor(q + 1e-9) * t)
    if mode == "up":
        return float(np.ceil(q - 1e-9) * t)
    return float(np.round(q) * t)


def idr(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def _plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def send_telegram(text: str, dry_run: bool = False) -> bool:
    if dry_run:
        print("\n" + "=" * 70 + "\n[DRY-RUN] pesan Telegram:\n" + "=" * 70)
        print(_plain(text))
        return True
    token, chat_id = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.warning("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID tidak diset - pesan tidak dikirim.")
        return False
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > 3800:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for ch in chunks:
        try:
            r = requests.post(url, json={"chat_id": chat_id, "text": ch, "parse_mode": "HTML",
                                         "disable_web_page_preview": True}, timeout=20)
            if r.status_code == 400 and "parse" in r.text.lower():
                log.warning("Telegram menolak HTML (%s) - kirim ulang sebagai teks polos.", r.text[:120])
                r = requests.post(url, json={"chat_id": chat_id, "text": _plain(ch),
                                             "disable_web_page_preview": True}, timeout=20)
            if r.status_code != 200:
                log.error("Telegram HTTP %s: %s", r.status_code, r.text[:200])
                ok = False
        except requests.RequestException as e:
            log.error("Telegram error: %s", e)
            ok = False
    return ok


# =============================================================================
# FORWARD-TEST LOG
# =============================================================================
def load_log(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, parse_dates=["signal_date", "entry_date", "exit_date"])
            for c in LOG_COLS:
                if c not in df.columns:
                    df[c] = np.nan
            df["sent"] = df["sent"].fillna(1)           # log lama (V8) = semua terkirim
            df["tag"] = df["tag"].fillna("OK")
            return df[LOG_COLS]
        except Exception as e:                      # noqa: BLE001
            log.error("Gagal membaca %s: %s", path, e)
    return pd.DataFrame(columns=LOG_COLS)


def update_log(lg: pd.DataFrame, frames: dict) -> pd.DataFrame:
    """Evaluasi sinyal yang belum selesai dengan aturan IDENTIK dengan label training (termasuk skip gap)."""
    lg = lg.copy()
    for idx, row in lg[lg["status"].isin(["PENDING", "OPEN"])].iterrows():
        df = frames.get(row["ticker"])
        if df is None:
            continue
        pos = df.index.searchsorted(pd.Timestamp(row["signal_date"]), side="right")
        if pos >= len(df):
            continue
        entry, atr = float(df["Open"].iloc[pos]), float(row["atr"])
        lg.at[idx, "entry_date"] = df.index[pos]
        lg.at[idx, "entry_price"] = entry
        if entry > float(row["close"]) + ENTRY_CHASE_ATR * atr:
            lg.at[idx, "status"] = "SKIPPED"            # gap terlalu tinggi: tidak ada trade
            continue
        seg = df.iloc[pos: pos + HORIZON]
        status, i, px = simulate_trade(entry, atr, seg["Open"].values, seg["High"].values,
                                       seg["Low"].values, seg["Close"].values, complete=(len(seg) == HORIZON))
        lg.at[idx, "tp"] = entry + TP_ATR * atr
        lg.at[idx, "sl"] = entry - SL_ATR * atr
        lg.at[idx, "status"] = status
        if status != "OPEN":
            lg.at[idx, "exit_date"] = seg.index[i]
            lg.at[idx, "exit_price"] = px
            lg.at[idx, "R_net"] = r_multiple(entry, px, atr)
            lg.at[idx, "days_held"] = i + 1
    return lg


def _exp_txt(df: pd.DataFrame) -> str:
    return f"{len(df)} trade, {df['R_net'].astype(float).mean():+.2f}R"


def log_summary(lg: pd.DataFrame) -> str:
    sent = lg[lg["sent"].astype(float) == 1]
    closed = sent[sent["status"].isin(DONE)]
    n_open = int(sent["status"].isin(["PENDING", "OPEN"]).sum())
    n_skip = int((sent["status"] == "SKIPPED").sum())
    shadow = lg[(lg["sent"].astype(float) == 0) & lg["status"].isin(DONE)]
    extra = []
    for tag, label in (("OK", "shadow"), ("RISKOFF", "shadow risk-off"),
                       ("NOVALID", "shadow tanpa validasi"), ("NOVALID_RISKOFF", "shadow tanpa validasi+risk-off")):
        s = shadow[shadow["tag"] == tag]
        if len(s):
            extra.append(f"{label}: {_exp_txt(s)}")
    tail = (" | " + " | ".join(extra)) if extra else ""
    if closed.empty:
        return f"Forward-test: belum ada trade selesai ({n_open} berjalan, {n_skip} dilewati gap){tail}."
    r = closed["R_net"].astype(float)
    g, ls = r[r > 0].sum(), -r[r < 0].sum()
    pf = g / ls if ls > 0 else float("inf")
    return (f"Forward-test: {len(closed)} trade selesai | TP {int((closed.status == 'TP').sum())} / "
            f"SL {int((closed.status == 'SL').sum())} / TO {int((closed.status == 'TIMEOUT').sum())} | "
            f"winrate(TP) {100 * (closed.status == 'TP').mean():.0f}% | expectancy {r.mean():+.2f}R | "
            f"PF {pf:.2f} | {n_open} berjalan, {n_skip} dilewati gap{tail}")


def make_log_row(r, signal_date, sent, tag):
    return dict(signal_date=signal_date, ticker=r["ticker"], prob=round(float(r["p"]), 4), sent=sent,
                tag=tag, close=float(r["Close"]), atr=float(r["ATR14"]), entry_date=pd.NaT,
                entry_price=np.nan, tp=np.nan, sl=np.nan, status="PENDING", exit_date=pd.NaT,
                exit_price=np.nan, R_net=np.nan, days_held=np.nan)


def merge_new(lg: pd.DataFrame, rows: list, dry_run: bool) -> pd.DataFrame:
    if dry_run or not rows:
        return lg
    new = pd.DataFrame(rows, columns=LOG_COLS)
    if len(lg):
        dup = lg.set_index(["ticker", "signal_date"]).index
        new = new[~new.set_index(["ticker", "signal_date"]).index.isin(dup)]
    return pd.concat([lg, new], ignore_index=True) if len(new) else lg


def trade_plan(row) -> dict:
    close, atr = float(row["Close"]), float(row["ATR14"])
    sl_d, tp_d = SL_ATR * atr, TP_ATR * atr
    return dict(close=close, atr=atr, sl_d=sl_d, tp_d=tp_d,
                max_entry=round_tick(close + ENTRY_CHASE_ATR * atr, "down"),
                ref_stop=round_tick(close - sl_d), ref_target=round_tick(close + tp_d),
                rr=tp_d / sl_d, risk_pct=100 * sl_d / close)


# =============================================================================
# MAIN
# =============================================================================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="cetak pesan; jangan kirim Telegram / tulis log")
    ap.add_argument("--log", default=LOG_PATH)
    ap.add_argument("--force", action="store_true", help="abaikan cek 'bursa libur / data belum update'")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    def finish(msg, lg=None, code=0):
        ok = send_telegram(msg, args.dry_run)
        if lg is not None and not args.dry_run:
            lg.to_csv(args.log, index=False)
        return code if (ok or args.dry_run) else 2

    short = lambda xs: html.escape(", ".join(x.replace(".JK", "") for x in xs))

    today = datetime.now(WIB).date()
    if not args.force and not is_trading_day(today):
        log.info("Hari ini (%s) bukan hari bursa (akhir pekan/HOLIDAYS) - tidak ada scan. Pakai --force untuk menimpa.",
                 today)
        return 0

    # ---------------- 1. DATA ----------------
    tickers = [t + ".JK" for t in KOMPAS100]
    log.info("Mengunduh %d saham...", len(tickers))
    expected = expected_trading_day()
    frames, failed = fetch_universe(tickers)
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        gl = max((df.index[-1] for df in frames.values()), default=None)
        if args.force or (gl is not None and gl >= expected):
            break
        log.warning("Data belum segar: bar terakhir %s < diharapkan %s. Tunggu %d detik, coba lagi (%d/%d).",
                    gl.date() if gl is not None else None, expected.date(), RETRY_WAIT_SEC, attempt, RETRY_ATTEMPTS)
        time.sleep(RETRY_WAIT_SEC)
        frames, failed = fetch_universe(tickers)
    n_downloaded = len(frames)
    log.info("Data OK: %d/%d | gagal: %s", len(frames), len(tickers), failed)
    if len(frames) / len(tickers) < MIN_UNIVERSE_OK:
        return finish(f"❌ <b>Scanner V8 GAGAL</b>: data hanya {len(frames)}/{len(tickers)} saham "
                      f"(gagal: {html.escape(', '.join(failed[:30]))}). Ini kegagalan DATA, bukan 'tidak ada sinyal'.",
                      code=1)

    try:
        ihsg = drop_partial_bar(fetch_close("^JKSE"))
    except Exception as e:                                  # noqa: BLE001
        return finish(f"❌ <b>Scanner V8 GAGAL</b>: data IHSG tidak bisa diambil ({html.escape(str(e))}).", code=1)
    sp = idr_s = None
    for name, sym in (("S&P500", "^GSPC"), ("USDIDR", "USDIDR=X")):
        try:
            s = fetch_close(sym)
            if name == "S&P500":
                sp = s
            else:
                idr_s = s
        except Exception as e:                              # noqa: BLE001
            log.warning("Data %s gagal (%s) - fitur terkait diisi NaN.", name, e)

    global_last = max(df.index[-1] for df in frames.values())
    status, why = diagnose_freshness(global_last, expected, ihsg, FETCH_DIAG)
    if status != "fresh" and not args.force:
        run_t = datetime.now(WIB).strftime("%d %b %Y %H:%M")
        if status == "problem":
            return finish(f"❌ <b>Scanner V8: DATA YAHOO TIDAK SEGAR</b> (run {run_t} WIB)\n{html.escape(why)}\n"
                          f"Tidak ada sinyal dikirim. Ini masalah DATA, bukan 'tidak ada sinyal'.", code=1)
        return finish(f"ℹ️ <b>Scanner V8</b>: data belum diperbarui / kemungkinan bursa libur (run {run_t} WIB)\n"
                      f"{html.escape(why)}\nTidak ada sinyal dikirim.")
    stale = [t for t, df in frames.items() if df.index[-1] < global_last]
    if stale:
        log.warning("Bar terakhir tertinggal (suspensi/delisting?): %s", stale)

    frames, ca_names, vol_names, bad = sanitize_universe(frames)
    unit_mult, anchor_val = normalize_lot_units(frames)
    data_notes = []
    if ca_names:
        data_notes.append(f"Koreksi aksi korporasi/data: {html.escape(', '.join(ca_names))}")
    if vol_names:
        data_notes.append(f"Koreksi satuan volume (terkonfirmasi lintas-saham): {html.escape(', '.join(vol_names))}")
    if bad:
        data_notes.append(f"Dibuang (data rusak): {html.escape(', '.join(b.replace('.JK', '') for b in bad))}")
    if unit_mult > 1:
        data_notes.append(f"⚠️ Volume Yahoo terdeteksi dalam LOT, dikali {unit_mult} otomatis")

    frames_all = dict(frames)               # untuk evaluasi log: sinyal lama tetap dievaluasi walau saham tersaring
    dropped, _ = speculative_filter(frames)
    for t in dropped:
        frames.pop(t, None)
    log.info("Filter perilaku spekulatif: %d dibuang -> %s", len(dropped), dropped)

    # ---------------- 2-4. FITUR, LABEL, PANEL ----------------
    macro = build_macro(ihsg, sp, idr_s, frames)
    panel = build_panel(frames, macro)
    last_date = panel["date"].max()
    corr_cache = CorrCache(frames, np.sort(panel["date"].unique()))

    labeled = panel[panel["Elig_Stock"] & panel["Y"].notna()].dropna(subset=REQUIRED)
    log.info("Panel: %d baris | training eligible: %d | base rate TP: %.1f%%",
             len(panel), len(labeled), 100 * labeled["Y"].mean() if len(labeled) else float("nan"))

    # ---------------- 2. VALIDASI WALK-FORWARD ----------------
    oof, wf = (walk_forward(labeled) if len(labeled) else (None, pd.DataFrame()))
    best = base = None
    if oof is not None:
        log.info("\n%s", wf.round(3).to_string(index=False))
        best, base = select_threshold(oof, corr_cache)

    lg = update_log(load_log(args.log), frames_all)
    header = [f"📊 <b>KOMPAS100 Swing Scanner V8.1</b> — data s/d {last_date:%d %b %Y}",
              f"Unduh Yahoo: {n_downloaded}/{len(tickers)} berhasil"
              + (f" | GAGAL: {short(failed)}" if failed else " | gagal: tidak ada")
              + (f" | bar tertinggal: {short(stale)}" if stale else "")]
    excluded = []
    if dropped:
        excluded.append(f"{len(dropped)} filter anti-spekulatif ({short(dropped)})")
    if bad:
        excluded.append(f"{len(bad)} data rusak ({short(bad)})")
    header.append(f"Dianalisis: {len(frames)} saham"
                  + (f" | disisihkan: {'; '.join(excluded)}" if excluded else ""))

    live_all = panel[panel["date"] == last_date]
    n_liq = int((live_all["ValueMA20"] >= MIN_VALUE_IDR).sum())
    header.append(f"Likuiditas: {n_liq}/{len(live_all)} saham lolos filter nilai transaksi"
                  + (f" | median anchor Rp {anchor_val / 1e9:,.0f} M/hari" if np.isfinite(anchor_val) else ""))
    n_elig = int(live_all["Elig_Stock"].sum())
    header.append(f"Kandidat eligible hari ini: {n_elig}/{len(live_all)} saham "
                  f"(harga > MA200, harga ≥ Rp {MIN_PRICE}, nilai transaksi ≥ Rp {MIN_VALUE_IDR / 1e9:.0f} M)")
    if n_liq < MIN_LIQUID_WARN:
        header.append(f"⚠️ Hanya {n_liq} saham lolos filter likuiditas (&lt; {MIN_LIQUID_WARN}) - "
                      f"cek satuan volume / data Yahoo.")
    header += data_notes
    live = live_all.dropna(subset=REQUIRED)
    regime_ok = bool(live["Regime_OK"].iloc[0]) if len(live) else False
    header.append((f"Regime: IHSG vs MA50 {100 * float(live['IHSG_vs_MA50'].iloc[0]):+.1f}% | "
                   f"breadth>MA50 {100 * float(live['Breadth50'].iloc[0]):.0f}% → "
                   f"{'OK' if regime_ok else 'RISK-OFF'}") if len(live) else "Regime: n/a")

    # ---------------- gerbang validasi model ----------------
    if best is None:
        why = "walk-forward tidak bisa dijalankan (data kurang)" if oof is None else (
            f"tidak ada threshold dengan expectancy ≥ {MIN_EXP_R:+.2f}R & ≥ {MIN_OOF_TRADES} trade "
            f"(aturan live: maks {MAX_SIGNALS}/hari, korelasi, kunci posisi; "
            f"baseline semua kandidat: {base['expR']:+.2f}R, n={base['n']})")
        diag, rows = [], []
        if oof is not None and base is not None and base["n"] > 0:
            diag.append(f"Baseline: TP {100 * base['tp']:.0f}% / SL {100 * base['sl']:.0f}% / TO {100 * base['to']:.0f}%")
            scan = [x for x in base.get("scan", []) if np.isfinite(x[2])]
            near = sorted([x for x in scan if x[1] >= 30], key=lambda x: -x[2])[:3]
            diag.append("Threshold terdekat (n ≥ 30): " + "; ".join(
                f"thr {t:.3f}: {n} trade, {e:+.2f}R" for t, n, e in near) if near
                else "Tidak ada threshold dengan ≥ 30 trade yang bisa dievaluasi.")
        # Validasi gagal tetap tidak boleh menghentikan pengumpulan bukti: catat kandidat sebagai SHADOW saja.
        if oof is not None and len(live):
            g = oof["Regime_OK"].astype(bool) if REGIME_GATE else pd.Series(True, index=oof.index)
            if g.sum() > 0:
                fb_thr = float(np.quantile(oof.loc[g, "p"], FALLBACK_Q))
                mdl = fit_model(labeled[FEATURES], labeled["Y"].astype(int))
                el = live[live["Elig_Stock"]].copy()
                el["p"] = mdl.predict_proba(el[FEATURES])[:, 1] if len(el) else []
                cd = el[el["p"] >= fb_thr]
                open_nv = set(lg.loc[lg["status"].isin(["PENDING", "OPEN"]), "ticker"])
                roff = REGIME_GATE and not regime_ok
                if roff:
                    pk = cd[~cd["ticker"].isin(open_nv)].sort_values("p", ascending=False).head(SHADOW_MAX)
                else:
                    s1, s2 = pick_signals(cd, corr_cache, int(live_all["dpos"].iloc[0]), open_nv)
                    pk = pd.concat([s1, s2])
                tg = "NOVALID_RISKOFF" if roff else "NOVALID"
                rows = [make_log_row(r, last_date, 0, tg) for _, r in pk.iterrows()]
                diag.append(f"Shadow tanpa validasi (thr fallback = persentil {int(100 * FALLBACK_Q)} OOF, "
                            f"{fb_thr:.3f}): {len(rows)} kandidat dicatat, TIDAK dikirim.")
        return finish("\n".join(header + ["", f"ℹ️ <b>Tidak ada sinyal.</b> Model belum lolos validasi: "
                                              f"{html.escape(why)}."] + [html.escape(x) for x in diag]
                                 + ["Ini hasil validasi, bukan error data.", "", log_summary(lg)]),
                      merge_new(lg, rows, args.dry_run))

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof["p"], oof["Y"].astype(int))
    val = [f"Validasi OOF (thr={best['thr']:.3f}): {best['n']} trade | TP {100 * best['tp']:.0f}% / "
           f"SL {100 * best['sl']:.0f}% / TO {100 * best['to']:.0f}% | expectancy {best['expR']:+.2f}R | PF {best['pf']:.2f}",
           f"OOF disimulasikan dengan aturan live (maks {MAX_SIGNALS}/hari, korelasi ≤ {CORR_MAX}, kunci posisi, "
           f"skip gap > {ENTRY_CHASE_ATR} ATR)",
           f"Baseline semua kandidat: expectancy {base['expR']:+.2f}R (n={base['n']})"]

    # ---------------- model final & kandidat live ----------------
    model = fit_model(labeled[FEATURES], labeled["Y"].astype(int))      # baris live TIDAK ikut dilatih
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    log.info("Feature importance:\n%s", imp.round(3).to_string())

    elig = live[live["Elig_Stock"]].copy()
    elig["p"] = model.predict_proba(elig[FEATURES])[:, 1] if len(elig) else []
    cands = elig[elig["p"] >= best["thr"]]
    open_t = set(lg.loc[lg["status"].isin(["PENDING", "OPEN"]), "ticker"])
    last_dp = int(live_all["dpos"].iloc[0])
    risk_off = REGIME_GATE and not regime_ok
    if risk_off:
        free = cands[~cands["ticker"].isin(open_t)].sort_values("p", ascending=False)
        sig, rest = free.iloc[0:0], free.head(SHADOW_MAX)
    else:
        sig, rest = pick_signals(cands, corr_cache, last_dp, open_t)
    log.info("Eligible: %d | lolos threshold: %d | terkirim: %d | shadow: %d",
             len(elig), len(cands), len(sig), len(rest))

    # ---------------- catat log (terkirim + shadow) ----------------
    tag = "RISKOFF" if risk_off else "OK"

    def log_row(r, sent):
        return dict(signal_date=last_date, ticker=r["ticker"], prob=round(float(r["p"]), 4), sent=sent,
                    tag=tag, close=float(r["Close"]), atr=float(r["ATR14"]), entry_date=pd.NaT,
                    entry_price=np.nan, tp=np.nan, sl=np.nan, status="PENDING", exit_date=pd.NaT,
                    exit_price=np.nan, R_net=np.nan, days_held=np.nan)

    new_rows = [log_row(r, 0) for _, r in rest.iterrows()] + [log_row(r, 1) for _, r in sig.iterrows()]

    def merged_log():
        if args.dry_run or not new_rows:
            return lg
        new = pd.DataFrame(new_rows, columns=LOG_COLS)
        if len(lg):
            dup = lg.set_index(["ticker", "signal_date"]).index
            new = new[~new.set_index(["ticker", "signal_date"]).index.isin(dup)]
        return pd.concat([lg, new], ignore_index=True) if len(new) else lg

    shadow_note = f" ({len(rest)} kandidat dicatat sebagai shadow, tidak dikirim)" if len(rest) else ""

    if risk_off:
        return finish("\n".join(header + val + ["", f"⛔ <b>Regime RISK-OFF</b> — tidak ada sinyal beli hari ini."
                                                    f"{shadow_note}", "", log_summary(lg)]), merged_log())

    if sig.empty:
        msg = "\n".join(header + val + ["", f"ℹ️ <b>Tidak ada sinyal hari ini</b> ({len(elig)} saham eligible, "
                                          f"{len(cands)} lolos threshold sebelum filter posisi/korelasi).{shadow_note}",
                                        "", log_summary(lg)])
        return finish(msg, merged_log())

    lines = header + val + ["", f"🚨 <b>{len(sig)} sinyal</b> (beli di OPEN besok; time stop {HORIZON} hari bursa)"]
    for _, r in sig.iterrows():
        tp_ = trade_plan(r)
        pc = float(iso.predict([r["p"]])[0])
        lines += [
            "", f"🔹 <b>{html.escape(r['ticker'].replace('.JK', ''))}</b>  | skor {r['p']:.2f} (kalibrasi OOF ≈ {100 * pc:.0f}% TP)",
            f"   Close: <code>Rp {idr(tp_['close'])}</code>  | batas entry: <code>≤ Rp {idr(tp_['max_entry'])}</code> "
            f"(open lebih tinggi → SKIP)",
            f"   Setelah entry: stop = entry − <code>Rp {idr(tp_['sl_d'])}</code> (≈{tp_['risk_pct']:.1f}%) | "
            f"target = entry + <code>Rp {idr(tp_['tp_d'])}</code>",
            f"   Acuan jika entry = close: stop <code>Rp {idr(tp_['ref_stop'])}</code> / "
            f"target <code>Rp {idr(tp_['ref_target'])}</code> | RR {tp_['rr']:.1f}:1 | "
            f"ATR {100 * tp_['atr'] / tp_['close']:.1f}% | RS-rank {100 * float(r['RS_Rank']):.0f}%",
        ]
    lines += ["", "Aturan (sama dengan backtest): hitung stop/target dari harga entry AKTUAL; jangan beli jika open "
                  f"di atas batas entry; keluar di close hari ke-{HORIZON} jika belum kena TP/SL. "
                  "Tidak ada geser stop (aturan itu belum pernah diuji).",
              "", log_summary(lg)]
    return finish("\n".join(lines), merged_log())


if __name__ == "__main__":
    sys.exit(main())
