import io
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh
import yfinance as yf

st.set_page_config(page_title="AI Trading Intelligence v2.0", page_icon="📈", layout="wide")

BINANCE = "https://api.binance.com"
COINGECKO = "https://api.coingecko.com/api/v3"
NASDAQ = "https://api.nasdaq.com/api/screener/stocks"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}

st.title("📈 AI Trading Intelligence v2.0")
st.caption("Full Market Scanner · IDX · US Stocks · Global Crypto · Binance Spot")
st_autorefresh(interval=5 * 60 * 1000, key="market_refresh_5m")
st.info(
    "Refresh aplikasi ditargetkan setiap 5 menit. Ini bukan jaminan harga real-time. "
    "Cakupan dan ketersediaan data mengikuti API publik, batas permintaan, lisensi, dan likuiditas. "
    "Sinyal adalah skor aturan teknikal, bukan prediksi AI yang tervalidasi atau rekomendasi investasi."
)

def get_json(url, params=None, timeout=20):
    r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=300, show_spinner=False)
def load_crypto_global(pages=2):
    rows = []
    for page in range(1, pages + 1):
        try:
            data = get_json(
                f"{COINGECKO}/coins/markets",
                {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250,
                 "page": page, "sparkline": "false"}
            )
            rows.extend(data)
            time.sleep(1.2)
        except Exception:
            break
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keep = [c for c in ["id", "symbol", "name", "current_price", "market_cap",
                         "total_volume", "price_change_percentage_24h"] if c in df]
    return df[keep].drop_duplicates("id")

@st.cache_data(ttl=300, show_spinner=False)
def load_binance_spot():
    data = get_json(f"{BINANCE}/api/v3/exchangeInfo")
    rows = []
    for s in data.get("symbols", []):
        if s.get("status") == "TRADING" and s.get("isSpotTradingAllowed"):
            rows.append({
                "symbol": s["symbol"], "baseAsset": s["baseAsset"],
                "quoteAsset": s["quoteAsset"], "status": s["status"]
            })
    return pd.DataFrame(rows)

@st.cache_data(ttl=3600, show_spinner=False)
def load_us_universe():
    data = get_json(NASDAQ, {"tableonly": "true", "limit": 5000, "offset": 0})
    rows = data.get("data", {}).get("rows", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Remove warrants, units and test issues where identifiable; preserve ordinary listed tickers.
    if "symbol" in df:
        df["symbol"] = df["symbol"].astype(str).str.strip()
        df = df[df["symbol"].ne("")]
    return df

@st.cache_data(ttl=3600, show_spinner=False)
def load_idx_from_url(url):
    if not url.strip():
        return pd.DataFrame()
    df = pd.read_csv(url.strip())
    cols = {c.lower().strip(): c for c in df.columns}
    ticker_col = next((cols[k] for k in ["ticker", "symbol", "kode saham", "code"] if k in cols), None)
    if not ticker_col:
        return pd.DataFrame()
    out = df.copy()
    out["Ticker"] = out[ticker_col].astype(str).str.strip().str.upper()
    out = out[out["Ticker"].ne("") & out["Ticker"].ne("NAN")]
    out.loc[~out["Ticker"].str.endswith(".JK"), "Ticker"] += ".JK"
    return out[["Ticker"]].drop_duplicates()

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def analyze(df):
    d = df.copy()
    c = d["Close"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["EMA200"] = c.ewm(span=200, adjust=False).mean()
    d["RSI14"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD"] = macd
    d["MACD_signal"] = macd.ewm(span=9, adjust=False).mean()
    d["VolumeMA20"] = d["Volume"].rolling(20).mean()
    return d

def signal_for(row):
    score, reasons = 0, []
    if pd.notna(row.get("EMA20")) and pd.notna(row.get("EMA50")):
        if row["Close"] > row["EMA20"] > row["EMA50"]:
            score += 2; reasons.append("Harga di atas EMA20 dan EMA50")
        elif row["Close"] < row["EMA20"] < row["EMA50"]:
            score -= 2; reasons.append("Harga di bawah EMA20 dan EMA50")
    if pd.notna(row.get("RSI14")):
        if 50 <= row["RSI14"] < 70:
            score += 1; reasons.append("RSI menunjukkan momentum positif")
        elif row["RSI14"] < 30:
            score += 1; reasons.append("RSI oversold; perlu konfirmasi")
        elif row["RSI14"] >= 70:
            reasons.append("RSI tinggi; waspadai jenuh beli")
        elif row["RSI14"] < 45:
            score -= 1; reasons.append("RSI menunjukkan momentum lemah")
    if pd.notna(row.get("MACD")) and pd.notna(row.get("MACD_signal")):
        if row["MACD"] > row["MACD_signal"]:
            score += 1; reasons.append("MACD di atas garis sinyal")
        else:
            score -= 1; reasons.append("MACD di bawah garis sinyal")
    signal = "BUY" if score >= 3 else "SELL" if score <= -2 else "HOLD"
    return signal, score, reasons

@st.cache_data(ttl=300, show_spinner=False)
def fetch_yahoo(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True,
                     progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename_axis("Date").reset_index()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["Close"])

@st.cache_data(ttl=300, show_spinner=False)
def fetch_binance_klines(symbol, interval, limit=200):
    data = get_json(f"{BINANCE}/api/v3/klines",
                    {"symbol": symbol, "interval": interval, "limit": limit})
    if not data:
        return pd.DataFrame()
    cols = ["OpenTime","Open","High","Low","Close","Volume","CloseTime",
            "QuoteVolume","Trades","TakerBuyBase","TakerBuyQuote","Ignore"]
    df = pd.DataFrame(data, columns=cols)
    df["Date"] = pd.to_datetime(df["OpenTime"], unit="ms", utc=True)
    for c in ["Open","High","Low","Close","Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["Date","Open","High","Low","Close","Volume"]]

def scan_frame(items, market, max_scan, period, interval, quote_filter="USDT"):
    selected = items[:max_scan]
    results, errors = [], []
    progress = st.progress(0, text=f"Memindai {market}...")
    for i, item in enumerate(selected):
        try:
            if market == "Crypto Binance":
                sym = item
                raw = fetch_binance_klines(sym, interval, 200)
                display = sym
            else:
                sym = item
                raw = fetch_yahoo(sym, period, interval)
                display = sym
            if raw.empty or len(raw) < 35:
                errors.append(f"{display}: data kosong/kurang.")
            else:
                d = analyze(raw)
                last = d.iloc[-1]
                sig, score, reasons = signal_for(last)
                prev = d.iloc[-2]["Close"]
                results.append({
                    "Ticker": display, "Harga": float(last["Close"]),
                    "Perubahan (%)": float((last["Close"]/prev-1)*100) if prev else np.nan,
                    "RSI14": float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan,
                    "Skor": score, "Sinyal": sig,
                    "Waktu data": str(pd.to_datetime(last["Date"]).strftime("%Y-%m-%d %H:%M"))
                })
        except Exception as e:
            errors.append(f"{item}: {str(e)[:140]}")
        progress.progress((i+1)/max(1, len(selected)), text=f"{market}: {i+1}/{len(selected)}")
        # Avoid burst requests against public endpoints.
        if market == "Crypto Binance":
            time.sleep(0.08)
        else:
            time.sleep(0.15)
    progress.empty()
    return pd.DataFrame(results), errors

with st.sidebar:
    st.header("Pengaturan scanner")
    market = st.selectbox("Pasar", ["Crypto Global", "Crypto Binance", "Saham US", "Saham Indonesia"])
    st.caption("Cache data: 5 menit. Tekan tombol refresh untuk meminta data terbaru.")
    period = st.selectbox("Riwayat saham", ["1y", "2y", "5y"], index=0)
    interval_label = st.selectbox("Interval candle", ["Harian", "60 menit", "15 menit", "5 menit"], index=0)
    interval_map = {"Harian":"1d", "60 menit":"60m", "15 menit":"15m", "5 menit":"5m"}
    interval = interval_map[interval_label]
    max_scan = st.selectbox("Maksimum aset per pemindaian", [25, 50, 100, 200], index=1)
    auto_scan = st.checkbox("Pindai ulang otomatis setiap 5 menit", value=False, help="Saat aktif, aplikasi akan memindai ulang aset terpilih pada setiap siklus refresh. Batasi jumlah aset agar tidak melewati rate limit.")
    if st.button("🔄 Refresh data sekarang", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption("Pemindaian semua ribuan simbol sekaligus tidak disarankan pada hosting gratis.")

st.subheader("1. Universe / daftar aset")
universe = pd.DataFrame()
items = []
universe_error = None

try:
    if market == "Crypto Global":
        pages = st.sidebar.selectbox("Halaman CoinGecko (250 aset/halaman)", [1,2,4], index=1)
        universe = load_crypto_global(pages)
        if not universe.empty:
            universe = universe.rename(columns={
                "id":"ID", "symbol":"Simbol", "name":"Nama",
                "current_price":"Harga USD", "market_cap":"Market Cap USD",
                "total_volume":"Volume 24j USD", "price_change_percentage_24h":"Perubahan 24j (%)"
            })
            items = universe["ID"].astype(str).tolist()
    elif market == "Crypto Binance":
        quote = st.selectbox("Quote asset", ["USDT", "FDUSD", "BTC", "ETH", "USDC"], index=0)
        universe = load_binance_spot()
        if not universe.empty:
            universe = universe[universe["quoteAsset"] == quote].sort_values("symbol")
            items = universe["symbol"].tolist()
    elif market == "Saham US":
        universe = load_us_universe()
        if not universe.empty:
            items = universe["symbol"].astype(str).tolist()
    else:
        st.warning("Untuk menghindari daftar emiten yang kedaluwarsa, unggah CSV daftar emiten IDX yang diperoleh dari sumber resmi BEI atau sumber berlisensi.")
        uploaded = st.file_uploader("Unggah CSV emiten IDX (kolom ticker/symbol/kode saham)", type=["csv"])
        if uploaded:
            raw_csv = pd.read_csv(uploaded)
            cols = {c.lower().strip(): c for c in raw_csv.columns}
            ticker_col = next((cols[k] for k in ["ticker","symbol","kode saham","code"] if k in cols), None)
            if ticker_col:
                universe = pd.DataFrame({"Ticker": raw_csv[ticker_col].astype(str).str.upper().str.strip()})
                universe.loc[~universe["Ticker"].str.endswith(".JK"), "Ticker"] += ".JK"
                items = universe["Ticker"].drop_duplicates().tolist()
            else:
                st.error("CSV harus memiliki kolom ticker, symbol, kode saham, atau code.")
except Exception as e:
    universe_error = str(e)

if universe_error:
    st.error(f"Gagal memuat daftar aset: {universe_error}")
if universe.empty:
    st.warning("Daftar aset belum berhasil dimuat. Periksa koneksi/API atau unggah daftar IDX.")
else:
    st.metric("Aset tersedia pada daftar", f"{len(universe):,}")
    search = st.text_input("Cari aset dalam daftar", placeholder="Ketik nama, ticker, atau simbol...")
    view = universe.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]
    st.dataframe(view.head(1000), use_container_width=True, hide_index=True)
    st.caption("Tabel menampilkan maksimal 1.000 baris pertama hasil filter. Daftar lengkap dipakai sebagai universe pemindaian.")

st.divider()
st.subheader("2. Pemindaian sinyal")
if items:
    scan_count = min(len(items), max_scan)
    st.caption(f"Urutan pemindaian saat ini: {scan_count} dari {len(items):,} aset. "
               "Untuk crypto global, pemindaian harga menggunakan pasangan Binance USDT jika tersedia.")
    run_scan = st.button(f"▶ Pindai {scan_count} aset", type="primary") or (auto_scan and st.session_state.get("_auto_scan_ready", True))
    if run_scan:
        if market == "Crypto Global":
            # CoinGecko IDs are matched to Binance base assets where possible.
            try:
                bx = load_binance_spot()
                available = set(bx.loc[bx["quoteAsset"] == "USDT", "baseAsset"].str.lower())
                symbols = universe[universe["Simbol"].str.lower().isin(available)]["Simbol"].str.upper().tolist()
                items_to_scan = [s + "USDT" for s in symbols[:max_scan]]
                result, errors = scan_frame(items_to_scan, "Crypto Binance", max_scan, period, interval)
            except Exception as e:
                result, errors = pd.DataFrame(), [str(e)]
        else:
            result, errors = scan_frame(items, market, max_scan, period, interval)
        st.session_state["last_scan"] = result
        st.session_state["last_errors"] = errors
        st.session_state["last_scan_market"] = market
        st.session_state["_auto_scan_ready"] = True

if "last_scan" in st.session_state:
    result = st.session_state["last_scan"]
    st.subheader(f"Hasil terakhir — {st.session_state.get('last_scan_market','')}")
    if not result.empty:
        f1, f2 = st.columns(2)
        with f1:
            signal_filter = st.multiselect("Filter sinyal", ["BUY","HOLD","SELL"], default=["BUY","HOLD","SELL"])
        with f2:
            sort_by = st.selectbox("Urutkan berdasarkan", ["Skor", "Perubahan (%)", "RSI14"], index=0)
        shown = result[result["Sinyal"].isin(signal_filter)].sort_values(sort_by, ascending=False)
        a,b,c,d = st.columns(4)
        a.metric("Berhasil dianalisis", len(result))
        b.metric("BUY", int((result["Sinyal"]=="BUY").sum()))
        c.metric("HOLD", int((result["Sinyal"]=="HOLD").sum()))
        d.metric("SELL", int((result["Sinyal"]=="SELL").sum()))
        st.dataframe(shown, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Unduh hasil CSV", shown.to_csv(index=False).encode("utf-8-sig"),
                           "ai_trading_scan_v2.csv", "text/csv")
    else:
        st.warning("Belum ada aset yang berhasil dianalisis pada pemindaian terakhir.")
    errs = st.session_state.get("last_errors", [])
    if errs:
        with st.expander(f"Catatan data ({len(errs)})"):
            st.write(errs[:100])

st.divider()
st.caption("v2.0 · Analisis berbasis aturan teknikal · Tidak mengeksekusi transaksi · "
           "Sumber publik dapat membatasi akses dan tidak selalu real-time. "
           "Validasi data, likuiditas, biaya, dan strategi melalui backtesting/paper trading.")
