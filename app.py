import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone

st.set_page_config(page_title="AI Trading Intelligence", page_icon="📈", layout="wide")

PRESETS = {
    "Saham Indonesia": ["BBCA.JK", "BBRI.JK", "BMRI.JK", "TLKM.JK", "ASII.JK"],
    "Saham US": ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"],
    "Crypto": ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD"],
}

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

@st.cache_data(ttl=900, show_spinner=False)
def get_data(symbol, period):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False)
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
    df = df.dropna(subset=["Close"]).copy()
    return df

def analyze(df):
    d = df.copy()
    close = d["Close"]
    d["EMA20"] = close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = close.ewm(span=200, adjust=False).mean()
    d["RSI14"] = rsi(close)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["BB_mid"] = close.rolling(20).mean()
    d["BB_std"] = close.rolling(20).std()
    d["BB_upper"] = d["BB_mid"] + 2*d["BB_std"]
    d["BB_lower"] = d["BB_mid"] - 2*d["BB_std"]
    prev_close = close.shift(1)
    tr = pd.concat([
        d["High"] - d["Low"],
        (d["High"] - prev_close).abs(),
        (d["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    d["ATR14"] = tr.rolling(14).mean()
    d["VolumeMA20"] = d["Volume"].rolling(20).mean()
    return d

def make_signal(row):
    score, reasons = 0, []
    if pd.notna(row.get("EMA20")) and pd.notna(row.get("EMA50")):
        if row["Close"] > row["EMA20"] > row["EMA50"]:
            score += 2; reasons.append("Harga di atas EMA20 dan EMA50")
        elif row["Close"] < row["EMA20"] < row["EMA50"]:
            score -= 2; reasons.append("Harga di bawah EMA20 dan EMA50")
        else:
            reasons.append("Tren EMA belum searah")
    if pd.notna(row.get("RSI14")):
        if 50 <= row["RSI14"] < 70:
            score += 1; reasons.append("RSI menunjukkan momentum positif")
        elif row["RSI14"] >= 70:
            reasons.append("RSI tinggi; risiko kondisi jenuh beli")
        elif row["RSI14"] < 30:
            score += 1; reasons.append("RSI rendah; potensi pantulan perlu konfirmasi")
        elif row["RSI14"] < 45:
            score -= 1; reasons.append("RSI menunjukkan momentum lemah")
    if pd.notna(row.get("MACD")) and pd.notna(row.get("MACD_signal")):
        if row["MACD"] > row["MACD_signal"]:
            score += 1; reasons.append("MACD di atas garis sinyal")
        else:
            score -= 1; reasons.append("MACD di bawah garis sinyal")
    if pd.notna(row.get("VolumeMA20")) and row["VolumeMA20"] > 0:
        if row["Volume"] > row["VolumeMA20"]:
            reasons.append("Volume di atas rata-rata 20 hari")
    signal = "BUY" if score >= 3 else ("SELL" if score <= -2 else "HOLD")
    return signal, score, reasons

st.title("📈 AI Trading Intelligence")
st.caption("MVP v1.0 · Multi-market market scanner · Analisis teknikal berbasis aturan")
st.warning("Versi ini adalah alat riset dan edukasi, bukan model AI prediktif yang telah tervalidasi dan bukan rekomendasi investasi. Data bergantung pada ketersediaan penyedia pihak ketiga dan dapat tertunda/tidak lengkap.")

with st.sidebar:
    st.header("Pengaturan")
    market = st.selectbox("Pilih pasar", list(PRESETS.keys()))
    default_symbols = ", ".join(PRESETS[market])
    symbols_text = st.text_area("Daftar ticker (pisahkan dengan koma)", default_symbols, height=110)
    period = st.selectbox("Riwayat data", ["6mo", "1y", "2y", "5y"], index=1)
    st.caption("Contoh ticker IDX: BBCA.JK · US: AAPL · Crypto: BTC-USD")
    refresh = st.button("🔄 Ambil ulang data", use_container_width=True)
    if refresh:
        st.cache_data.clear()
        st.rerun()

symbols = [x.strip().upper() for x in symbols_text.replace("\n", ",").split(",") if x.strip()]
if not symbols:
    st.info("Masukkan minimal satu ticker pada panel pengaturan.")
    st.stop()

rows, detail_data, errors = [], {}, []
progress = st.progress(0, text="Mengambil data pasar...")
for i, symbol in enumerate(symbols):
    try:
        raw = get_data(symbol, period)
        if raw.empty or len(raw) < 30:
            errors.append(f"{symbol}: data kosong atau kurang dari 30 baris.")
        else:
            analyzed = analyze(raw)
            last = analyzed.iloc[-1]
            signal, score, reasons = make_signal(last)
            prev = analyzed.iloc[-2]["Close"]
            change = (last["Close"] / prev - 1) * 100 if prev else np.nan
            rows.append({
                "Ticker": symbol,
                "Harga terakhir": float(last["Close"]),
                "Perubahan harian (%)": float(change),
                "RSI14": float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan,
                "Skor aturan": score,
                "Sinyal": signal,
                "Tanggal data": str(pd.to_datetime(last["Date"]).date())
            })
            detail_data[symbol] = (analyzed, signal, score, reasons)
    except Exception as e:
        errors.append(f"{symbol}: {str(e)[:180]}")
    progress.progress((i+1)/len(symbols), text=f"Memproses {symbol}...")
progress.empty()

if rows:
    result = pd.DataFrame(rows)
    st.subheader(f"Market scanner — {market}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Aset berhasil", len(result))
    c2.metric("BUY", int((result["Sinyal"] == "BUY").sum()))
    c3.metric("HOLD", int((result["Sinyal"] == "HOLD").sum()))
    c4.metric("SELL", int((result["Sinyal"] == "SELL").sum()))
    st.dataframe(
        result.style.format({
            "Harga terakhir": "{:,.4f}",
            "Perubahan harian (%)": "{:+.2f}%",
            "RSI14": "{:.1f}"
        }),
        use_container_width=True,
        hide_index=True
    )
    csv = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Download hasil scanner (CSV)", csv, "trading_scan.csv", "text/csv")
    st.divider()
    st.subheader("Detail analisis aset")
    selected = st.selectbox("Pilih ticker untuk melihat detail", list(detail_data.keys()))
    d, signal, score, reasons = detail_data[selected]
    last = d.iloc[-1]
    a, b, c, e = st.columns(4)
    a.metric("Harga terakhir", f"{last['Close']:,.4f}")
    b.metric("Perubahan harian", f"{(last['Close']/d.iloc[-2]['Close']-1)*100:+.2f}%")
    c.metric("RSI 14", f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "N/A")
    e.metric("Skor aturan", f"{score:+d}")
    st.markdown(f"### Sinyal: **{signal}**")
    st.caption("Sinyal berasal dari aturan indikator sederhana; bukan probabilitas prediksi.")
    chart = d.set_index("Date")[["Close", "EMA20", "EMA50", "EMA200"]].tail(180)
    st.line_chart(chart, use_container_width=True)
    with st.expander("Alasan sinyal dan indikator"):
        for reason in reasons:
            st.write("• " + reason)
        st.write({
            "MACD": None if pd.isna(last["MACD"]) else round(float(last["MACD"]), 5),
            "MACD signal": None if pd.isna(last["MACD_signal"]) else round(float(last["MACD_signal"]), 5),
            "ATR14": None if pd.isna(last["ATR14"]) else round(float(last["ATR14"]), 5),
            "Volume": int(last["Volume"]) if pd.notna(last["Volume"]) else None
        })
else:
    st.error("Belum ada data yang berhasil diambil. Periksa koneksi internet dan ticker.")
if errors:
    with st.expander(f"Catatan pengambilan data ({len(errors)})"):
        for err in errors:
            st.write("• " + err)

st.divider()
st.caption("AI Trading Intelligence MVP · Tidak mengeksekusi transaksi · Tidak meminta API key · Gunakan paper trading dan uji strategi sebelum mempertimbangkan modal nyata.")
