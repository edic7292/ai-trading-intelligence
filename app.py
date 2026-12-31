import time
from datetime import datetime, timezone
from io import StringIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

# ---------------------------- PAGE / THEME ----------------------------
st.set_page_config(page_title="Astra | Trading Intelligence", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --bg:#080d18; --panel:#101827; --panel2:#151f30; --line:#253247; --muted:#91a0b7; --green:#18d6a0; --red:#ff657a; --blue:#6c9cff; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #14263b 0%, #080d18 48%); color:#eef4ff; }
[data-testid="stHeader"] { background:rgba(8,13,24,.82); }
[data-testid="stSidebar"] { background:#0c1422; border-right:1px solid #253247; }
.block-container { padding-top:1.35rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.035em; }
h1 { font-size:2.15rem !important; }
p, label, span { color:inherit; }
.hero { background:linear-gradient(120deg,rgba(24,214,160,.13),rgba(108,156,255,.10)); border:1px solid #2b4655; border-radius:20px; padding:22px 24px; margin-bottom:18px; }
.brand { font-family:'Space Grotesk'; font-weight:700; letter-spacing:.04em; color:#f5f8ff; font-size:1.1rem; }
.brand span { color:var(--green); }
.subtle { color:var(--muted); font-size:.86rem; }
.metric-card { background:linear-gradient(145deg,#131f30,#0f1725); border:1px solid #26364b; border-radius:16px; padding:16px 18px; min-height:102px; }
.metric-label { color:#94a5bd; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }
.metric-value { color:#f4f7ff; font-family:'Space Grotesk'; font-size:1.55rem; font-weight:700; margin-top:5px; }
.metric-note { color:#91a0b7; font-size:.75rem; margin-top:2px; }
.section-title { font-family:'Space Grotesk'; font-size:1.12rem; font-weight:700; margin:1rem 0 .55rem; }
div[data-testid="stDataFrame"] { border:1px solid #26364b; border-radius:12px; overflow:hidden; }
.stButton button, .stDownloadButton button { border-radius:10px; font-weight:700; border:1px solid #2d4655; }
.stButton button[kind="primary"] { background:linear-gradient(90deg,#0cae82,#18d6a0); color:#04130f; border:0; }
[data-testid="stMetric"] { background:#111c2b; border:1px solid #26364b; padding:13px 15px; border-radius:14px; }
[data-testid="stMetricLabel"] { color:#91a0b7; }
[data-testid="stMetricValue"] { color:#f3f7ff; }
div[data-baseweb="select"] > div, .stTextInput input { background:#111c2b; border-color:#2a3b52; border-radius:10px; }
hr { border-color:#26364b; }
.small-pill { display:inline-block; border:1px solid #30455d; background:#132236; color:#c7d6ea; border-radius:999px; padding:4px 10px; font-size:.72rem; margin-right:5px; }
</style>
""", unsafe_allow_html=True)

API_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/122 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/market-activity/stocks/screener",
}
CG = "https://api.coingecko.com/api/v3"
BN = "https://api.binance.com"

st.markdown("""
<div class="hero">
  <div class="brand">◈ ASTRA <span>TRADING INTELLIGENCE</span></div>
  <h1 style="margin:.45rem 0 .15rem">Market, in focus.</h1>
  <div class="subtle">Satu terminal untuk memantau saham Indonesia, saham Amerika, dan aset kripto global.</div>
  <div style="margin-top:13px"><span class="small-pill">IDX</span><span class="small-pill">US EQUITIES</span><span class="small-pill">GLOBAL CRYPTO</span><span class="small-pill">5-MIN CACHE</span></div>
</div>
""", unsafe_allow_html=True)

def card(label, value, note=""):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

def get_json(url, params=None, headers=None, timeout=25):
    r = requests.get(url, params=params, headers=headers or API_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()

# ---------------------------- UNIVERSES ----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_idx_universe():
    # IDX's public listed-company directory. If the page structure changes,
    # show an explicit fallback instead of silently displaying an empty table.
    url = "https://www.idx.co.id/id/data-pasar/data-saham/daftar-saham"
    r = requests.get(url, headers=API_HEADERS, timeout=30)
    r.raise_for_status()
    tables = pd.read_html(StringIO(r.text))
    candidates = []
    for table in tables:
        table.columns = [str(c).strip() for c in table.columns]
        code_col = next((c for c in table.columns if c.lower() in ("kode", "kode saham", "code")), None)
        if code_col:
            tmp = table.copy()
            tmp["Ticker"] = tmp[code_col].astype(str).str.strip().str.upper() + ".JK"
            tmp = tmp[tmp["Ticker"].str.match(r"^[A-Z0-9]+\.JK$")]
            if len(tmp) > len(candidates):
                candidates = tmp.to_dict("records")
    if not candidates:
        raise ValueError("Tabel emiten IDX tidak ditemukan pada halaman resmi. Gunakan CSV daftar emiten sementara.")
    return pd.DataFrame(candidates).drop_duplicates("Ticker").sort_values("Ticker")

@st.cache_data(ttl=3600, show_spinner=False)
def load_us_universe():
    # Public Nasdaq screener; paginate and query each major US exchange.
    all_rows = []
    for exchange in ["nasdaq", "nyse", "amex"]:
        offset, limit = 0, 500
        for _ in range(30):
            params = {"tableonly":"true", "limit":str(limit), "offset":str(offset),
                      "exchange":exchange, "download":"true"}
            data = get_json("https://api.nasdaq.com/api/screener/stocks", params, API_HEADERS)
            payload = data.get("data") or {}
            rows = payload.get("rows") or (payload.get("table") or {}).get("rows") or []
            if not rows:
                break
            all_rows.extend(rows)
            if len(rows) < limit:
                break
            offset += limit
            time.sleep(.12)
    if not all_rows:
        raise ValueError("Nasdaq screener tidak mengembalikan daftar. Coba lagi nanti atau gunakan CSV.")
    df = pd.DataFrame(all_rows)
    if "symbol" not in df.columns:
        raise ValueError("Format jawaban Nasdaq berubah; kolom symbol tidak ditemukan.")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df = df[df["symbol"].str.match(r"^[A-Za-z0-9.\-]+$")]
    df = df.drop_duplicates("symbol").sort_values("symbol")
    return df

@st.cache_data(ttl=300, show_spinner=False)
def load_crypto_global(pages=4):
    rows = []
    for page in range(1, pages+1):
        try:
            payload = get_json(f"{CG}/coins/markets",
                {"vs_currency":"usd","order":"market_cap_desc","per_page":250,"page":page,"sparkline":"false"},
                {"User-Agent":API_HEADERS["User-Agent"], "Accept":"application/json"})
            rows.extend(payload)
            time.sleep(.8)
        except Exception:
            break
    if not rows:
        raise ValueError("CoinGecko tidak mengembalikan data. API publik mungkin sedang membatasi permintaan.")
    df = pd.DataFrame(rows)
    return df.drop_duplicates("id")

@st.cache_data(ttl=300, show_spinner=False)
def load_binance_spot():
    payload = get_json(f"{BN}/api/v3/exchangeInfo")
    rows = [{"symbol":s["symbol"],"baseAsset":s["baseAsset"],"quoteAsset":s["quoteAsset"]}
            for s in payload.get("symbols",[])
            if s.get("status")=="TRADING" and s.get("isSpotTradingAllowed")]
    if not rows:
        raise ValueError("Binance tidak mengembalikan pasangan Spot aktif.")
    return pd.DataFrame(rows)

# ---------------------------- MARKET DATA / ANALYSIS ----------------------------
def rsi(s, n=14):
    delta=s.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/n,min_periods=n,adjust=False).mean()
    rs=gain/loss.replace(0,np.nan)
    return 100-100/(1+rs)

def analyze(df):
    d=df.copy()
    c=d["Close"]
    d["EMA20"]=c.ewm(span=20,adjust=False).mean()
    d["EMA50"]=c.ewm(span=50,adjust=False).mean()
    d["RSI14"]=rsi(c)
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    d["MACD"]=macd
    d["MACD Signal"]=macd.ewm(span=9,adjust=False).mean()
    return d

def make_signal(row):
    score=0
    if pd.notna(row["EMA20"]) and pd.notna(row["EMA50"]):
        score += 2 if row["Close"]>row["EMA20"]>row["EMA50"] else (-2 if row["Close"]<row["EMA20"]<row["EMA50"] else 0)
    if pd.notna(row["RSI14"]):
        score += 1 if 50<=row["RSI14"]<70 else (-1 if row["RSI14"]<45 else 0)
    if pd.notna(row["MACD"]) and pd.notna(row["MACD Signal"]):
        score += 1 if row["MACD"]>row["MACD Signal"] else -1
    return ("BUY" if score>=3 else "SELL" if score<=-2 else "HOLD"), score

@st.cache_data(ttl=300, show_spinner=False)
def get_yahoo(symbol, period="1y", interval="1d"):
    d=yf.download(symbol,period=period,interval=interval,auto_adjust=True,progress=False,threads=False)
    if d is None or d.empty: return pd.DataFrame()
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    d=d.reset_index()
    required=["Close","Volume"]
    if not all(x in d.columns for x in required): return pd.DataFrame()
    for c in ["Open","High","Low","Close","Volume"]:
        if c in d: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d.dropna(subset=["Close"])

@st.cache_data(ttl=300, show_spinner=False)
def get_binance(symbol, interval="1d"):
    data=get_json(f"{BN}/api/v3/klines",{"symbol":symbol,"interval":interval,"limit":200})
    cols=["time","Open","High","Low","Close","Volume","close_time","qv","trades","tb","tq","ignore"]
    d=pd.DataFrame(data,columns=cols)
    d["Date"]=pd.to_datetime(d["time"],unit="ms",utc=True)
    for c in ["Open","High","Low","Close","Volume"]: d[c]=pd.to_numeric(d[c],errors="coerce")
    return d[["Date","Open","High","Low","Close","Volume"]]

# ---------------------------- SIDEBAR ----------------------------
with st.sidebar:
    st.markdown('<div class="brand" style="font-size:1.25rem">◈ ASTRA<span> / TERMINAL</span></div>',unsafe_allow_html=True)
    st.caption("TRADING INTELLIGENCE · v2.1")
    page=st.radio("WORKSPACE",["Market Overview","Full Market Scanner","Asset Detail","Panduan & Status"],label_visibility="visible")
    st.divider()
    st.markdown("**PREFERENCES**")
    interval_label=st.selectbox("Timeframe",["1D","1H","15m","5m"],index=0)
    interval_map={"1D":"1d","1H":"60m","15m":"15m","5m":"5m"}
    interval=interval_map[interval_label]
    period=st.selectbox("Riwayat saham",["6mo","1y","2y"],index=1)
    st.caption("Universe di-cache 1 jam (daftar); data harga di-cache 5 menit.")
    if st.button("⟳ Refresh data",use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.markdown('<div class="subtle">Data publik dapat tertunda, dibatasi, atau berubah. Tidak ada eksekusi order.</div>',unsafe_allow_html=True)

# ---------------------------- UNIVERSE LOAD ----------------------------
market_choice = None
if page in ["Market Overview","Full Market Scanner","Asset Detail"]:
    if page=="Market Overview":
        st.markdown('<div class="section-title">Market Overview <span class="subtle">/ snapshot universe</span></div>',unsafe_allow_html=True)
        col1,col2,col3=st.columns(3)
        for col, title, fn in [(col1,"IDX",load_idx_universe),(col2,"US EQUITIES",load_us_universe),(col3,"GLOBAL CRYPTO",load_crypto_global)]:
            try:
                with st.spinner(f"Memuat {title}..."):
                    df=fn()
                with col: card(title,f"{len(df):,}","instrumen dalam daftar yang berhasil dimuat")
            except Exception as e:
                with col: card(title,"—","sumber belum tersedia")
                st.warning(f"{title}: {e}")
        st.markdown('<div class="section-title">Market access</div>',unsafe_allow_html=True)
        st.write("Pilih Full Market Scanner di menu kiri untuk menelusuri dan memindai aset.")
        st.caption("Angka universe menunjukkan jumlah instrumen yang berhasil diambil dari sumber daftar, bukan jumlah aset yang sedang diperdagangkan atau dijamin memiliki data historis.")
    elif page=="Full Market Scanner":
        st.markdown('<div class="section-title">Full Market Scanner</div>',unsafe_allow_html=True)
        mkt=st.selectbox("Pilih pasar",["Saham Indonesia (IDX)","Saham Amerika (US)","Crypto Global","Binance Spot"])
        try:
            with st.spinner("Mengambil daftar instrumen..."):
                if mkt=="Saham Indonesia (IDX)": uni=load_idx_universe()
                elif mkt=="Saham Amerika (US)": uni=load_us_universe()
                elif mkt=="Crypto Global": uni=load_crypto_global()
                else: uni=load_binance_spot()
            st.success(f"{len(uni):,} instrumen berhasil dimuat dari sumber data.")
            q=st.text_input("Cari ticker / nama",placeholder="Contoh: BBCA, Apple, bitcoin, BTCUSDT")
            shown=uni.copy()
            if q:
                mask=shown.astype(str).apply(lambda x:x.str.contains(q,case=False,na=False)).any(axis=1)
                shown=shown[mask]
            st.dataframe(shown.head(1000),use_container_width=True,hide_index=True)
            st.caption(f"Menampilkan {min(len(shown),1000):,} dari {len(shown):,} hasil. Gunakan pencarian untuk menemukan instrumen.")
            max_assets=st.select_slider("Jumlah aset untuk dipindai",options=[10,25,50,100],value=25)
            if mkt=="Crypto Global":
                st.caption("Untuk analisis harga crypto global, sistem mencocokkan simbol dengan pasangan Binance USDT yang aktif.")
            if st.button("▶ Jalankan pemindaian",type="primary"):
                if mkt=="Saham Indonesia (IDX)":
                    symbols=uni["Ticker"].astype(str).tolist()
                    kind="yahoo"
                elif mkt=="Saham Amerika (US)":
                    symbols=uni["symbol"].astype(str).tolist()
                    kind="yahoo"
                elif mkt=="Binance Spot":
                    symbols=uni[uni["quoteAsset"]=="USDT"]["symbol"].astype(str).tolist()
                    kind="binance"
                else:
                    bx=load_binance_spot()
                    supported=set(bx.loc[bx.quoteAsset=="USDT","baseAsset"].str.lower())
                    symbols=[str(s).upper()+"USDT" for s in uni.loc[uni.symbol.str.lower().isin(supported),"symbol"].drop_duplicates()]
                    kind="binance"
                symbols=symbols[:max_assets]
                out=[]; errors=[]
                bar=st.progress(0)
                for i,sym in enumerate(symbols):
                    try:
                        raw=get_binance(sym,interval) if kind=="binance" else get_yahoo(sym,period,interval)
                        if len(raw)<35: raise ValueError("data historis tidak cukup")
                        d=analyze(raw); last=d.iloc[-1]; prev=d.iloc[-2]["Close"]
                        sig,score=make_signal(last)
                        out.append({"Ticker":sym,"Harga":float(last["Close"]),
                                    "Perubahan (%)":float((last["Close"]/prev-1)*100) if prev else np.nan,
                                    "RSI14":float(last["RSI14"]) if pd.notna(last["RSI14"]) else np.nan,
                                    "Skor":score,"Sinyal":sig})
                    except Exception as e: errors.append(f"{sym}: {str(e)[:100]}")
                    bar.progress((i+1)/max(1,len(symbols)))
                    time.sleep(.12)
                st.session_state["scan_result"]=pd.DataFrame(out)
                st.session_state["scan_errors"]=errors
                st.session_state["scan_market"]=mkt
            if "scan_result" in st.session_state:
                res=st.session_state["scan_result"]
                if not res.empty:
                    st.markdown("#### Hasil pemindaian")
                    filt=st.multiselect("Filter sinyal",["BUY","HOLD","SELL"],default=["BUY","HOLD","SELL"])
                    st.dataframe(res[res.Sinyal.isin(filt)].sort_values("Skor",ascending=False),
                                 use_container_width=True,hide_index=True)
                    st.download_button("Download CSV",res.to_csv(index=False).encode("utf-8-sig"),
                                       "astra_scan.csv","text/csv")
                else: st.info("Belum ada data berhasil dianalisis. Periksa catatan sumber data.")
                if st.session_state.get("scan_errors"):
                    with st.expander(f"Detail aset gagal ({len(st.session_state['scan_errors'])})"):
                        st.write(st.session_state["scan_errors"][:100])
        except Exception as e:
            st.error(f"Tidak dapat memuat daftar {mkt}: {e}")
            st.info("Coba Refresh data. Jika sumber sedang membatasi akses, coba kembali nanti. Jangan menganggap tabel kosong sebagai tidak ada emiten.")
    else:
        st.markdown('<div class="section-title">Asset Detail</div>',unsafe_allow_html=True)
        asset=st.text_input("Masukkan ticker",value="BBCA.JK",placeholder="BBCA.JK / AAPL / BTC-USD")
        if st.button("Tampilkan analisis",type="primary"):
            try:
                raw=get_yahoo(asset,period,interval)
                if raw.empty: st.error("Ticker tidak ditemukan atau data tidak tersedia.")
                else:
                    d=analyze(raw); last=d.iloc[-1]
                    sig,score=make_signal(last)
                    a,b,c,dcol=st.columns(4)
                    a.metric("Last price",f"{last['Close']:,.4f}")
                    b.metric("RSI 14",f"{last['RSI14']:.1f}" if pd.notna(last["RSI14"]) else "—")
                    c.metric("Signal",sig)
                    dcol.metric("Rule score",score)
                    fig=go.Figure()
                    fig.add_trace(go.Candlestick(x=d.iloc[:,0],open=d["Open"],high=d["High"],low=d["Low"],close=d["Close"],name="Price"))
                    fig.add_trace(go.Scatter(x=d.iloc[:,0],y=d["EMA20"],name="EMA20",line=dict(color="#18d6a0",width=1.5)))
                    fig.add_trace(go.Scatter(x=d.iloc[:,0],y=d["EMA50"],name="EMA50",line=dict(color="#6c9cff",width=1.5)))
                    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                                      height=480,margin=dict(l=10,r=10,t=30,b=10),xaxis_rangeslider_visible=False)
                    st.plotly_chart(fig,use_container_width=True)
            except Exception as e: st.error(f"Gagal mengambil data: {e}")
else:
    st.markdown('<div class="section-title">Panduan & Status</div>',unsafe_allow_html=True)
    st.markdown("""
    **Mengapa daftar bisa kosong?**
    - Sumber publik dapat memblokir request, mengubah format, atau membatasi jumlah permintaan.
    - IDX dan Nasdaq screener bukan feed harga real-time.
    - Saham/koin yang tercantum belum tentu memiliki data historis yang cukup untuk indikator.

    **Status fitur**
    - Universe IDX: daftar emiten dari direktori resmi BEI (best-effort; halaman dapat berubah).
    - Universe US: Nasdaq public screener untuk NASDAQ, NYSE, dan AMEX (best-effort).
    - Crypto: CoinGecko market list; Binance Spot untuk pasangan trading aktif.
    - Sinyal: aturan EMA20/50, RSI14, dan MACD; belum model ML prediktif.
    - Refresh: cache 5 menit untuk data pasar; universe saham di-cache 1 jam.

    **Penting:** ini alat riset dan edukasi, bukan saran investasi. Uji strategi dengan backtesting dan paper trading.
    """)
st.markdown("---")
st.markdown('<div class="subtle">ASTRA Trading Intelligence v2.1 · UI original dengan inspirasi terminal trading modern · No broker connection · No auto execution</div>',unsafe_allow_html=True)
