# AI Trading Intelligence v1.0 (MVP)

## Fitur
- Scanner saham Indonesia, saham US, dan cryptocurrency.
- Data historis harian melalui Yahoo Finance (`yfinance`).
- Indikator EMA20/50/200, RSI14, MACD, Bollinger Bands, ATR.
- Sinyal BUY/HOLD/SELL berbasis aturan transparan.
- Grafik harga dan ekspor hasil scanner ke CSV.
- Tidak membutuhkan API key dan tidak melakukan transaksi.

## Cara menjalankan (Windows)
1. Ekstrak ZIP ke folder yang mudah ditemukan, misalnya `C:\AI_Trading_Intelligence`.
2. Pastikan Python 3.10 atau lebih baru sudah terpasang.
3. Klik dua kali `RUN_APP.bat`.
4. Tunggu instalasi library selesai.
5. Browser akan membuka aplikasi Streamlit. Jika tidak terbuka otomatis, buka alamat `http://localhost:8501`.

## Ticker contoh
- IDX: `BBCA.JK`, `BBRI.JK`, `BMRI.JK`, `TLKM.JK`
- US: `AAPL`, `MSFT`, `NVDA`, `AMZN`
- Crypto: `BTC-USD`, `ETH-USD`, `SOL-USD`

## Catatan penting
Ini adalah MVP analisis teknikal berbasis aturan, bukan model machine learning/AI prediktif yang sudah dilatih atau tervalidasi. Sinyal bukan rekomendasi investasi. Data dari Yahoo Finance dapat tertunda, tidak lengkap, berubah, atau tidak tersedia. Tidak ada koneksi broker/exchange untuk mengeksekusi order. Uji terlebih dahulu dan jangan gunakan sebagai dasar tunggal keputusan investasi.
