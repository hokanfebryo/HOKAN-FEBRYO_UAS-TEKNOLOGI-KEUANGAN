"""
Dashboard Analisis & Prediksi Arah Harga Emas (Gradio)
Cara menjalankan di VS Code:
  1. Taruh app.py, requirements.txt, dan harga_emas_5tahun.csv di folder yang sama.
  2. Terminal:  pip install -r requirements.txt
  3. Terminal:  python app.py
  4. Browser terbuka otomatis di http://127.0.0.1:7860
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # supaya file CSV dibaca dari folder app.py


# # 🥇 Dashboard Analisis & Prediksi Arah Harga Emas
# **Proyek Lab Fintech — Dashboard Keuangan dengan Gradio**
#
# Dashboard ini memantau kinerja harga emas (futures **GC=F**, USD per troy ounce, 5 tahun terakhir) dengan KPI keuangan
# (return, volatilitas, drawdown, Sharpe, VaR), lalu membandingkan tiga model machine learning
# (**Logistic Regression, KNN, Random Forest**) untuk memprediksi apakah harga emas **besok naik atau turun**.
#
# Tab dashboard: **🏠 Ringkasan · 🗂️ Data · 📊 Pasar · 🧮 Kalkulator · 🧪 Fitur · 🤖 Model · 💰 Backtest · 🔍 Prediksi · ✅ Validasi**
#
# **Cara menjalankan (Google Colab):** upload `harga_emas_5tahun.csv` ke panel **Files**, lalu **Runtime → Run all**.
# Jika file tidak ada, notebook otomatis mengunduh data dari Yahoo Finance lewat `yfinance` (butuh internet).
# Tautan publik `*.gradio.live` muncul di sel paling bawah.

# ## 0. Import library dan pengaturan tampilan

import os
import datetime
import warnings

import numpy as np
import pandas as pd
import gradio as gr
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import scipy
from scipy import stats
import sklearn
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, brier_score_loss,
                             classification_report, confusion_matrix)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)

HARI_BURSA_SETAHUN = 252
WARNA = {
    "emas": "#C9A227", "naik": "#2E8B57", "turun": "#C44E52", "abu": "#8C8C8C",
    "Logistic Regression": "#4C72B0", "KNN": "#DD8452", "Random Forest": "#55A868",
    "Buy & Hold": "#C9A227",
}
TEMPLATE = "plotly_white"
NAMA_BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]


def rapikan(fig, judul=None, tinggi=420, hover="x unified"):
    """Gaya seragam untuk semua grafik Plotly di dashboard."""
    fig.update_layout(
        template=TEMPLATE, height=tinggi,
        margin=dict(l=50, r=20, t=70 if judul else 30, b=40),
        title=dict(text=judul, x=0.01, font=dict(size=15)) if judul else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        hovermode=hover,
    )
    return fig


def persen(x, desimal=2, tanda=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x * 100:+.{desimal}f}%" if tanda else f"{x * 100:.{desimal}f}%"


print("Versi: gradio", gr.__version__, "| plotly", plotly.__version__, "| scikit-learn", sklearn.__version__,
      "| pandas", pd.__version__)

# ## 1. Sumber data
#
# Data harian futures emas `GC=F` dari Yahoo Finance. Setiap baris = satu hari bursa dengan kolom
# `Date`, `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume`. Untuk futures, `Close` dan `Adj Close` bernilai sama.

NAMA_FILE = "harga_emas_5tahun.csv"
TICKER = "GC=F"

if os.path.exists(NAMA_FILE):
    data_mentah = pd.read_csv(NAMA_FILE)
    SUMBER = f"File CSV `{NAMA_FILE}` (unduhan Yahoo Finance, ticker `{TICKER}`)"
else:
    import yfinance as yf
    print("File CSV tidak ditemukan, mengunduh dari Yahoo Finance ...")
    unduhan = yf.download(TICKER, period="5y", interval="1d", auto_adjust=False, progress=False)
    if isinstance(unduhan.columns, pd.MultiIndex):
        unduhan.columns = unduhan.columns.get_level_values(0)
    data_mentah = unduhan.reset_index()
    data_mentah.to_csv(NAMA_FILE, index=False)
    SUMBER = f"Yahoo Finance via `yfinance` (ticker `{TICKER}`), diunduh {datetime.date.today()}"

print("Sumber:", SUMBER)
print("Ukuran data mentah:", data_mentah.shape)
data_mentah.head()

# ## 2. Pra-pemrosesan dan pemeriksaan kualitas data
#
# Langkah: konversi tipe → buang baris tidak valid → hapus duplikat tanggal → urutkan → periksa konsistensi.
# Pemeriksaan konsistensi (OHLC tidak logis, volume nol, celah tanggal, lonjakan harga) **hanya dicatat**, tidak dibuang,
# karena bisa jadi kejadian pasar yang nyata.

KOLOM_HARGA = ["Open", "High", "Low", "Close", "Volume"]
LOG_PRAPROSES = []


def catat(langkah, df, keterangan):
    LOG_PRAPROSES.append({"Langkah": langkah, "Jumlah baris": len(df), "Keterangan": keterangan})


d = data_mentah.copy()
catat("1. Data mentah", d, f"{d.shape[1]} kolom: {', '.join(map(str, d.columns))}")

d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
for kol in KOLOM_HARGA + (["Adj Close"] if "Adj Close" in d.columns else []):
    d[kol] = pd.to_numeric(d[kol], errors="coerce")
MISSING_PER_KOLOM = d.isna().sum()
n_tidak_valid = int(d[["Date"] + KOLOM_HARGA].isna().any(axis=1).sum())
d = d.dropna(subset=["Date"] + KOLOM_HARGA)
catat("2. Konversi tipe & buang baris tidak valid", d,
      f"{n_tidak_valid} baris dibuang (tanggal/harga kosong atau bukan angka)")

n_duplikat = int(d.duplicated("Date").sum())
d = d.drop_duplicates("Date", keep="last")
catat("3. Hapus tanggal duplikat", d, f"{n_duplikat} duplikat dibuang")

d = d.sort_values("Date").reset_index(drop=True)
catat("4. Urutkan berdasarkan tanggal", d, f"{d['Date'].min().date()} s/d {d['Date'].max().date()}")

ANOMALI_OHLC = d[(d["High"] < d[["Open", "Close"]].max(axis=1)) | (d["Low"] > d[["Open", "Close"]].min(axis=1))]
VOLUME_NOL = d[d["Volume"] <= 0]
_selisih_hari = d["Date"].diff().dt.days
CELAH_TANGGAL = pd.DataFrame({"Dari": d["Date"].shift(1)[_selisih_hari > 4].dt.date,
                              "Sampai": d.loc[_selisih_hari > 4, "Date"].dt.date,
                              "Selisih (hari)": _selisih_hari[_selisih_hari > 4].astype(int)})
_ret_cek = d["Close"].pct_change() * 100
LONJAKAN = pd.DataFrame({"Tanggal": d.loc[_ret_cek.abs() > 3, "Date"].dt.date,
                         "Close": d.loc[_ret_cek.abs() > 3, "Close"].round(1),
                         "Return (%)": _ret_cek[_ret_cek.abs() > 3].round(2)})
catat("5. Pemeriksaan konsistensi (dicatat, tidak dibuang)", d,
      f"OHLC tidak logis: {len(ANOMALI_OHLC)}, volume ≤ 0: {len(VOLUME_NOL)}, "
      f"celah > 4 hari: {len(CELAH_TANGGAL)}, return harian |>3%|: {len(LONJAKAN)}")

data = d
TABEL_PRAPROSES = pd.DataFrame(LOG_PRAPROSES)

DESKRIPSI_KOLOM = {
    "Date": "Tanggal hari bursa",
    "Open": "Harga pembukaan (USD/oz)",
    "High": "Harga tertinggi hari itu (USD/oz)",
    "Low": "Harga terendah hari itu (USD/oz)",
    "Close": "Harga penutupan (USD/oz)",
    "Adj Close": "Harga penutupan disesuaikan (sama dengan Close untuk futures)",
    "Volume": "Jumlah kontrak yang diperdagangkan",
}
_baris_var = []
for kol in data.columns:
    s = data[kol]
    angka = pd.api.types.is_numeric_dtype(s)
    _baris_var.append({
        "Variabel": kol,
        "Tipe": "tanggal" if kol == "Date" else ("numerik" if angka else str(s.dtype)),
        "Deskripsi": DESKRIPSI_KOLOM.get(kol, "-"),
        "Min": str(s.min().date()) if kol == "Date" else f"{s.min():,.2f}",
        "Maks": str(s.max().date()) if kol == "Date" else f"{s.max():,.2f}",
        "Rata-rata": "-" if kol == "Date" else f"{s.mean():,.2f}",
        "Missing (mentah)": int(MISSING_PER_KOLOM.get(kol, 0)),
    })
TABEL_VARIABEL = pd.DataFrame(_baris_var)

print(TABEL_PRAPROSES.to_string(index=False))
TABEL_VARIABEL

# ## 3. Analisis pasar: KPI keuangan
#
# | KPI | Rumus | Arti |
# |---|---|---|
# | Return harian | $r_t = C_t / C_{t-1} - 1$ | Perubahan harga satu hari |
# | Return total & CAGR | $C_{akhir}/C_{awal}-1$, $(1+R)^{1/tahun}-1$ | Pertumbuhan total & rata-rata per tahun |
# | Volatilitas tahunan | $\sigma_{harian}\times\sqrt{252}$ | Besarnya fluktuasi (risiko) |
# | Sharpe ratio | $\bar r \times 252 / \sigma_{tahunan}$ (rf = 0) | Return per unit risiko |
# | Sortino ratio | seperti Sharpe, tetapi hanya memakai volatilitas sisi turun | Return per unit risiko penurunan |
# | Maximum drawdown | $\min(C_t / \max_{s\le t} C_s - 1)$ | Penurunan terdalam dari puncak |
# | VaR 95% (historis) | persentil ke-5 return harian | Kerugian harian yang hanya terlampaui 5% hari |
# | CVaR 95% | rata-rata return di bawah VaR | Rata-rata kerugian pada 5% hari terburuk |

def hitung_indikator(df):
    p = df[["Date", "Open", "High", "Low", "Close", "Volume"]].copy().reset_index(drop=True)
    c = p["Close"]
    p["ret"] = c.pct_change()
    for n in (20, 50, 200):
        p[f"MA{n}"] = c.rolling(n).mean()
    sd20 = c.rolling(20).std()
    p["BB_atas"], p["BB_bawah"] = p["MA20"] + 2 * sd20, p["MA20"] - 2 * sd20
    delta = c.diff()
    naik = delta.clip(lower=0).rolling(14).mean()
    turun = (-delta.clip(upper=0)).rolling(14).mean()
    p["RSI"] = 100 - 100 / (1 + naik / turun)
    p["vol20"] = p["ret"].rolling(20).std() * np.sqrt(HARI_BURSA_SETAHUN) * 100
    p["vol60"] = p["ret"].rolling(60).std() * np.sqrt(HARI_BURSA_SETAHUN) * 100
    return p


PASAR = hitung_indikator(data)

PERIODE = ["1 Bulan", "3 Bulan", "6 Bulan", "YTD", "1 Tahun", "3 Tahun", "Semua"]
_OFFSET = {"1 Bulan": pd.DateOffset(months=1), "3 Bulan": pd.DateOffset(months=3),
           "6 Bulan": pd.DateOffset(months=6), "1 Tahun": pd.DateOffset(years=1),
           "3 Tahun": pd.DateOffset(years=3)}


def potong_periode(df, periode):
    akhir = df["Date"].max()
    if periode == "Semua":
        return df
    awal = pd.Timestamp(akhir.year, 1, 1) if periode == "YTD" else akhir - _OFFSET[periode]
    return df[df["Date"] >= awal]


def hitung_kpi(df):
    """KPI keuangan untuk satu potongan periode (df berisi Date & Close)."""
    df = df.reset_index(drop=True)
    c = df["Close"]
    r = c.pct_change().dropna()
    tahun = (df["Date"].iloc[-1] - df["Date"].iloc[0]).days / 365.25
    total = c.iloc[-1] / c.iloc[0] - 1
    vol = r.std() * np.sqrt(HARI_BURSA_SETAHUN)
    ret_thn = r.mean() * HARI_BURSA_SETAHUN
    turun = r[r < 0]
    vol_turun = np.sqrt((turun ** 2).sum() / len(r)) * np.sqrt(HARI_BURSA_SETAHUN) if len(r) else np.nan
    dd = c / c.cummax() - 1
    i_dd = int(dd.idxmin())
    i_puncak = int(c.iloc[:i_dd + 1].idxmax())
    var95 = np.percentile(r, 5)
    return {
        "Awal": df["Date"].iloc[0].date(), "Akhir": df["Date"].iloc[-1].date(), "Hari bursa": len(df),
        "Harga awal": c.iloc[0], "Harga akhir": c.iloc[-1], "Tertinggi": df["High"].max(), "Terendah": df["Low"].min(),
        "Return total": total,
        "CAGR": (1 + total) ** (1 / tahun) - 1 if tahun >= 0.9 else np.nan,
        "Return rata-rata harian": r.mean(),
        "Volatilitas tahunan": vol,
        "Sharpe": ret_thn / vol if vol > 0 else np.nan,
        "Sortino": ret_thn / vol_turun if vol_turun and vol_turun > 0 else np.nan,
        "Max drawdown": dd.min(),
        "Puncak sebelum drawdown": df["Date"].iloc[i_puncak].date(),
        "Dasar drawdown": df["Date"].iloc[i_dd].date(),
        "VaR 95%": var95, "CVaR 95%": r[r <= var95].mean(),
        "Hari naik": (r > 0).mean(),
        "Return harian terbaik": r.max(), "Tanggal terbaik": df.loc[r.idxmax(), "Date"].date(),
        "Return harian terburuk": r.min(), "Tanggal terburuk": df.loc[r.idxmin(), "Date"].date(),
    }


def tabel_kpi(k):
    baris = [
        ("Periode", f"{k['Awal']} s/d {k['Akhir']} ({k['Hari bursa']} hari bursa)"),
        ("Harga awal → akhir", f"{k['Harga awal']:,.1f} → {k['Harga akhir']:,.1f} USD/oz"),
        ("Tertinggi / terendah (intraday)", f"{k['Tertinggi']:,.1f} / {k['Terendah']:,.1f}"),
        ("Return total", persen(k["Return total"], tanda=True)),
        ("CAGR (pertumbuhan per tahun)", persen(k["CAGR"], tanda=True) if not np.isnan(k["CAGR"]) else "- (periode < 1 tahun)"),
        ("Volatilitas tahunan", persen(k["Volatilitas tahunan"])),
        ("Sharpe ratio (rf = 0)", f"{k['Sharpe']:.2f}"),
        ("Sortino ratio (rf = 0)", f"{k['Sortino']:.2f}"),
        ("Maximum drawdown", f"{persen(k['Max drawdown'])} (puncak {k['Puncak sebelum drawdown']} → dasar {k['Dasar drawdown']})"),
        ("VaR 95% harian (historis)", persen(k["VaR 95%"])),
        ("CVaR 95% harian", persen(k["CVaR 95%"])),
        ("Persentase hari naik", persen(k["Hari naik"], 1)),
        ("Hari terbaik", f"{persen(k['Return harian terbaik'], tanda=True)} ({k['Tanggal terbaik']})"),
        ("Hari terburuk", f"{persen(k['Return harian terburuk'], tanda=True)} ({k['Tanggal terburuk']})"),
    ]
    return pd.DataFrame(baris, columns=["KPI", "Nilai"])


KPI_SEMUA = hitung_kpi(PASAR)
KPI_1TH = hitung_kpi(potong_periode(PASAR, "1 Tahun"))

# --- statistik distribusi return harian ---
_r = PASAR["ret"].dropna() * 100
_jb = stats.jarque_bera(_r)
STAT_RETURN = {
    "Rata-rata (%)": _r.mean(), "Median (%)": _r.median(), "Simpangan baku (%)": _r.std(),
    "Skewness": stats.skew(_r), "Excess kurtosis": stats.kurtosis(_r),
    "Jarque-Bera": _jb.statistic, "p-value JB": _jb.pvalue,
    "Min (%)": _r.min(), "Maks (%)": _r.max(),
}
TABEL_STAT_RETURN = pd.DataFrame({"Statistik": list(STAT_RETURN), "Nilai": [f"{v:,.4f}" for v in STAT_RETURN.values()]})

# --- kinerja per tahun ---
_baris_thn = []
for th, g in PASAR.groupby(PASAR["Date"].dt.year):
    if len(g) < 5:
        continue
    k = hitung_kpi(g)
    sebelum = PASAR.loc[PASAR["Date"] < g["Date"].iloc[0], "Close"]
    dasar = sebelum.iloc[-1] if len(sebelum) else g["Close"].iloc[0]
    _baris_thn.append({
        "Tahun": th, "Hari bursa": len(g),
        "Close awal": round(dasar, 1), "Close akhir": round(g["Close"].iloc[-1], 1),
        "Return (%)": round((g["Close"].iloc[-1] / dasar - 1) * 100, 2),
        "Volatilitas (%)": round(k["Volatilitas tahunan"] * 100, 2),
        "Max DD (%)": round(k["Max drawdown"] * 100, 2),
        "Hari naik (%)": round(k["Hari naik"] * 100, 1),
        "Catatan": "parsial" if len(g) < 240 else "",
    })
TABEL_TAHUNAN = pd.DataFrame(_baris_thn)

# --- return bulanan (tahun x bulan) ---
_bulanan = PASAR.groupby([PASAR["Date"].dt.year.rename("Tahun"), PASAR["Date"].dt.month.rename("Bulan")])["Close"].last()
RET_BULANAN = (_bulanan.pct_change() * 100).unstack("Bulan").reindex(columns=range(1, 13))
MUSIMAN = pd.DataFrame({
    "Bulan": NAMA_BULAN,
    "Rata-rata return (%)": RET_BULANAN.mean().values,
    "Bulan positif (%)": (RET_BULANAN > 0).sum().values / RET_BULANAN.notna().sum().replace(0, np.nan).values * 100,
    "Jumlah sampel": RET_BULANAN.notna().sum().values,
})

# --- efek hari dalam seminggu ---
_tmp = PASAR.dropna(subset=["ret"]).assign(hari=lambda x: x["Date"].dt.dayofweek)
HARIAN = (_tmp.groupby("hari")["ret"]
          .agg(rata=lambda s: s.mean() * 100, naik=lambda s: (s > 0).mean() * 100, n="count")
          .reindex(range(5)))
HARIAN.index = NAMA_HARI
HARIAN.columns = ["Rata-rata return (%)", "Hari naik (%)", "Jumlah hari"]

print("KPI seluruh periode:")
print(tabel_kpi(KPI_SEMUA).to_string(index=False))
print("\nStatistik return harian:")
print(TABEL_STAT_RETURN.to_string(index=False))
TABEL_TAHUNAN

# ## 4. Rekayasa fitur dan target
#
# Data mentah hanya berisi harga dan volume hari itu. Agar model bisa belajar pola, dibuat **10 fitur** dari harga hari ini
# dan hari-hari sebelumnya (tidak ada informasi dari masa depan):
#
# | Fitur | Arti |
# |---|---|
# | `ret_1d`, `ret_5d`, `ret_10d` | Persentase perubahan harga penutupan vs 1, 5, dan 10 hari lalu |
# | `rasio_ma5`, `rasio_ma20` | Posisi harga terhadap rata-rata 5 dan 20 hari (%) |
# | `volatilitas_10d` | Simpangan baku return harian 10 hari terakhir (%) |
# | `rentang_harian` | (High − Low) / Close hari ini (%) |
# | `gap_buka` | Selisih harga buka hari ini vs penutupan kemarin (%) |
# | `rasio_volume` | Volume hari ini dibanding rata-rata volume 20 hari |
# | `rsi_14` | Relative Strength Index 14 hari (0–100) |
#
# **Target:** `Naik` jika harga penutupan **besok** lebih tinggi dari hari ini, selain itu `Turun` (termasuk harga tetap).

FITUR = ["ret_1d", "ret_5d", "ret_10d", "rasio_ma5", "rasio_ma20",
         "volatilitas_10d", "rentang_harian", "gap_buka", "rasio_volume", "rsi_14"]

PENJELASAN = {
    "ret_1d": "Perubahan penutupan vs 1 hari lalu (%)",
    "ret_5d": "Perubahan penutupan vs 5 hari lalu (%)",
    "ret_10d": "Perubahan penutupan vs 10 hari lalu (%)",
    "rasio_ma5": "Posisi harga terhadap rata-rata 5 hari (%)",
    "rasio_ma20": "Posisi harga terhadap rata-rata 20 hari (%)",
    "volatilitas_10d": "Simpangan baku return harian, 10 hari (%)",
    "rentang_harian": "(High - Low) / Close hari ini (%)",
    "gap_buka": "Harga buka hari ini vs penutupan kemarin (%)",
    "rasio_volume": "Volume hari ini / rata-rata volume 20 hari",
    "rsi_14": "RSI 14 hari (>70 jenuh beli, <30 jenuh jual)",
}


def buat_fitur(df):
    d = df.sort_values("Date").reset_index(drop=True)
    c = d["Close"]
    f = pd.DataFrame({"Date": d["Date"], "Close": c})
    f["ret_1d"] = c.pct_change(1) * 100
    f["ret_5d"] = c.pct_change(5) * 100
    f["ret_10d"] = c.pct_change(10) * 100
    f["rasio_ma5"] = (c / c.rolling(5).mean() - 1) * 100
    f["rasio_ma20"] = (c / c.rolling(20).mean() - 1) * 100
    f["volatilitas_10d"] = c.pct_change().rolling(10).std() * 100
    f["rentang_harian"] = (d["High"] - d["Low"]) / c * 100
    f["gap_buka"] = (d["Open"] / c.shift(1) - 1) * 100
    f["rasio_volume"] = d["Volume"] / d["Volume"].rolling(20).mean()
    delta = c.diff()
    naik = delta.clip(lower=0).rolling(14).mean()
    turun = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + naik / turun)
    besok = c.shift(-1)
    f["ret_besok"] = (besok / c - 1)   # dipakai untuk backtest saja, BUKAN fitur
    f["target"] = pd.Series(np.where(besok > c, "Naik", "Turun"), index=f.index).where(besok.notna())
    return f


FITUR_SEMUA = buat_fitur(data)
FITUR_SEMUA[FITUR] = FITUR_SEMUA[FITUR].replace([np.inf, -np.inf], np.nan)
SEMUA = FITUR_SEMUA.dropna(subset=FITUR).reset_index(drop=True)      # semua hari yang fiturnya lengkap
DATASET = SEMUA.dropna(subset=["target"]).reset_index(drop=True)     # hanya yang sudah ada jawabannya

catat("6. Rekayasa 10 fitur + target", DATASET,
      f"{len(FITUR_SEMUA) - len(SEMUA)} hari awal dibuang karena fitur butuh riwayat 20 hari; "
      f"{len(SEMUA) - len(DATASET)} hari terakhir belum punya target")
TABEL_PRAPROSES = pd.DataFrame(LOG_PRAPROSES)

print("Data siap dipakai:", len(DATASET), "hari")
print(DATASET["target"].value_counts())
DATASET.head()

# ## 5. Analisis fitur
#
# Sebelum memodelkan, dicek apakah nilai fitur **berbeda** antara hari yang besoknya naik dan turun.
# Uji Welch t-test dan Mann-Whitney U: p-value < 0,05 berarti perbedaannya kemungkinan bukan kebetulan.
# Jika hampir semua fitur tidak signifikan, wajar bila model sulit melampaui baseline.

_naik = DATASET["target"] == "Naik"
_baris = []
for f in FITUR:
    a, b = DATASET.loc[_naik, f], DATASET.loc[~_naik, f]
    p_t = stats.ttest_ind(a, b, equal_var=False).pvalue
    p_u = stats.mannwhitneyu(a, b).pvalue
    _baris.append({
        "Fitur": f, "Arti": PENJELASAN[f],
        "Rata-rata (besok Naik)": round(a.mean(), 4), "Rata-rata (besok Turun)": round(b.mean(), 4),
        "Selisih": round(a.mean() - b.mean(), 4),
        "p-value Welch t": round(p_t, 4), "p-value Mann-Whitney": round(p_u, 4),
        "Signifikan (p<0,05)": "Ya" if min(p_t, p_u) < 0.05 else "Tidak",
    })
UJI_FITUR = pd.DataFrame(_baris)
STAT_FITUR = DATASET[FITUR].describe().T.round(3).reset_index().rename(columns={"index": "Fitur"})
KORELASI = DATASET[FITUR].assign(target_naik=_naik.astype(int)).corr()
N_FITUR_SIGNIFIKAN = int((UJI_FITUR["Signifikan (p<0,05)"] == "Ya").sum())
print("Fitur yang berbeda signifikan antara Naik vs Turun:", N_FITUR_SIGNIFIKAN, "dari", len(FITUR))
UJI_FITUR

# ## 6. Pembagian data berdasarkan waktu
#
# Data harga **tidak boleh diacak**. Jika diacak, model akan "mengintip masa depan" (dilatih dengan data bulan Maret,
# lalu diuji dengan data bulan Februari), sehingga hasilnya terlihat bagus tetapi menipu.
# Karena itu: **80% hari paling awal untuk melatih, 20% hari paling akhir untuk menguji.**

n_latih = int(len(DATASET) * 0.8)
latih = DATASET.iloc[:n_latih]
uji = DATASET.iloc[n_latih:]

X_train, y_train = latih[FITUR], latih["target"]
X_test, y_test = uji[FITUR], uji["target"]
TGL_UJI = uji["Date"].iloc[0]
X, y = DATASET[FITUR], DATASET["target"]

TABEL_SPLIT = pd.DataFrame([
    {"Bagian": "Latih", "Jumlah hari": len(latih), "Dari": latih["Date"].iloc[0].date(), "Sampai": latih["Date"].iloc[-1].date(),
     "Naik (%)": round((y_train == "Naik").mean() * 100, 1)},
    {"Bagian": "Uji", "Jumlah hari": len(uji), "Dari": uji["Date"].iloc[0].date(), "Sampai": uji["Date"].iloc[-1].date(),
     "Naik (%)": round((y_test == "Naik").mean() * 100, 1)},
])
TABEL_SPLIT

# ## 7. Tiga model dan evaluasinya
#
# - **Logistic Regression**: model linear; menghitung bobot tiap fitur lalu mengubahnya menjadi probabilitas naik.
#   Fitur diskalakan (`StandardScaler`) agar bobotnya sebanding.
# - **KNN** (k = 5): melihat 5 hari paling mirip di masa lalu, lalu memilih arah mayoritas. Berbasis jarak, jadi fitur diskalakan.
# - **Random Forest** (100 pohon, `min_samples_leaf=5`): gabungan banyak pohon keputusan yang saling memberi suara.
#
# **Metrik:** akurasi, akurasi seimbang (rata-rata recall kedua kelas), presisi/recall/F1 kelas Naik, ROC-AUC
# (kemampuan membedakan naik vs turun; 0,5 = menebak acak), Brier score (kualitas probabilitas; makin kecil makin baik),
# **Time-series CV 5 lipatan**, dan **uji binomial**: apakah akurasi model lebih tinggi dari baseline secara statistik.

MODELS = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1),
}
SINGKAT = {"Logistic Regression": "LR", "KNN": "KNN", "Random Forest": "RF"}

# --- baseline ---
KELAS_MAYORITAS = y_train.mode()[0]
AKURASI_MAYORITAS = (y_test == KELAS_MAYORITAS).mean()
AKURASI_IKUTI_HARI_INI = (np.where(X_test["ret_1d"] > 0, "Naik", "Turun") == y_test).mean()
AKURASI_LAWAN_HARI_INI = (np.where(X_test["ret_1d"] > 0, "Turun", "Naik") == y_test).mean()
_rng = np.random.default_rng(0)
AKURASI_ACAK = np.mean([(_rng.choice(["Naik", "Turun"], len(y_test)) == y_test).mean() for _ in range(1000)])
TABEL_BASELINE = pd.DataFrame([
    {"Baseline": f"Selalu tebak '{KELAS_MAYORITAS}' (kelas mayoritas data latih)", "Akurasi data uji": AKURASI_MAYORITAS},
    {"Baseline": "Ikuti arah hari ini (momentum)", "Akurasi data uji": AKURASI_IKUTI_HARI_INI},
    {"Baseline": "Lawan arah hari ini (mean reversion)", "Akurasi data uji": AKURASI_LAWAN_HARI_INI},
    {"Baseline": "Tebak acak 50:50 (rata-rata 1.000 simulasi)", "Akurasi data uji": AKURASI_ACAK},
])
BASELINE_TERBAIK = TABEL_BASELINE["Akurasi data uji"].max()

# --- time-series CV per lipatan (dengan periode tanggal) ---
cv = TimeSeriesSplit(n_splits=5)
CV_SKOR = {n: [] for n in MODELS}
_baris_cv = []
for i, (idx_l, idx_u) in enumerate(cv.split(X), start=1):
    yl, yu = y.iloc[idx_l], y.iloc[idx_u]
    baris = {"Lipatan": i, "Latih (hari)": len(idx_l),
             "Periode uji": f"{DATASET['Date'].iloc[idx_u[0]].date()} s/d {DATASET['Date'].iloc[idx_u[-1]].date()}",
             "Uji (hari)": len(idx_u)}
    for nama, m in MODELS.items():
        mm = clone(m).fit(X.iloc[idx_l], yl)
        skor = accuracy_score(yu, mm.predict(X.iloc[idx_u]))
        CV_SKOR[nama].append(skor)
        baris[SINGKAT[nama]] = round(skor, 4)
    baris["Baseline mayoritas"] = round((yu == yl.mode()[0]).mean(), 4)
    _baris_cv.append(baris)
TABEL_CV = pd.DataFrame(_baris_cv)

# --- latih pada data latih, uji pada data uji ---
PRED_TEST, PROBA_TEST, BARIS = {}, {}, []
y_test_bin = (y_test == "Naik").astype(int).values
for nama, m in MODELS.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    prob = m.predict_proba(X_test)[:, list(m.classes_).index("Naik")]
    PRED_TEST[nama], PROBA_TEST[nama] = p, prob
    benar = int((p == y_test.values).sum())
    BARIS.append({
        "Model": nama,
        "Akurasi (data uji)": accuracy_score(y_test, p),
        "Akurasi seimbang": balanced_accuracy_score(y_test, p),
        "Presisi (naik)": precision_score(y_test, p, pos_label="Naik", zero_division=0),
        "Recall (naik)": recall_score(y_test, p, pos_label="Naik", zero_division=0),
        "F1 (naik)": f1_score(y_test, p, pos_label="Naik", zero_division=0),
        "ROC-AUC": roc_auc_score(y_test_bin, prob),
        "Brier": brier_score_loss(y_test_bin, prob),
        "CV waktu rata-rata": np.mean(CV_SKOR[nama]),
        "CV waktu std": np.std(CV_SKOR[nama]),
        "p-value vs baseline": stats.binomtest(benar, len(y_test), AKURASI_MAYORITAS, alternative="greater").pvalue,
    })
TABEL = pd.DataFrame(BARIS).round(4)
MODEL_TERBAIK = TABEL.sort_values(["Akurasi (data uji)", "CV waktu rata-rata"], ascending=False)["Model"].iloc[0]
MODEL_TERBAIK_CV = TABEL.sort_values("CV waktu rata-rata", ascending=False)["Model"].iloc[0]

# --- akurasi bergulir di periode uji ---
JENDELA_ROLLING = 40
ROLLING_AKURASI = pd.DataFrame({"Date": uji["Date"].values})
for nama in MODELS:
    ROLLING_AKURASI[nama] = pd.Series(PRED_TEST[nama] == y_test.values).rolling(JENDELA_ROLLING).mean().values

# --- kepentingan fitur ---
IMPORTANCE_RF = pd.Series(MODELS["Random Forest"].feature_importances_, index=FITUR)
_lr = MODELS["Logistic Regression"][-1]
KOEF_LR = pd.Series(_lr.coef_[0] * (1 if _lr.classes_[1] == "Naik" else -1), index=FITUR)
PERM_IMP = pd.DataFrame({
    nama: permutation_importance(m, X_test, y_test, n_repeats=20, random_state=42, scoring="accuracy").importances_mean
    for nama, m in MODELS.items()
}, index=FITUR)

# --- pengaruh k pada KNN ---
NILAI_K = list(range(1, 52, 2))
SKOR_K = [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)), X, y, cv=cv).mean()
          for k in NILAI_K]

print(TABEL_BASELINE.to_string(index=False))
print("\nModel terbaik (akurasi data uji):", MODEL_TERBAIK, "| terbaik menurut CV:", MODEL_TERBAIK_CV)
TABEL

# ## 8. Tuning hyperparameter (hanya memakai data latih)
#
# Hyperparameter dicari dengan `GridSearchCV` + `TimeSeriesSplit` **di dalam data latih saja**, lalu diuji sekali
# pada data uji. Dengan begitu data uji tetap "belum pernah dilihat". Tabel ini menunjukkan apakah tuning benar-benar
# membantu atau hanya cocok dengan data latih (overfitting).

GRID = {
    "Logistic Regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                            {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}),
    "KNN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [5, 11, 21, 31, 51, 75],
             "kneighborsclassifier__weights": ["uniform", "distance"]}),
    "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                      {"max_depth": [3, 5, 8, None], "min_samples_leaf": [5, 20, 50]}),
}
_baris_tuning = []
MODEL_TUNED = {}
for nama, (est, grid) in GRID.items():
    gs = GridSearchCV(est, grid, cv=TimeSeriesSplit(n_splits=5), scoring="accuracy", n_jobs=-1).fit(X_train, y_train)
    MODEL_TUNED[nama] = gs.best_estimator_
    param = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
    _baris_tuning.append({
        "Model": nama,
        "Parameter awal": {"Logistic Regression": "C=1", "KNN": "k=5, uniform", "Random Forest": "max_depth=None, min_samples_leaf=5"}[nama],
        "Parameter terbaik": ", ".join(f"{k}={v}" for k, v in param.items()),
        "Akurasi CV latih (terbaik)": round(gs.best_score_, 4),
        "Akurasi uji (awal)": round(TABEL.set_index("Model").loc[nama, "Akurasi (data uji)"], 4),
        "Akurasi uji (tuning)": round(accuracy_score(y_test, gs.best_estimator_.predict(X_test)), 4),
    })
TABEL_TUNING = pd.DataFrame(_baris_tuning)
TABEL_TUNING["Perubahan"] = (TABEL_TUNING["Akurasi uji (tuning)"] - TABEL_TUNING["Akurasi uji (awal)"]).round(4)
TABEL_TUNING

# ## 9. Backtest strategi sederhana
#
# Prediksi diubah menjadi keputusan investasi pada **periode uji**:
# - **Long/Flat**: beli (pegang emas) besok jika probabilitas naik ≥ ambang, selain itu tidak memegang emas (kas).
# - **Long/Short**: beli jika probabilitas naik ≥ ambang, jual (short) jika di bawahnya.
#
# Hasilnya dibandingkan dengan **Buy & Hold** (memegang emas terus). Biaya transaksi dikenakan setiap posisi berubah.
# Ini simulasi sederhana: tanpa slippage, margin, atau pajak.

RET_BESOK_UJI = uji["ret_besok"].values


def ringkas_kinerja(ret_harian, posisi=None):
    r = pd.Series(ret_harian)
    ekuitas = (1 + r).cumprod()
    total = ekuitas.iloc[-1] - 1
    vol = r.std() * np.sqrt(HARI_BURSA_SETAHUN)
    ret_thn = (1 + total) ** (HARI_BURSA_SETAHUN / len(r)) - 1
    hasil = {
        "Return total": total, "Return tahunan": ret_thn, "Volatilitas tahunan": vol,
        "Sharpe": r.mean() * HARI_BURSA_SETAHUN / vol if vol > 0 else np.nan,
        "Max drawdown": (ekuitas / ekuitas.cummax() - 1).min(),
    }
    if posisi is not None:
        aktif = posisi != 0
        hasil["Hari di pasar"] = aktif.mean()
        hasil["Win rate (hari aktif)"] = (r[aktif] > 0).mean() if aktif.any() else np.nan
        hasil["Jumlah transaksi"] = int((np.diff(np.r_[0, posisi]) != 0).sum())
    else:
        hasil["Hari di pasar"], hasil["Win rate (hari aktif)"], hasil["Jumlah transaksi"] = 1.0, (r > 0).mean(), 1
    return hasil


def backtest(nama, ambang=0.5, biaya_bps=0.0, mode="Long/Flat"):
    prob = PROBA_TEST[nama]
    posisi = np.where(prob >= ambang, 1, 0 if mode == "Long/Flat" else -1)
    biaya = np.abs(np.diff(np.r_[0, posisi])) * biaya_bps / 10000
    ret_strategi = posisi * RET_BESOK_UJI - biaya
    return ret_strategi, posisi


def format_kinerja(h):
    return {
        "Return total": persen(h["Return total"], tanda=True), "Return tahunan": persen(h["Return tahunan"], tanda=True),
        "Volatilitas tahunan": persen(h["Volatilitas tahunan"]), "Sharpe": f"{h['Sharpe']:.2f}",
        "Max drawdown": persen(h["Max drawdown"]), "Hari di pasar": persen(h["Hari di pasar"], 1),
        "Win rate (hari aktif)": persen(h["Win rate (hari aktif)"], 1), "Jumlah transaksi": h["Jumlah transaksi"],
    }


KINERJA_BH = ringkas_kinerja(RET_BESOK_UJI)
_baris_bt = [{"Strategi": "Buy & Hold", **format_kinerja(KINERJA_BH)}]
KINERJA_MODEL = {}
for nama in MODELS:
    r_s, pos = backtest(nama)
    KINERJA_MODEL[nama] = ringkas_kinerja(r_s, pos)
    _baris_bt.append({"Strategi": f"{nama} (Long/Flat, ambang 0,5)", **format_kinerja(KINERJA_MODEL[nama])})
TABEL_BACKTEST = pd.DataFrame(_baris_bt)
TABEL_BACKTEST

# ## 10. Fungsi grafik (Plotly, interaktif: bisa di-zoom, di-hover, dan diunduh sebagai PNG)

def fig_harga(periode="1 Tahun", tampil=("MA20", "MA50", "Bollinger"), penanda=None):
    p = potong_periode(PASAR, periode)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.17, 0.21],
                        vertical_spacing=0.04, subplot_titles=("", "Volume", "RSI (14)"))
    if len(p) <= 300:
        fig.add_trace(go.Candlestick(x=p["Date"], open=p["Open"], high=p["High"], low=p["Low"], close=p["Close"],
                                     name="OHLC", increasing_line_color=WARNA["naik"],
                                     decreasing_line_color=WARNA["turun"]), 1, 1)
    else:
        fig.add_trace(go.Scatter(x=p["Date"], y=p["Close"], name="Close", line=dict(color=WARNA["emas"], width=1.6)), 1, 1)
    if "Bollinger" in tampil:
        fig.add_trace(go.Scatter(x=p["Date"], y=p["BB_atas"], name="Bollinger atas",
                                 line=dict(color="rgba(120,120,120,.5)", width=1)), 1, 1)
        fig.add_trace(go.Scatter(x=p["Date"], y=p["BB_bawah"], name="Bollinger bawah", fill="tonexty",
                                 fillcolor="rgba(150,150,150,.12)", line=dict(color="rgba(120,120,120,.5)", width=1)), 1, 1)
    for ma, w in (("MA20", "#4C72B0"), ("MA50", "#DD8452"), ("MA200", "#8172B2")):
        if ma in tampil:
            fig.add_trace(go.Scatter(x=p["Date"], y=p[ma], name=ma, line=dict(color=w, width=1.3)), 1, 1)
    warna_vol = np.where(p["Close"] >= p["Open"], WARNA["naik"], WARNA["turun"])
    fig.add_trace(go.Bar(x=p["Date"], y=p["Volume"], name="Volume", marker_color=warna_vol, opacity=0.6,
                         showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=p["Date"], y=p["RSI"], name="RSI", line=dict(color="#8172B2", width=1.3),
                             showlegend=False), 3, 1)
    fig.add_hline(y=70, line_dash="dot", line_color=WARNA["turun"], row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color=WARNA["naik"], row=3, col=1)
    if TGL_UJI >= p["Date"].min():
        fig.add_vline(x=TGL_UJI, line_dash="dash", line_color="gray")
        fig.add_annotation(x=TGL_UJI, y=1, yref="paper", text="awal data uji", showarrow=False,
                           xanchor="left", font=dict(size=10, color="gray"))
    if penanda is not None:
        fig.add_vline(x=penanda, line_color=WARNA["emas"], line_width=2)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="USD/oz", row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    return rapikan(fig, f"Harga emas {TICKER} — {periode}", 640)


def fig_distribusi(periode="Semua"):
    p = potong_periode(PASAR, periode)
    r = p["ret"].dropna() * 100
    var95 = np.percentile(r, 5)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=r, nbinsx=60, histnorm="probability density", name="Return harian",
                               marker_color=WARNA["emas"], opacity=0.75))
    xs = np.linspace(r.min(), r.max(), 300)
    fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, r.mean(), r.std()), name="Distribusi normal",
                             line=dict(color="#4C72B0", width=2)))
    fig.add_vline(x=var95, line_dash="dash", line_color=WARNA["turun"],
                  annotation_text=f"VaR 95% = {var95:.2f}%", annotation_position="top left")
    fig.update_xaxes(title_text="Return harian (%)")
    fig.update_yaxes(title_text="Kepadatan")
    return rapikan(fig, f"Distribusi return harian — {periode}", 400, hover="closest")


def fig_drawdown(periode="Semua"):
    p = potong_periode(PASAR, periode)
    dd = (p["Close"] / p["Close"].cummax() - 1) * 100
    fig = go.Figure(go.Scatter(x=p["Date"], y=dd, fill="tozeroy", name="Drawdown",
                               line=dict(color=WARNA["turun"], width=1), fillcolor="rgba(196,78,82,.25)"))
    fig.update_yaxes(title_text="% dari puncak")
    return rapikan(fig, f"Drawdown (jarak dari harga puncak) — {periode}", 360)


def fig_volatilitas(periode="Semua"):
    p = potong_periode(PASAR, periode)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["Date"], y=p["vol20"], name="Volatilitas 20 hari", line=dict(color=WARNA["emas"])))
    fig.add_trace(go.Scatter(x=p["Date"], y=p["vol60"], name="Volatilitas 60 hari", line=dict(color="#4C72B0")))
    fig.add_hline(y=KPI_SEMUA["Volatilitas tahunan"] * 100, line_dash="dot", line_color="gray",
                  annotation_text="rata-rata 5 tahun", annotation_position="bottom right")
    fig.update_yaxes(title_text="Volatilitas tahunan (%)")
    return rapikan(fig, f"Volatilitas bergulir (disetahunkan) — {periode}", 360)


def fig_heatmap_bulanan():
    z = RET_BULANAN.values
    teks = [[("" if np.isnan(v) else f"{v:+.1f}%") for v in baris] for baris in z]
    batas = np.nanmax(np.abs(z))
    fig = go.Figure(go.Heatmap(z=z, x=NAMA_BULAN, y=[str(t) for t in RET_BULANAN.index], text=teks,
                               texttemplate="%{text}", colorscale="RdYlGn", zmid=0, zmin=-batas, zmax=batas,
                               colorbar=dict(title="%"), hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>"))
    fig.update_yaxes(autorange="reversed", type="category")
    return rapikan(fig, "Return bulanan (%) — hijau naik, merah turun", 360, hover="closest")


def fig_tahunan():
    t = TABEL_TAHUNAN
    label = [f"{th}{' *' if c else ''}" for th, c in zip(t["Tahun"], t["Catatan"])]
    fig = go.Figure(go.Bar(x=label, y=t["Return (%)"], text=[f"{v:+.1f}%" for v in t["Return (%)"]],
                           textposition="outside",
                           marker_color=[WARNA["naik"] if v > 0 else WARNA["turun"] for v in t["Return (%)"]]))
    lo, hi = min(t["Return (%)"].min(), 0), max(t["Return (%)"].max(), 0)
    fig.update_yaxes(title_text="Return (%)", range=[lo * 1.25 - 3, hi * 1.2 + 3])
    return rapikan(fig, "Return per tahun (* = tahun parsial)", 360, hover="closest")


def fig_musiman():
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=MUSIMAN["Bulan"], y=MUSIMAN["Rata-rata return (%)"], name="Rata-rata return (%)",
                         marker_color=[WARNA["naik"] if v > 0 else WARNA["turun"] for v in MUSIMAN["Rata-rata return (%)"]]))
    fig.add_trace(go.Scatter(x=MUSIMAN["Bulan"], y=MUSIMAN["Bulan positif (%)"], name="Bulan positif (%)",
                             mode="lines+markers", line=dict(color="#4C72B0")), secondary_y=True)
    fig.update_yaxes(title_text="Return (%)", secondary_y=False)
    fig.update_yaxes(title_text="% bulan positif", range=[0, 100], secondary_y=True)
    return rapikan(fig, "Pola musiman: rata-rata return per bulan kalender", 360)


def fig_hari():
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=HARIAN.index, y=HARIAN["Rata-rata return (%)"], name="Rata-rata return (%)",
                         marker_color=[WARNA["naik"] if v > 0 else WARNA["turun"] for v in HARIAN["Rata-rata return (%)"]]))
    fig.add_trace(go.Scatter(x=HARIAN.index, y=HARIAN["Hari naik (%)"], name="Hari naik (%)",
                             mode="lines+markers", line=dict(color="#4C72B0")), secondary_y=True)
    fig.update_yaxes(title_text="Return (%)", secondary_y=False)
    fig.update_yaxes(title_text="% hari naik", range=[30, 70], secondary_y=True)
    return rapikan(fig, "Efek hari dalam seminggu", 360)


def fig_korelasi():
    k = KORELASI.round(2)
    fig = go.Figure(go.Heatmap(z=k.values, x=k.columns, y=k.index, text=k.values, texttemplate="%{text}",
                               colorscale="RdBu", zmid=0, zmin=-1, zmax=1))
    fig.update_yaxes(autorange="reversed")
    return rapikan(fig, "Korelasi antar fitur dan target (target_naik = 1 jika besok naik)", 560, hover="closest")


def fig_fitur(nama_fitur="rsi_14"):
    fig = px.histogram(DATASET, x=nama_fitur, color="target", marginal="box", barmode="overlay", opacity=0.6,
                       nbins=50, color_discrete_map={"Naik": WARNA["naik"], "Turun": WARNA["turun"]})
    fig.update_xaxes(title_text=PENJELASAN[nama_fitur])
    return rapikan(fig, f"Sebaran `{nama_fitur}` menurut arah harga besok", 420, hover="closest")


def fig_akurasi():
    fig = go.Figure()
    for kol, w in (("Akurasi (data uji)", "#4C72B0"), ("CV waktu rata-rata", "#DD8452")):
        fig.add_trace(go.Bar(x=TABEL["Model"], y=TABEL[kol], name=kol, marker_color=w,
                             text=[f"{v:.1%}" for v in TABEL[kol]], textposition="outside",
                             error_y=dict(type="data", array=TABEL["CV waktu std"]) if kol.startswith("CV") else None))
    fig.add_trace(go.Scatter(x=TABEL["Model"], y=[AKURASI_MAYORITAS] * len(TABEL), mode="lines",
                             name=f"Baseline tebak '{KELAS_MAYORITAS}' ({AKURASI_MAYORITAS:.1%})",
                             line=dict(color="gray", dash="dash")))
    fig.add_trace(go.Scatter(x=TABEL["Model"], y=[0.5] * len(TABEL), mode="lines", name="50% (acak)",
                             line=dict(color=WARNA["turun"], dash="dot")))
    fig.update_yaxes(range=[0.35, 0.7], tickformat=".0%")
    fig.update_layout(barmode="group")
    return rapikan(fig, "Perbandingan akurasi (garis error = simpangan baku CV)", 420, hover="closest")


def fig_cv_fold():
    fig = go.Figure()
    for nama in MODELS:
        fig.add_trace(go.Scatter(x=TABEL_CV["Lipatan"], y=TABEL_CV[SINGKAT[nama]], name=nama, mode="lines+markers",
                                 line=dict(color=WARNA[nama])))
    fig.add_trace(go.Scatter(x=TABEL_CV["Lipatan"], y=TABEL_CV["Baseline mayoritas"], name="Baseline mayoritas",
                             mode="lines+markers", line=dict(color="gray", dash="dash")))
    fig.update_xaxes(title_text="Lipatan (makin besar = periode makin baru)", dtick=1)
    fig.update_yaxes(title_text="Akurasi", tickformat=".0%")
    return rapikan(fig, "Akurasi per lipatan time-series CV", 380)


def fig_confusion():
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(MODELS), horizontal_spacing=0.08)
    label = ["Naik", "Turun"]
    for i, (nama, p) in enumerate(PRED_TEST.items(), start=1):
        cm = confusion_matrix(y_test, p, labels=label)
        persen_cm = cm / cm.sum(axis=1, keepdims=True) * 100
        teks = [[f"{cm[a, b]}<br>({persen_cm[a, b]:.0f}%)" for b in range(2)] for a in range(2)]
        fig.add_trace(go.Heatmap(z=cm, x=["Pred. Naik", "Pred. Turun"], y=["Aktual Naik", "Aktual Turun"], text=teks,
                                 texttemplate="%{text}", colorscale="Blues", showscale=False), 1, i)
        fig.update_yaxes(autorange="reversed", row=1, col=i)
    return rapikan(fig, "Confusion matrix data uji (persen = per baris aktual)", 360, hover="closest")


def fig_roc():
    fig = go.Figure()
    for nama in MODELS:
        fpr, tpr, _ = roc_curve(y_test_bin, PROBA_TEST[nama])
        auc = TABEL.set_index("Model").loc[nama, "ROC-AUC"]
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{nama} (AUC {auc:.3f})", line=dict(color=WARNA[nama])))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Acak (AUC 0,5)", line=dict(color="gray", dash="dash")))
    fig.update_xaxes(title_text="False positive rate")
    fig.update_yaxes(title_text="True positive rate")
    return rapikan(fig, "Kurva ROC data uji", 420, hover="closest")


def fig_rolling():
    fig = go.Figure()
    for nama in MODELS:
        fig.add_trace(go.Scatter(x=ROLLING_AKURASI["Date"], y=ROLLING_AKURASI[nama], name=nama,
                                 line=dict(color=WARNA[nama])))
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig.update_yaxes(title_text="Akurasi", tickformat=".0%")
    return rapikan(fig, f"Akurasi bergulir {JENDELA_ROLLING} hari pada periode uji (stabil atau tidak?)", 380)


def fig_nilai_k():
    fig = go.Figure(go.Scatter(x=NILAI_K, y=SKOR_K, mode="lines+markers", line=dict(color=WARNA["KNN"]), name="Akurasi CV"))
    fig.add_vline(x=5, line_dash="dash", line_color="gray", annotation_text="k = 5 (dipakai)")
    fig.update_xaxes(title_text="Nilai k (jumlah tetangga)")
    fig.update_yaxes(title_text="Akurasi CV waktu 5-fold", tickformat=".1%")
    return rapikan(fig, "Pengaruh nilai k pada KNN", 380, hover="closest")


def fig_koefisien():
    k = KOEF_LR.sort_values()
    fig = go.Figure(go.Bar(x=k.values, y=k.index, orientation="h",
                           marker_color=[WARNA["naik"] if v > 0 else WARNA["turun"] for v in k.values]))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_xaxes(title_text="Koefisien (fitur terstandar)")
    return rapikan(fig, "Koefisien Logistic Regression (hijau: mendorong naik)", 420, hover="closest")


def fig_importance():
    urut = IMPORTANCE_RF.sort_values().index
    fig = go.Figure()
    fig.add_trace(go.Bar(y=urut, x=IMPORTANCE_RF[urut], orientation="h", name="RF: impurity (data latih)",
                         marker_color=WARNA["Random Forest"]))
    for nama in MODELS:
        fig.add_trace(go.Bar(y=urut, x=PERM_IMP.loc[urut, nama], orientation="h", name=f"{SINGKAT[nama]}: permutation (data uji)",
                             marker_color=WARNA[nama], opacity=0.55))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Kepentingan (permutation = penurunan akurasi jika fitur diacak)")
    return rapikan(fig, "Kepentingan fitur", 560, hover="closest")


def fig_equity(nama, ambang=0.5, biaya_bps=0.0, mode="Long/Flat"):
    r_s, pos = backtest(nama, ambang, biaya_bps, mode)
    tanggal = uji["Date"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=tanggal, y=(1 + RET_BESOK_UJI).cumprod() * 100, name="Buy & Hold",
                             line=dict(color=WARNA["emas"], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=tanggal, y=(1 + r_s).cumprod() * 100, name=f"Strategi {nama}",
                             line=dict(color=WARNA[nama], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=tanggal, y=pos, name="Posisi", line=dict(color="gray", shape="hv"),
                             showlegend=False), 2, 1)
    fig.update_yaxes(title_text="Nilai (awal = 100)", row=1, col=1)
    fig.update_yaxes(title_text="Posisi", tickvals=[-1, 0, 1], ticktext=["Short", "Kas", "Long"], row=2, col=1)
    return rapikan(fig, f"Simulasi modal 100 pada periode uji — {nama}, {mode}, ambang {ambang:.2f}, biaya {biaya_bps:.0f} bps", 520)


def fig_konteks(tgl):
    t = pd.Timestamp(tgl)
    p = PASAR[(PASAR["Date"] >= t - pd.Timedelta(days=60)) & (PASAR["Date"] <= t + pd.Timedelta(days=20))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["Date"], y=p["Close"], name="Close", line=dict(color=WARNA["emas"], width=2)))
    fig.add_trace(go.Scatter(x=p["Date"], y=p["MA20"], name="MA20", line=dict(color="#4C72B0", width=1)))
    fig.add_vline(x=t, line_color="black", line_dash="dash")
    fig.add_annotation(x=t, y=1, yref="paper", text="tanggal dipilih", showarrow=False, xanchor="left")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return rapikan(fig, "Harga di sekitar tanggal yang dipilih", 330)

# ## 11. Fungsi prediksi, simulasi, dan validasi perhitungan
#
# - **Prediksi per tanggal**: memakai fitur yang benar-benar tersedia pada tanggal itu.
# - **Prediksi hari bursa berikutnya**: memakai baris data terakhir yang nyata (belum ada jawabannya).
# - **Simulasi Monte Carlo**: rentang harga yang *mungkin* terjadi N hari ke depan, dengan mengambil ulang (bootstrap)
#   return harian 1 tahun terakhir. Ini skenario risiko, **bukan** ramalan.
#
# > Catatan perubahan: versi sebelumnya membuat "fitur masa depan" dari harga karangan (rata-rata return 20 hari,
# > High/Low ±0,5%, volume rata-rata), lalu memprediksi di atasnya secara berantai. Fitur buatan seperti itu tidak pernah
# > terjadi di pasar, sehingga prediksinya tidak bermakna. Karena itu bagian tersebut diganti dengan prediksi satu hari
# > ke depan dari data nyata + simulasi Monte Carlo yang jujur tentang ketidakpastian.

SEMUA["tgl"] = SEMUA["Date"].dt.strftime("%Y-%m-%d")
TGL_LATIH = set(latih["Date"].dt.strftime("%Y-%m-%d"))
TGL_UJI_SET = set(uji["Date"].dt.strftime("%Y-%m-%d"))


def _label_tanggal(t):
    if t in TGL_LATIH:
        return f"{t}  (data latih)"
    if t in TGL_UJI_SET:
        return f"{t}  (data uji)"
    return f"{t}  (terbaru, belum ada jawaban)"


PILIHAN_TANGGAL = [(_label_tanggal(t), t) for t in SEMUA["tgl"][::-1]]


def _proba_naik(nama, fitur_df):
    model = MODELS[nama]
    return model.predict_proba(fitur_df[FITUR])[:, list(model.classes_).index("Naik")]


def _persentil(fitur, nilai):
    return stats.percentileofscore(X_train[fitur], nilai)


def prediksi_tanggal(nama_model, tgl):
    baris = SEMUA[SEMUA["tgl"] == tgl]
    if baris.empty:
        raise gr.Error("Tanggal tidak ditemukan.")
    r = baris.iloc[[0]]
    p_naik = float(_proba_naik(nama_model, r)[0])
    arah = "NAIK 📈" if p_naik >= 0.5 else "TURUN 📉"
    keyakinan = abs(p_naik - 0.5) * 2
    tingkat = "rendah" if keyakinan < 0.1 else ("sedang" if keyakinan < 0.3 else "tinggi")

    teks = (f"## {nama_model}: hari bursa berikutnya **{arah}**\n"
            f"Probabilitas naik **{p_naik:.1%}** · tingkat keyakinan **{tingkat}**\n\n"
            f"Harga penutupan {tgl}: **{r['Close'].iloc[0]:,.1f}** USD/oz")
    aktual = r["target"].iloc[0]
    if isinstance(aktual, str):
        benar = (aktual == "Naik") == (p_naik >= 0.5)
        teks += (f"\n\nKenyataan hari berikutnya: **{aktual}** ({r['ret_besok'].iloc[0] * 100:+.2f}%) "
                 f"{'✅ prediksi benar' if benar else '❌ prediksi salah'}")
        if tgl in TGL_LATIH:
            teks += "\n\n> ⚠️ Tanggal ini termasuk **data latih**, jadi model sudah pernah \"melihat\" jawabannya."
    else:
        teks += "\n\nKenyataan hari berikutnya: *belum ada (hari terakhir di data)*"

    banding = []
    for n in MODELS:
        pn = float(_proba_naik(n, r)[0])
        banding.append({"Model": n, "Prob. Naik": f"{pn:.1%}", "Prediksi": "Naik" if pn >= 0.5 else "Turun",
                        "Akurasi data uji": f"{TABEL.set_index('Model').loc[n, 'Akurasi (data uji)']:.1%}"})
    suara_naik = sum(b["Prediksi"] == "Naik" for b in banding)
    teks += f"\n\n**Konsensus 3 model:** {suara_naik} memilih Naik, {3 - suara_naik} memilih Turun."

    rinci = pd.DataFrame({
        "Fitur": FITUR,
        "Nilai": [round(float(r[f].iloc[0]), 3) for f in FITUR],
        "Persentil": [f"{_persentil(f, float(r[f].iloc[0])):.0f}" for f in FITUR],
        "Arti": [PENJELASAN[f] for f in FITUR],
    })
    return teks, {"Naik": p_naik, "Turun": 1 - p_naik}, pd.DataFrame(banding), rinci, fig_konteks(tgl)


# --- prediksi untuk hari bursa berikutnya dari data nyata terakhir ---
BARIS_TERAKHIR = SEMUA.iloc[[-1]]
TGL_TERAKHIR = BARIS_TERAKHIR["Date"].iloc[0]
TGL_BERIKUTNYA = pd.bdate_range(TGL_TERAKHIR + pd.Timedelta(days=1), periods=1)[0]
PRED_BESOK = []
for _n in MODELS:
    _p = float(_proba_naik(_n, BARIS_TERAKHIR)[0])
    PRED_BESOK.append({"Model": _n, "Prob. Naik": _p, "Prediksi": "Naik" if _p >= 0.5 else "Turun"})
PRED_BESOK = pd.DataFrame(PRED_BESOK)
SUARA_NAIK = int((PRED_BESOK["Prediksi"] == "Naik").sum())


def simulasi_mc(n_hari=20, n_sim=2000, jendela=252, seed=42):
    r = np.log(data["Close"]).diff().dropna().tail(int(jendela)).values
    rng = np.random.default_rng(int(seed))
    sampel = rng.choice(r, size=(int(n_sim), int(n_hari)), replace=True)
    harga0 = data["Close"].iloc[-1]
    jalur = harga0 * np.exp(np.cumsum(sampel, axis=1))
    tanggal = pd.bdate_range(TGL_TERAKHIR + pd.Timedelta(days=1), periods=int(n_hari))
    pct = np.percentile(jalur, [5, 25, 50, 75, 95], axis=0)

    hist = PASAR.tail(120)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Close"], name="Harga aktual", line=dict(color="black", width=1.8)))
    for i in range(min(25, int(n_sim))):
        fig.add_trace(go.Scatter(x=tanggal, y=jalur[i], mode="lines", line=dict(color="rgba(201,162,39,.25)", width=1),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tanggal, y=pct[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tanggal, y=pct[0], fill="tonexty", fillcolor="rgba(76,114,176,.15)", line=dict(width=0),
                             name="Rentang 90% (P5–P95)"))
    fig.add_trace(go.Scatter(x=tanggal, y=pct[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tanggal, y=pct[1], fill="tonexty", fillcolor="rgba(76,114,176,.30)", line=dict(width=0),
                             name="Rentang 50% (P25–P75)"))
    fig.add_trace(go.Scatter(x=tanggal, y=pct[2], name="Median simulasi", line=dict(color="#4C72B0", width=2)))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text="USD/oz")
    rapikan(fig, f"Simulasi Monte Carlo {int(n_sim):,} jalur × {int(n_hari)} hari bursa (bootstrap return {int(jendela)} hari terakhir)", 480)

    tabel = pd.DataFrame({
        "Tanggal": tanggal.strftime("%Y-%m-%d"),
        "P5 (pesimis)": pct[0].round(1), "P25": pct[1].round(1), "Median": pct[2].round(1),
        "P75": pct[3].round(1), "P95 (optimis)": pct[4].round(1),
        "Peluang di atas harga sekarang": [f"{v:.1%}" for v in (jalur > harga0).mean(axis=0)],
    })
    akhir = jalur[:, -1]
    ringkas = (f"Harga terakhir **{harga0:,.1f}** ({TGL_TERAKHIR.date()}). Setelah **{int(n_hari)} hari bursa**, "
               f"90% simulasi berada di **{np.percentile(akhir, 5):,.0f} – {np.percentile(akhir, 95):,.0f}** USD/oz "
               f"(median {np.median(akhir):,.0f}). Peluang harga lebih tinggi dari sekarang: **{(akhir > harga0).mean():.1%}**. "
               f"Peluang turun lebih dari 5%: **{(akhir < harga0 * 0.95).mean():.1%}**; naik lebih dari 5%: "
               f"**{(akhir > harga0 * 1.05).mean():.1%}**.")
    return fig, tabel, ringkas


# --- validasi: hitung ulang fitur secara manual (loop Python biasa, tanpa rolling pandas) ---
def validasi_fitur(tgl):
    t = pd.Timestamp(tgl)
    i = int(data.index[data["Date"] == t][0])
    C, O, H, L, V = (data[k].tolist() for k in ("Close", "Open", "High", "Low", "Volume"))
    sis = SEMUA[SEMUA["tgl"] == tgl].iloc[0]
    hasil = []

    def tambah(nama, rumus, hitungan, manual):
        hasil.append({"Fitur": nama, "Rumus": rumus, "Perhitungan manual": hitungan, "Hasil manual": round(manual, 6),
                      "Hasil sistem": round(float(sis[nama]), 6), "Selisih": f"{abs(manual - float(sis[nama])):.2e}"})

    for n, nama in ((1, "ret_1d"), (5, "ret_5d"), (10, "ret_10d")):
        m = (C[i] - C[i - n]) / C[i - n] * 100
        tambah(nama, f"(C_t − C_t-{n}) / C_t-{n} × 100", f"({C[i]:.2f} − {C[i - n]:.2f}) / {C[i - n]:.2f} × 100", m)
    for n, nama in ((5, "rasio_ma5"), (20, "rasio_ma20")):
        ma = sum(C[i - n + 1:i + 1]) / n
        tambah(nama, f"(C_t / MA{n} − 1) × 100", f"MA{n} = {sum(C[i - n + 1:i + 1]):.2f} / {n} = {ma:.2f}; ({C[i]:.2f} / {ma:.2f} − 1) × 100",
               (C[i] / ma - 1) * 100)
    r = [(C[j] - C[j - 1]) / C[j - 1] for j in range(i - 9, i + 1)]
    rata = sum(r) / 10
    sd = (sum((x - rata) ** 2 for x in r) / 9) ** 0.5
    tambah("volatilitas_10d", "simpangan baku sampel 10 return harian × 100",
           f"rata-rata = {rata * 100:.4f}%; s = √(Σ(r − r̄)² / 9) = {sd * 100:.4f}%", sd * 100)
    tambah("rentang_harian", "(High − Low) / Close × 100", f"({H[i]:.2f} − {L[i]:.2f}) / {C[i]:.2f} × 100",
           (H[i] - L[i]) / C[i] * 100)
    tambah("gap_buka", "(Open_t / C_t-1 − 1) × 100", f"({O[i]:.2f} / {C[i - 1]:.2f} − 1) × 100", (O[i] / C[i - 1] - 1) * 100)
    rv = sum(V[i - 19:i + 1]) / 20
    tambah("rasio_volume", "Volume_t / rata-rata volume 20 hari", f"{V[i]:,.0f} / {rv:,.1f}", V[i] / rv)
    dlt = [C[j] - C[j - 1] for j in range(i - 13, i + 1)]
    g = sum(max(x, 0) for x in dlt) / 14
    l = sum(max(-x, 0) for x in dlt) / 14
    rsi = 100 - 100 / (1 + g / l) if l > 0 else 100.0
    tambah("rsi_14", "100 − 100 / (1 + rata-rata naik / rata-rata turun), 14 hari",
           f"naik = {g:.4f}, turun = {l:.4f}, RS = {g / l if l else float('inf'):.4f}", rsi)
    tabel = pd.DataFrame(hasil)
    maks = max(float(s) for s in tabel["Selisih"])
    status = (f"✅ Semua {len(tabel)} fitur pada {tgl} cocok (selisih maksimum {maks:.1e}, hanya pembulatan komputer)."
              if maks < 1e-6 else f"⚠️ Ada selisih hingga {maks:.2e}. Periksa rumus.")
    return status, tabel


def _validasi_metrik():
    baris = []
    for nama, p in PRED_TEST.items():
        cm = confusion_matrix(y_test, p, labels=["Naik", "Turun"])
        tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        acc, pre, rec = (tp + tn) / cm.sum(), tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0
        f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
        sk = TABEL.set_index("Model").loc[nama]
        baris.append({"Model": nama, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
                      "Akurasi manual (TP+TN)/N": round(acc, 4), "Akurasi sklearn": round(sk["Akurasi (data uji)"], 4),
                      "Presisi manual TP/(TP+FP)": round(pre, 4), "Presisi sklearn": round(sk["Presisi (naik)"], 4),
                      "Recall manual TP/(TP+FN)": round(rec, 4), "Recall sklearn": round(sk["Recall (naik)"], 4),
                      "F1 manual": round(f1, 4), "F1 sklearn": round(sk["F1 (naik)"], 4)})
    return pd.DataFrame(baris)


VALIDASI_METRIK = _validasi_metrik()
_kpi_manual = (data["Close"].iloc[-1] / data["Close"].iloc[0] - 1)
VALIDASI_KPI = pd.DataFrame([
    {"KPI": "Return total 5 tahun", "Manual": f"{data['Close'].iloc[-1]:,.2f} / {data['Close'].iloc[0]:,.2f} − 1 = {_kpi_manual:.4%}",
     "Sistem": f"{KPI_SEMUA['Return total']:.4%}"},
    {"KPI": "Volatilitas tahunan", "Manual": f"std harian {PASAR['ret'].std():.6f} × √252 = {PASAR['ret'].std() * np.sqrt(252):.4%}",
     "Sistem": f"{KPI_SEMUA['Volatilitas tahunan']:.4%}"},
    {"KPI": "Maximum drawdown", "Manual": f"min(C / max_kumulatif(C) − 1) = {(PASAR['Close'] / PASAR['Close'].cummax() - 1).min():.4%}",
     "Sistem": f"{KPI_SEMUA['Max drawdown']:.4%}"},
])


def prediksi_banyak(file, nama_model):
    if file is None:
        raise gr.Error("Silakan upload file CSV terlebih dahulu.")
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    perlu = ["Date", "Open", "High", "Low", "Close", "Volume"]
    kurang = [c for c in perlu if c not in df.columns]
    if kurang:
        raise gr.Error(f"Kolom berikut tidak ada di CSV: {', '.join(kurang)}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in perlu[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=perlu).drop_duplicates("Date")
    if len(df) < 25:
        raise gr.Error("Minimal 25 baris data harian diperlukan (fitur memakai rata-rata 20 hari).")

    f = buat_fitur(df)
    f[FITUR] = f[FITUR].replace([np.inf, -np.inf], np.nan)
    f = f.dropna(subset=FITUR)
    if f.empty:
        raise gr.Error("Data tidak cukup untuk menghitung fitur.")
    hasil = f[["Date", "Close"]].copy()
    hasil["prob_naik"] = _proba_naik(nama_model, f).round(4)
    hasil["prediksi_besok"] = np.where(hasil["prob_naik"] >= 0.5, "Naik", "Turun")
    hasil["aktual_besok"] = f["target"].fillna("-")
    hasil["benar"] = np.where(hasil["aktual_besok"] == "-", "-",
                              np.where(hasil["prediksi_besok"] == hasil["aktual_besok"], "✅", "❌"))

    ada = hasil["aktual_besok"] != "-"
    overlap = hasil["Date"].isin(latih["Date"]).sum()
    ringkas = f"**{len(hasil)}** hari diprediksi dengan **{nama_model}**: {(hasil['prediksi_besok'] == 'Naik').sum()} Naik, " \
              f"{(hasil['prediksi_besok'] == 'Turun').sum()} Turun."
    if ada.any():
        ringkas += f" Akurasi pada {int(ada.sum())} hari yang sudah ada jawabannya: **{(hasil.loc[ada, 'benar'] == '✅').mean():.1%}**."
    if overlap:
        ringkas += f"\n\n> ⚠️ {overlap} hari termasuk periode data latih, jadi akurasinya terlalu optimis."

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hasil["Date"], y=hasil["Close"], name="Close", line=dict(color="gray", width=1.2)))
    for arah, warna, simbol in (("Naik", WARNA["naik"], "triangle-up"), ("Turun", WARNA["turun"], "triangle-down")):
        s = hasil[hasil["prediksi_besok"] == arah]
        fig.add_trace(go.Scatter(x=s["Date"], y=s["Close"], mode="markers", name=f"Prediksi {arah}",
                                 marker=dict(color=warna, symbol=simbol, size=9)))
    rapikan(fig, "Prediksi arah per tanggal pada file yang di-upload", 400, hover="closest")

    hasil["Date"] = hasil["Date"].dt.strftime("%Y-%m-%d")
    out_path = "hasil_prediksi.csv"
    hasil.to_csv(out_path, index=False)
    return ringkas, fig, hasil, out_path


def ekspor_data_bersih():
    path = "data_emas_bersih_dengan_fitur.csv"
    SEMUA.drop(columns=["tgl"]).to_csv(path, index=False)
    return path


def lihat_data(awal, akhir):
    try:
        a, b = pd.to_datetime(awal), pd.to_datetime(akhir)
    except Exception:
        raise gr.Error("Format tanggal harus YYYY-MM-DD.")
    hasil = data[(data["Date"] >= a) & (data["Date"] <= b)].copy()
    hasil["Date"] = hasil["Date"].dt.strftime("%Y-%m-%d")
    return hasil.round(2), f"{len(hasil)} baris ditampilkan."


# contoh CSV untuk tab prediksi banyak (60 hari terakhir, format sama seperti Yahoo Finance)
data.tail(60).to_csv("contoh_data.csv", index=False)
print("Prediksi hari bursa berikutnya", TGL_BERIKUTNYA.date(), "dari data", TGL_TERAKHIR.date())
PRED_BESOK

# ## 12. Kalkulator investasi emas (Rupiah per gram)
#
# Mengubah harga USD/troy ounce menjadi **Rupiah per gram** (1 troy ounce = 31,1035 gram) dan menghitung hasil
# investasi: **sekali beli** (lump sum) atau **rutin bulanan** (DCA, *dollar cost averaging*).
# Kurs USD/IDR historis diambil otomatis dari Yahoo Finance (`IDR=X`). Jika gagal (tanpa internet), pakai kurs tetap
# yang bisa diisi sendiri di dashboard.
# Catatan: ini harga emas dunia; harga emas batangan di toko (Antam, dll.) lebih mahal karena ada margin dan pajak,
# yang bisa didekati dengan kolom *spread*.

GRAM_PER_OZ = 31.1034768
KURS_DEFAULT = 16000.0
KURS_HIST = None
try:
    import yfinance as yf
    _k = yf.download("IDR=X", start=str(data["Date"].min().date()), progress=False, auto_adjust=False)
    if isinstance(_k.columns, pd.MultiIndex):
        _k.columns = _k.columns.get_level_values(0)
    _k = _k["Close"].dropna() if len(_k) else pd.Series(dtype=float)
    _k = _k[(_k > 5000) & (_k < 50000)]        # buang data kurs yang jelas salah
    if len(_k) > 100:
        _k.index = pd.to_datetime(_k.index).tz_localize(None).normalize()
        KURS_HIST = _k.sort_index()
except Exception as e:
    print("Kurs historis tidak tersedia:", e)

KURS_TERAKHIR = float(KURS_HIST.iloc[-1]) if KURS_HIST is not None else KURS_DEFAULT
OPSI_KURS = (["Historis (Yahoo IDR=X)", "Tetap (isi manual)"] if KURS_HIST is not None else ["Tetap (isi manual)"])
print("Kurs historis:", "tersedia" if KURS_HIST is not None else "tidak tersedia, pakai kurs manual",
      "| kurs terakhir:", f"{KURS_TERAKHIR:,.0f}")


def rupiah(x):
    return ("-Rp" if x < 0 else "Rp") + f"{abs(x):,.0f}".replace(",", ".")


def kurs_untuk(tanggal, mode_kurs, kurs_manual):
    if mode_kurs.startswith("Historis") and KURS_HIST is not None:
        k = KURS_HIST.reindex(pd.DatetimeIndex(tanggal).normalize(), method="ffill")
        return k.bfill().fillna(KURS_HIST.iloc[0]).values
    return np.full(len(tanggal), float(kurs_manual))


def harga_gram_rp(mode_kurs="Tetap (isi manual)", kurs_manual=KURS_TERAKHIR):
    k = kurs_untuk(PASAR["Date"], mode_kurs, kurs_manual)
    return PASAR["Close"].values * k / GRAM_PER_OZ


HARGA_GRAM_TERAKHIR = float(harga_gram_rp(OPSI_KURS[0], KURS_TERAKHIR)[-1])


def kalkulator(jenis, nominal, tgl_mulai, mode_kurs, kurs_manual, spread_persen):
    try:
        mulai = pd.to_datetime(tgl_mulai)
    except Exception:
        raise gr.Error("Format tanggal harus YYYY-MM-DD.")
    if not nominal or nominal <= 0:
        raise gr.Error("Nominal harus lebih dari 0.")
    p = PASAR.loc[PASAR["Date"] >= mulai, ["Date", "Close"]].reset_index(drop=True)
    if len(p) < 2:
        raise gr.Error(f"Tanggal mulai harus sebelum {PASAR['Date'].iloc[-2].date()}.")
    kurs = kurs_untuk(p["Date"], mode_kurs, kurs_manual or KURS_TERAKHIR)
    gram_rp = p["Close"].values * kurs / GRAM_PER_OZ
    faktor = 1 - (spread_persen or 0) / 100

    if jenis.startswith("Sekali"):
        beli = np.zeros(len(p)); beli[0] = nominal
    else:
        bulan = p["Date"].dt.to_period("M")
        beli = np.where(bulan != bulan.shift(1), nominal, 0.0)
    gram_dibeli = beli * faktor / gram_rp
    gram = np.cumsum(gram_dibeli)
    modal = np.cumsum(beli)
    nilai = gram * gram_rp

    total_modal, nilai_akhir, total_gram = modal[-1], nilai[-1], gram[-1]
    untung = nilai_akhir - total_modal
    tahun = (p["Date"].iloc[-1] - p["Date"].iloc[0]).days / 365.25
    cagr = (nilai_akhir / total_modal) ** (1 / tahun) - 1 if jenis.startswith("Sekali") and tahun >= 0.9 else np.nan
    nilai_puncak = pd.Series(nilai / modal)
    dd = (nilai_puncak / nilai_puncak.cummax() - 1).min()

    kartu_html = [
        kartu("Total modal", rupiah(total_modal), f"{int((beli > 0).sum())} kali beli"),
        kartu("Nilai sekarang", rupiah(nilai_akhir), f"per {p['Date'].iloc[-1].date()}"),
        kartu("Untung / rugi", rupiah(untung), persen(untung / total_modal, 2, True), _kelas(untung)),
        kartu("Emas dimiliki", f"{total_gram:,.3f} g".replace(",", "X").replace(".", ",").replace("X", "."),
              f"harga beli rata-rata {rupiah(total_modal / total_gram)}/g"),
        kartu("Harga sekarang", rupiah(gram_rp[-1]) + "/g", f"kurs {kurs[-1]:,.0f}".replace(",", ".")),
        kartu("CAGR" if not np.isnan(cagr) else "Penurunan terdalam",
              persen(cagr, 1, True) if not np.isnan(cagr) else persen(dd, 1),
              "per tahun" if not np.isnan(cagr) else "nilai portofolio dari puncak",
              _kelas(cagr) if not np.isnan(cagr) else "neg"),
    ]
    html = f'<div class="kpi-grid">{"".join(kartu_html)}</div>'

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["Date"], y=modal, name="Modal disetor", line=dict(color="gray", shape="hv", dash="dash")))
    fig.add_trace(go.Scatter(x=p["Date"], y=nilai, name="Nilai emas", line=dict(color=WARNA["emas"], width=2.2),
                             fill="tonexty", fillcolor="rgba(201,162,39,.15)"))
    fig.update_yaxes(title_text="Rupiah", tickformat=",.0f")
    rapikan(fig, f"Pertumbuhan investasi — {jenis}", 420)

    i_beli = np.flatnonzero(beli)
    transaksi = pd.DataFrame({
        "Tanggal": p["Date"].iloc[i_beli].dt.strftime("%Y-%m-%d").values,
        "Harga emas (USD/oz)": p["Close"].iloc[i_beli].round(1).values,
        "Kurs": kurs[i_beli].round(0),
        "Harga (Rp/gram)": [rupiah(v) for v in gram_rp[i_beli]],
        "Gram dibeli": gram_dibeli[i_beli].round(4),
        "Total gram": gram[i_beli].round(4),
        "Nilai saat itu": [rupiah(v) for v in nilai[i_beli]],
    })
    ringkas = (f"Investasi **{rupiah(total_modal)}** sejak **{p['Date'].iloc[0].date()}** "
               f"({'sekali beli' if jenis.startswith('Sekali') else f'{len(i_beli)} kali beli bulanan'}) "
               f"sekarang bernilai **{rupiah(nilai_akhir)}**, {'untung' if untung >= 0 else 'rugi'} "
               f"**{rupiah(abs(untung))} ({persen(untung / total_modal, 1, True)})**. "
               f"Kurs: {'historis per tanggal' if mode_kurs.startswith('Historis') else f'tetap {kurs_manual:,.0f}'.replace(',', '.')}"
               f"{'' if not spread_persen else f'; spread/biaya beli {spread_persen}% sudah dipotong'}.")
    return html, ringkas, fig, transaksi


def bandingkan_cara(nominal_bulanan, tgl_mulai, mode_kurs, kurs_manual, spread_persen):
    """Lump sum vs DCA dengan total modal yang sama."""
    _, _, _, trx = kalkulator("Rutin bulanan", nominal_bulanan, tgl_mulai, mode_kurs, kurs_manual, spread_persen)
    total = nominal_bulanan * len(trx)
    h1, _, f1, _ = kalkulator("Sekali beli", total, tgl_mulai, mode_kurs, kurs_manual, spread_persen)
    h2, _, f2, _ = kalkulator("Rutin bulanan", nominal_bulanan, tgl_mulai, mode_kurs, kurs_manual, spread_persen)
    fig = go.Figure()
    for f, nama, w in ((f1, "Sekali beli di awal", WARNA["emas"]), (f2, "Rutin bulanan (DCA)", "#4C72B0")):
        tr = f.data[1]
        fig.add_trace(go.Scatter(x=tr.x, y=tr.y, name=nama, line=dict(color=w, width=2)))
    fig.add_trace(go.Scatter(x=f2.data[0].x, y=f2.data[0].y, name="Modal DCA disetor",
                             line=dict(color="gray", dash="dash", shape="hv")))
    fig.update_yaxes(title_text="Rupiah", tickformat=",.0f")
    rapikan(fig, f"Sekali beli vs rutin bulanan (total modal sama: {rupiah(total)})", 420)
    return fig

# ## 13. Temuan utama untuk halaman Ringkasan

_tb = TABEL.set_index("Model")
_akurasi_terbaik = _tb.loc[MODEL_TERBAIK, "Akurasi (data uji)"]
_p_terbaik = _tb.loc[MODEL_TERBAIK, "p-value vs baseline"]
_signifikan = [m for m in MODELS if _tb.loc[m, "p-value vs baseline"] < 0.05]
_strategi_unggul = [m for m in MODELS if KINERJA_MODEL[m]["Sharpe"] > KINERJA_BH["Sharpe"]]
_strategi_return = [m for m in MODELS if KINERJA_MODEL[m]["Return total"] > KINERJA_BH["Return total"]]

TEMUAN_UTAMA = [
    f"Harga emas {persen(KPI_SEMUA['Return total'], 1, True)} dalam ~5 tahun "
    f"({KPI_SEMUA['Harga awal']:,.0f} → {KPI_SEMUA['Harga akhir']:,.0f} USD/oz), CAGR {persen(KPI_SEMUA['CAGR'], 1, True)}.",
    f"Risiko: volatilitas tahunan {persen(KPI_SEMUA['Volatilitas tahunan'], 1)}, drawdown terdalam {persen(KPI_SEMUA['Max drawdown'], 1)}, "
    f"VaR 95% harian {persen(KPI_SEMUA['VaR 95%'])}.",
    f"Model terbaik di data uji: **{MODEL_TERBAIK}** ({_akurasi_terbaik:.1%}) vs baseline {AKURASI_MAYORITAS:.1%}"
    + (" — perbedaannya signifikan secara statistik." if _p_terbaik < 0.05 else " — perbedaannya belum signifikan secara statistik."),
    f"Backtest periode uji: buy & hold {persen(KINERJA_BH['Return total'], 1, True)}; strategi terbaik "
    f"{max(MODELS, key=lambda m: KINERJA_MODEL[m]['Return total'])} "
    f"{persen(max(KINERJA_MODEL[m]['Return total'] for m in MODELS), 1, True)}.",
    "Kesimpulan jujur: prediksi arah harian emas hanya sedikit lebih baik dari menebak — dashboard ini alat analisis, bukan saran investasi.",
]

print("\n".join(TEMUAN_UTAMA))

# ## 14. Tampilan dashboard

CSS = """
.gradio-container {max-width: 1320px !important; margin: auto}
.banner {background: linear-gradient(120deg, #5c4500 0%, #a8841a 45%, #e3c25a 100%); color: #fff;
         padding: 22px 28px; border-radius: 16px; box-shadow: 0 4px 18px rgba(120, 90, 0, .25)}
.banner h1 {color: #fff !important; margin: 0 0 6px 0; font-size: 28px; letter-spacing: .2px}
.banner b {color: #fff !important}
.banner p {color: #fff8df !important; margin: 0; font-size: 14px; line-height: 1.5}
.banner .chip {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
               padding: 2px 10px; border-radius: 999px; font-size: 12px; margin: 8px 6px 0 0}
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 6px 0}
.kpi {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 14px;
      background: var(--block-background-fill); border-top: 4px solid #C9A227}
.kpi .lbl {font-size: 11px; color: var(--body-text-color-subdued); text-transform: uppercase; letter-spacing: .05em}
.kpi .val {font-size: 21px; font-weight: 700; color: var(--body-text-color); margin-top: 4px}
.kpi .sub {font-size: 12px; margin-top: 2px; color: var(--body-text-color-subdued)}
.pos {color: #2E8B57 !important} .neg {color: #C44E52 !important}
.flow {display: flex; flex-wrap: wrap; gap: 6px; align-items: stretch; margin: 8px 0}
.flow .step {flex: 1 1 150px; border: 2px solid #C9A227; border-radius: 12px; padding: 10px 12px;
             background: var(--block-background-fill); font-size: 13px; color: var(--body-text-color)}
.flow .step b {display: block; margin-bottom: 4px; font-size: 14px}
.flow .arrow {align-self: center; font-size: 22px; color: #C9A227}
.layer {border-radius: 12px; padding: 12px 16px; margin-bottom: 10px; border: 1px solid var(--border-color-primary);
        border-left: 7px solid; background: var(--block-background-fill); color: var(--body-text-color); font-size: 13px}
.layer b {font-size: 15px}
.catatan {border-left: 4px solid #C9A227; padding: 10px 14px; background: var(--block-background-fill);
          border-radius: 8px; margin: 6px 0; font-size: 13px; color: var(--body-text-color)}
.pred-card {border-radius: 14px; padding: 16px; border: 1px solid var(--border-color-primary);
            background: var(--block-background-fill); color: var(--body-text-color)}
.footer {text-align: center; font-size: 12px; color: var(--body-text-color-subdued); padding: 10px}
"""


def kartu(label, nilai, sub="", kelas=""):
    return (f'<div class="kpi"><div class="lbl">{label}</div><div class="val {kelas}">{nilai}</div>'
            f'<div class="sub">{sub}</div></div>')


def _kelas(x):
    return "pos" if x > 0 else ("neg" if x < 0 else "")


def html_kpi_ringkas():
    c = PASAR["Close"]
    tgl = PASAR["Date"]
    def ubah(offset):
        dasar = c[tgl <= tgl.iloc[-1] - offset]
        return c.iloc[-1] / dasar.iloc[-1] - 1 if len(dasar) else np.nan
    d1 = c.iloc[-1] / c.iloc[-2] - 1
    m1, ytd = ubah(pd.DateOffset(months=1)), hitung_kpi(potong_periode(PASAR, "YTD"))["Return total"]
    y1 = KPI_1TH["Return total"]
    isi = [
        kartu("Harga terakhir", f"{c.iloc[-1]:,.1f}", f"USD/oz · {tgl.iloc[-1].date()}"),
        kartu("1 hari", persen(d1, 2, True), "vs penutupan sebelumnya", _kelas(d1)),
        kartu("1 bulan", persen(m1, 2, True), "perubahan harga", _kelas(m1)),
        kartu("Year-to-date", persen(ytd, 2, True), f"sejak awal {tgl.iloc[-1].year}", _kelas(ytd)),
        kartu("1 tahun", persen(y1, 2, True), "perubahan harga", _kelas(y1)),
        kartu("Volatilitas 1 th", persen(KPI_1TH["Volatilitas tahunan"], 1), "disetahunkan"),
        kartu("Max drawdown 1 th", persen(KPI_1TH["Max drawdown"], 1), f"dasar {KPI_1TH['Dasar drawdown']}", "neg"),
        kartu("Sharpe 1 th", f"{KPI_1TH['Sharpe']:.2f}", "rf = 0"),
        kartu("Harga per gram", rupiah(HARGA_GRAM_TERAKHIR), f"kurs {KURS_TERAKHIR:,.0f}".replace(",", ".")
              + (" (Yahoo)" if KURS_HIST is not None else " (asumsi)")),
    ]
    return f'<div class="kpi-grid">{"".join(isi)}</div>'


def html_kpi_periode(periode):
    k = hitung_kpi(potong_periode(PASAR, periode))
    isi = [
        kartu("Return total", persen(k["Return total"], 2, True), f"{k['Awal']} → {k['Akhir']}", _kelas(k["Return total"])),
        kartu("CAGR", persen(k["CAGR"], 1, True) if not np.isnan(k["CAGR"]) else "-", "pertumbuhan per tahun"),
        kartu("Volatilitas", persen(k["Volatilitas tahunan"], 1), "disetahunkan"),
        kartu("Sharpe / Sortino", f"{k['Sharpe']:.2f} / {k['Sortino']:.2f}", "rf = 0"),
        kartu("Max drawdown", persen(k["Max drawdown"], 1), f"{k['Puncak sebelum drawdown']} → {k['Dasar drawdown']}", "neg"),
        kartu("VaR / CVaR 95%", f"{persen(k['VaR 95%'])} / {persen(k['CVaR 95%'])}", "kerugian harian", "neg"),
        kartu("Hari naik", persen(k["Hari naik"], 1), f"dari {k['Hari bursa'] - 1} hari"),
        kartu("Rentang harga", f"{k['Terendah']:,.0f} – {k['Tertinggi']:,.0f}", "terendah – tertinggi"),
    ]
    return f'<div class="kpi-grid">{"".join(isi)}</div>'


def html_prediksi_besok():
    baris = "".join(
        f"<tr><td>{r['Model']}</td><td><b class='{'pos' if r['Prediksi'] == 'Naik' else 'neg'}'>"
        f"{'▲ Naik' if r['Prediksi'] == 'Naik' else '▼ Turun'}</b></td><td>{r['Prob. Naik']:.1%}</td></tr>"
        for _, r in PRED_BESOK.iterrows())
    konsensus = "NAIK" if SUARA_NAIK >= 2 else "TURUN"
    return (f'<div class="pred-card"><div style="font-size:13px;opacity:.75">Prediksi untuk hari bursa berikutnya '
            f'({TGL_BERIKUTNYA.date()}), dari data {TGL_TERAKHIR.date()}</div>'
            f'<div style="font-size:24px;font-weight:700;margin:6px 0" class="{"pos" if SUARA_NAIK >= 2 else "neg"}">'
            f'Konsensus: {konsensus} ({max(SUARA_NAIK, 3 - SUARA_NAIK)} dari 3 model)</div>'
            f'<table style="width:100%;font-size:14px"><tr><th align="left">Model</th><th align="left">Arah</th>'
            f'<th align="left">Prob. naik</th></tr>{baris}</table>'
            f'<div style="font-size:12px;opacity:.7;margin-top:8px">Akurasi model di data uji hanya '
            f'{TABEL["Akurasi (data uji)"].min():.0%}–{TABEL["Akurasi (data uji)"].max():.0%}. Bukan saran investasi.</div></div>')


def interpretasi_pasar(periode):
    k = hitung_kpi(potong_periode(PASAR, periode))
    tren = "naik" if k["Return total"] > 0 else "turun"
    risiko = ("lebih tinggi" if k["Volatilitas tahunan"] > KPI_SEMUA["Volatilitas tahunan"] * 1.1 else
              "lebih rendah" if k["Volatilitas tahunan"] < KPI_SEMUA["Volatilitas tahunan"] * 0.9 else "setara")
    p = potong_periode(PASAR, periode).iloc[-1]
    posisi_ma = []
    for ma in ("MA20", "MA50", "MA200"):
        if not np.isnan(p[ma]):
            posisi_ma.append(f"{'di atas' if p['Close'] > p[ma] else 'di bawah'} {ma}")
    rsi = p["RSI"]
    status_rsi = "jenuh beli (>70)" if rsi > 70 else ("jenuh jual (<30)" if rsi < 30 else "netral (30–70)")
    return (f"**Interpretasi {periode}:** harga emas **{tren} {abs(k['Return total']) * 100:.1f}%**. "
            f"Volatilitas {persen(k['Volatilitas tahunan'], 1)} — {risiko} dibanding rata-rata 5 tahun "
            f"({persen(KPI_SEMUA['Volatilitas tahunan'], 1)}). Harga terakhir berada {', '.join(posisi_ma)}; "
            f"RSI {rsi:.1f} = {status_rsi}. Penurunan terdalam dalam periode ini {persen(k['Max drawdown'], 1)}.")


def perbarui_pasar(periode, tampil):
    return (html_kpi_periode(periode), interpretasi_pasar(periode), fig_harga(periode, tampil),
            fig_distribusi(periode), tabel_kpi(hitung_kpi(potong_periode(PASAR, periode))),
            fig_drawdown(periode), fig_volatilitas(periode))


def perbarui_backtest(nama, ambang, biaya, mode):
    r_s, pos = backtest(nama, ambang, biaya, mode)
    h = ringkas_kinerja(r_s, pos)
    tabel = pd.DataFrame([{"Strategi": "Buy & Hold", **format_kinerja(KINERJA_BH)},
                          {"Strategi": f"{nama} ({mode})", **format_kinerja(h)}])
    unggul = h["Return total"] > KINERJA_BH["Return total"]
    teks = (f"Dengan ambang **{ambang:.2f}** dan biaya **{biaya:.0f} bps** per transaksi, strategi {nama} menghasilkan "
            f"**{persen(h['Return total'], 1, True)}** vs buy & hold **{persen(KINERJA_BH['Return total'], 1, True)}** "
            f"({'lebih baik' if unggul else 'lebih buruk'}), dengan {h['Jumlah transaksi']} kali perubahan posisi. "
            f"Sharpe {h['Sharpe']:.2f} vs {KINERJA_BH['Sharpe']:.2f}.")
    return fig_equity(nama, ambang, biaya, mode), tabel, teks


def laporan(nama_model):
    return classification_report(y_test, PRED_TEST[nama_model], zero_division=0, digits=4)


def fmt(df, kolom_persen=(), desimal=4):
    """Salinan DataFrame dengan angka dibulatkan/diformat persen agar rapi di dashboard."""
    t = df.copy()
    for k in t.columns:
        if k in kolom_persen:
            t[k] = t[k].map(lambda v: f"{v:.2%}")
        elif pd.api.types.is_float_dtype(t[k]):
            t[k] = t[k].round(desimal)
    return t


GR_MAJOR = int(gr.__version__.split(".")[0])
TEMA = gr.themes.Soft(primary_hue="amber", secondary_hue="yellow", neutral_hue="slate")
KW_BLOCKS, KW_LAUNCH = {"title": "Dashboard Harga Emas"}, {}
(KW_LAUNCH if GR_MAJOR >= 6 else KW_BLOCKS).update(theme=TEMA, css=CSS)

TAB_METRIK_PERSEN = ["Akurasi (data uji)", "Akurasi seimbang", "Presisi (naik)", "Recall (naik)", "F1 (naik)",
                     "CV waktu rata-rata", "CV waktu std"]

with gr.Blocks(**KW_BLOCKS) as demo:
    gr.HTML(
        '<div class="banner"><h1>🥇 Dashboard Analisis & Prediksi Arah Harga Emas</h1>'
        f'<p>Monitoring KPI harga emas {TICKER} (USD/oz) dan perbandingan <b>Logistic Regression</b>, <b>KNN</b>, '
        'dan <b>Random Forest</b> untuk memprediksi apakah harga <b>besok naik atau turun</b>.</p>'
        f'<span class="chip">📅 {data["Date"].min().date()} – {data["Date"].max().date()}</span>'
        f'<span class="chip">🗂️ {len(data):,} hari bursa</span>'
        f'<span class="chip">🤖 3 model · 10 fitur</span>'
        f'<span class="chip">💵 {rupiah(HARGA_GRAM_TERAKHIR)}/gram</span>'
        '<span class="chip">🎓 Proyek Lab Fintech — bukan saran investasi</span></div>')

    # ------------------------------------------------------------------ 1. RINGKASAN
    with gr.Tab("🏠 Ringkasan"):
        gr.HTML(html_kpi_ringkas())
        with gr.Row():
            with gr.Column(scale=3):
                gr.Plot(fig_harga("1 Tahun", ("MA20", "MA50")))
            with gr.Column(scale=2):
                gr.HTML(html_prediksi_besok())
                gr.Markdown("### Temuan utama\n" + "\n".join(f"- {t}" for t in TEMUAN_UTAMA))

    # ------------------------------------------------------------------ 3. DATA
    with gr.Tab("🗂️ Data"):
        gr.Markdown(f"### Sumber data\n{SUMBER}. **{len(data):,}** hari bursa, {data['Date'].min().date()} s/d "
                    f"{data['Date'].max().date()}. Satu baris = satu hari bursa.")
        gr.Markdown("### Deskripsi variabel")
        gr.Dataframe(TABEL_VARIABEL, interactive=False, wrap=True)
        gr.Markdown("### Langkah pra-pemrosesan")
        gr.Dataframe(TABEL_PRAPROSES, interactive=False, wrap=True)
        with gr.Row():
            with gr.Column():
                gr.Markdown(f"#### Celah tanggal > 4 hari ({len(CELAH_TANGGAL)})\nBiasanya libur panjang bursa (Natal, Tahun Baru, Thanksgiving).")
                gr.Dataframe(CELAH_TANGGAL if len(CELAH_TANGGAL) else pd.DataFrame({"Info": ["Tidak ada"]}), interactive=False)
            with gr.Column():
                gr.Markdown(f"#### Lonjakan harga harian > 3% ({len(LONJAKAN)})\nKejadian pasar nyata, tetap dipakai.")
                gr.Dataframe(LONJAKAN if len(LONJAKAN) else pd.DataFrame({"Info": ["Tidak ada"]}), interactive=False)
        gr.Markdown(f"Data OHLC tidak logis (High < Open/Close atau Low > Open/Close): **{len(ANOMALI_OHLC)}** baris · "
                    f"volume ≤ 0: **{len(VOLUME_NOL)}** baris · missing value di data mentah: **{int(MISSING_PER_KOLOM.sum())}**.")
        gr.Markdown("### Pembagian data latih & uji (berdasarkan waktu)")
        gr.Dataframe(TABEL_SPLIT, interactive=False)
        gr.Markdown("### Statistik 10 fitur hasil rekayasa")
        gr.Dataframe(STAT_FITUR, interactive=False)
        gr.Markdown("### Jelajah data")
        with gr.Row():
            tgl_awal = gr.Textbox(value=str((data["Date"].max() - pd.DateOffset(months=1)).date()), label="Dari (YYYY-MM-DD)")
            tgl_akhir = gr.Textbox(value=str(data["Date"].max().date()), label="Sampai (YYYY-MM-DD)")
            tombol_lihat = gr.Button("Tampilkan", variant="primary")
        info_lihat = gr.Markdown()
        tabel_lihat = gr.Dataframe(interactive=False)
        tombol_lihat.click(lihat_data, [tgl_awal, tgl_akhir], [tabel_lihat, info_lihat])
        with gr.Row():
            tombol_ekspor = gr.Button("⬇️ Ekspor data bersih + fitur (CSV)")
            file_ekspor = gr.File(label="File ekspor")
        tombol_ekspor.click(ekspor_data_bersih, None, file_ekspor)

    # ------------------------------------------------------------------ 4. ANALISIS PASAR
    with gr.Tab("📊 Pasar"):
        with gr.Row():
            pilih_periode = gr.Radio(PERIODE, value="1 Tahun", label="Periode")
            pilih_tampil = gr.CheckboxGroup(["MA20", "MA50", "MA200", "Bollinger"], value=["MA20", "MA50", "Bollinger"],
                                            label="Indikator pada grafik harga")
        kpi_periode = gr.HTML(html_kpi_periode("1 Tahun"))
        teks_pasar = gr.Markdown(interpretasi_pasar("1 Tahun"))
        plot_harga = gr.Plot(fig_harga("1 Tahun", ("MA20", "MA50", "Bollinger")))
        with gr.Row():
            plot_dist = gr.Plot(fig_distribusi("1 Tahun"))
            tabel_kpi_periode = gr.Dataframe(tabel_kpi(KPI_1TH), interactive=False, wrap=True, label="Detail KPI periode")
        with gr.Row():
            plot_dd = gr.Plot(fig_drawdown("1 Tahun"))
            plot_vol = gr.Plot(fig_volatilitas("1 Tahun"))
        gr.Markdown("### Analisis jangka panjang (seluruh data)")
        gr.Markdown(
            f"**Distribusi return harian:** rata-rata {STAT_RETURN['Rata-rata (%)']:.3f}%, simpangan baku "
            f"{STAT_RETURN['Simpangan baku (%)']:.3f}%, skewness {STAT_RETURN['Skewness']:.2f}, excess kurtosis "
            f"{STAT_RETURN['Excess kurtosis']:.2f}. Uji Jarque-Bera p = {STAT_RETURN['p-value JB']:.3g} → "
            + ("return **tidak berdistribusi normal** (ekor gemuk: hari ekstrem lebih sering dari perkiraan normal)."
               if STAT_RETURN['p-value JB'] < 0.05 else "tidak cukup bukti bahwa return tidak normal."))
        with gr.Row():
            gr.Dataframe(TABEL_STAT_RETURN, interactive=False, label="Statistik return harian")
            gr.Dataframe(TABEL_TAHUNAN, interactive=False, label="Kinerja per tahun")
        with gr.Row():
            gr.Plot(fig_tahunan())
            gr.Plot(fig_heatmap_bulanan())
        with gr.Row():
            gr.Plot(fig_musiman())
            gr.Plot(fig_hari())
        gr.HTML('<div class="catatan">Pola musiman dan hari dalam seminggu dihitung dari sampel kecil (±5 per bulan, '
                '±250 per hari), jadi bisa kebetulan. Gunakan sebagai gambaran, bukan aturan.</div>')
        _input_pasar = [pilih_periode, pilih_tampil]
        _output_pasar = [kpi_periode, teks_pasar, plot_harga, plot_dist, tabel_kpi_periode, plot_dd, plot_vol]
        pilih_periode.change(perbarui_pasar, _input_pasar, _output_pasar)
        pilih_tampil.change(perbarui_pasar, _input_pasar, _output_pasar)

    # ------------------------------------------------------------------ KALKULATOR INVESTASI
    with gr.Tab("🧮 Kalkulator"):
        gr.Markdown(
            "### Simulasi investasi emas dalam Rupiah\n"
            "Berapa nilai investasi emas Anda sekarang jika dulu membeli sekali, atau menabung emas rutin tiap bulan? "
            f"Harga dihitung dari harga dunia {TICKER} × kurs USD/IDR ÷ 31,1035 gram. "
            "Isi *spread* untuk meniru selisih harga beli di toko/aplikasi emas (misalnya 2–5%).")
        with gr.Row():
            kal_jenis = gr.Radio(["Sekali beli (lump sum)", "Rutin bulanan (DCA)"], value="Sekali beli (lump sum)",
                                 label="Cara investasi")
            kal_nominal = gr.Number(value=10_000_000, label="Nominal (Rp) — sekali beli, atau per bulan untuk DCA", precision=0)
            kal_mulai = gr.Textbox(value=str((data["Date"].max() - pd.DateOffset(years=3)).date()),
                                   label="Mulai investasi (YYYY-MM-DD)")
        with gr.Row():
            kal_kurs_mode = gr.Radio(OPSI_KURS, value=OPSI_KURS[0], label="Kurs USD/IDR")
            kal_kurs = gr.Number(value=round(KURS_TERAKHIR), label="Kurs tetap (dipakai jika memilih 'Tetap')", precision=0)
            kal_spread = gr.Slider(0, 10, value=0, step=0.5, label="Spread / biaya beli (%)")
        kal_tombol = gr.Button("🧮 Hitung", variant="primary")
        _kh, _kr, _kf, _kt = kalkulator("Sekali beli (lump sum)", 10_000_000,
                                         str((data["Date"].max() - pd.DateOffset(years=3)).date()),
                                         OPSI_KURS[0], KURS_TERAKHIR, 0)
        kal_html = gr.HTML(_kh)
        kal_teks = gr.Markdown(_kr)
        kal_plot = gr.Plot(_kf)
        kal_tabel = gr.Dataframe(_kt, interactive=False, label="Riwayat pembelian", max_height=320)
        _kal_in = [kal_jenis, kal_nominal, kal_mulai, kal_kurs_mode, kal_kurs, kal_spread]
        kal_tombol.click(kalkulator, _kal_in, [kal_html, kal_teks, kal_plot, kal_tabel])
        kal_jenis.change(lambda j: 10_000_000 if j.startswith("Sekali") else 1_000_000, kal_jenis, kal_nominal)
        gr.Markdown("### Sekali beli vs rutin bulanan\nDengan total modal yang sama, mana yang hasilnya lebih baik "
                    "pada periode ini? (Nominal di atas dianggap sebagai setoran per bulan.)")
        kal_banding_tombol = gr.Button("⚖️ Bandingkan")
        kal_banding_plot = gr.Plot(bandingkan_cara(1_000_000, str((data["Date"].max() - pd.DateOffset(years=3)).date()),
                                                   OPSI_KURS[0], KURS_TERAKHIR, 0))
        kal_banding_tombol.click(bandingkan_cara, [kal_nominal, kal_mulai, kal_kurs_mode, kal_kurs, kal_spread], kal_banding_plot)
        gr.HTML('<div class="catatan">Hasil masa lalu tidak menjamin hasil di masa depan. Harga emas fisik di Indonesia '
                'juga dipengaruhi pajak dan margin penjual, jadi bisa berbeda dari angka di sini.</div>')

    # ------------------------------------------------------------------ 5. ANALISIS FITUR
    with gr.Tab("🧪 Fitur"):
        gr.Markdown(
            "Apakah nilai fitur hari ini **berbeda** antara hari yang besoknya naik dan turun? Jika tidak berbeda, model "
            f"sulit membedakan keduanya. Hasil: **{N_FITUR_SIGNIFIKAN} dari {len(FITUR)}** fitur berbeda signifikan (p < 0,05).")
        gr.Dataframe(UJI_FITUR, interactive=False, wrap=True, label="Uji beda rata-rata fitur: besok Naik vs besok Turun")
        with gr.Row():
            with gr.Column():
                pilih_fitur = gr.Dropdown([(f"{f} — {PENJELASAN[f]}", f) for f in FITUR], value="rsi_14", label="Pilih fitur")
                plot_fitur = gr.Plot(fig_fitur("rsi_14"))
                pilih_fitur.change(fig_fitur, pilih_fitur, plot_fitur)
            with gr.Column():
                gr.Plot(fig_korelasi())
        _kor_target = KORELASI["target_naik"].drop("target_naik").abs().sort_values(ascending=False)
        _pasangan = KORELASI.loc[FITUR, FITUR].where(~np.eye(len(FITUR), dtype=bool)).abs().stack().sort_values(ascending=False)
        gr.Markdown(
            f"**Interpretasi:** korelasi terkuat dengan target hanya **{_kor_target.iloc[0]:.3f}** (`{_kor_target.index[0]}`) — "
            "sangat lemah. Beberapa fitur saling berkorelasi tinggi (misalnya "
            f"`{_pasangan.index[0][0]}` dan `{_pasangan.index[0][1]}`: {_pasangan.iloc[0]:.2f}), artinya membawa informasi yang mirip "
            "(multikolinearitas), yang dapat membuat koefisien Logistic Regression kurang stabil.")

    # ------------------------------------------------------------------ 6. MODEL & EVALUASI
    with gr.Tab("🤖 Model"):
        gr.Markdown(
            f"### Metrik data uji ({len(uji)} hari, {uji['Date'].iloc[0].date()} s/d {uji['Date'].iloc[-1].date()})\n"
            "Presisi/recall/F1 untuk kelas **Naik**. *p-value vs baseline* = uji binomial satu sisi: apakah akurasi model "
            f"lebih tinggi dari baseline '{KELAS_MAYORITAS}' ({AKURASI_MAYORITAS:.1%})? p < 0,05 → ya, signifikan.")
        gr.Dataframe(fmt(TABEL, TAB_METRIK_PERSEN), interactive=False, wrap=True)
        with gr.Row():
            gr.Dataframe(fmt(TABEL_BASELINE, ["Akurasi data uji"]), interactive=False, wrap=True, label="Baseline pembanding")
            gr.Markdown(
                f"**Bacaan cepat**\n\n- Akurasi uji tertinggi: **{MODEL_TERBAIK}** ({_akurasi_terbaik:.1%}).\n"
                f"- Terbaik menurut CV waktu (lebih stabil): **{MODEL_TERBAIK_CV}**.\n"
                f"- Baseline terbaik: {BASELINE_TERBAIK:.1%}.\n"
                f"- Model signifikan vs baseline: **{', '.join(_signifikan) if _signifikan else 'tidak ada'}**.\n"
                "- Akurasi uji dan CV yang berbeda jauh menandakan hasil sangat bergantung pada periode (tidak stabil).")
        with gr.Row():
            gr.Plot(fig_akurasi())
            gr.Plot(fig_roc())
        gr.Plot(fig_confusion())
        gr.Markdown("### Stabilitas antar periode")
        gr.Dataframe(TABEL_CV, interactive=False, wrap=True, label="Akurasi per lipatan time-series CV")
        with gr.Row():
            gr.Plot(fig_cv_fold())
            gr.Plot(fig_rolling())
        gr.Markdown("### Fitur apa yang dipakai model?")
        with gr.Row():
            gr.Plot(fig_koefisien())
            gr.Plot(fig_importance())
        gr.Markdown("*Permutation importance* mendekati 0 atau negatif berarti fitur itu tidak membantu akurasi di data uji.")
        gr.Markdown("### Tuning hyperparameter (GridSearchCV + TimeSeriesSplit, hanya data latih)")
        gr.Dataframe(TABEL_TUNING, interactive=False, wrap=True)
        gr.Plot(fig_nilai_k())
        gr.Markdown("### Classification report")
        model_lap = gr.Radio(list(MODELS), value="Random Forest", label="Classification report untuk")
        kode_lap = gr.Code(laporan("Random Forest"), label="Classification report", language=None)
        model_lap.change(laporan, inputs=model_lap, outputs=kode_lap)

    # ------------------------------------------------------------------ 7. BACKTEST
    with gr.Tab("💰 Backtest"):
        gr.Markdown(
            "Bagaimana jika prediksi dipakai untuk berinvestasi selama periode uji? Strategi masuk posisi di harga penutupan "
            "hari ini dan dinilai dengan harga penutupan besok. *Ambang* = probabilitas naik minimum untuk membeli. "
            "1 bps = 0,01% biaya per perubahan posisi.")
        with gr.Row():
            bt_model = gr.Radio(list(MODELS), value=MODEL_TERBAIK, label="Model")
            bt_mode = gr.Radio(["Long/Flat", "Long/Short"], value="Long/Flat", label="Jenis strategi")
        with gr.Row():
            bt_ambang = gr.Slider(0.30, 0.70, value=0.50, step=0.01, label="Ambang probabilitas naik")
            bt_biaya = gr.Slider(0, 30, value=0, step=1, label="Biaya transaksi (bps)")
        _f0, _t0, _s0 = perbarui_backtest(MODEL_TERBAIK, 0.5, 0, "Long/Flat")
        bt_teks = gr.Markdown(_s0)
        bt_plot = gr.Plot(_f0)
        bt_tabel = gr.Dataframe(_t0, interactive=False, wrap=True, label="Strategi terpilih vs Buy & Hold")
        for _komp in (bt_model, bt_mode, bt_ambang, bt_biaya):
            _komp.change(perbarui_backtest, [bt_model, bt_ambang, bt_biaya, bt_mode], [bt_plot, bt_tabel, bt_teks])
        gr.Markdown("### Ringkasan semua model (Long/Flat, ambang 0,5, tanpa biaya)")
        gr.Dataframe(TABEL_BACKTEST, interactive=False, wrap=True)
        gr.HTML('<div class="catatan">Backtest pada satu periode uji saja mudah tertipu keberuntungan. Coba naikkan biaya '
                'transaksi: strategi yang sering berganti posisi biasanya langsung kalah dari buy & hold.</div>')

    # ------------------------------------------------------------------ 8. PREDIKSI
    with gr.Tab("🔍 Prediksi"):
        with gr.Tab("Per tanggal"):
            gr.Markdown("Pilih model dan tanggal. Model memakai data **sampai tanggal itu** untuk menebak arah harga "
                        "**hari bursa berikutnya**, lalu dibandingkan dengan kenyataan.")
            with gr.Row():
                pilih_model = gr.Radio(list(MODELS), value=MODEL_TERBAIK, label="Pilih model")
                pilih_tgl = gr.Dropdown(PILIHAN_TANGGAL, value=PILIHAN_TANGGAL[0][1], label="Tanggal", filterable=True)
            tombol = gr.Button("🔍 Prediksi", variant="primary")
            with gr.Row():
                hasil_teks = gr.Markdown()
                hasil_prob = gr.Label(label="Probabilitas")
            plot_konteks = gr.Plot()
            tabel_banding = gr.Dataframe(label="Hasil ketiga model untuk tanggal ini", interactive=False)
            tabel_fitur = gr.Dataframe(label="Nilai fitur (persentil = posisi nilai dibanding data latih; 50 = nilai tengah)",
                                       interactive=False, wrap=True)
            tombol.click(prediksi_tanggal, inputs=[pilih_model, pilih_tgl],
                         outputs=[hasil_teks, hasil_prob, tabel_banding, tabel_fitur, plot_konteks])
        with gr.Tab("Hari berikutnya & simulasi 🔮"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.HTML(html_prediksi_besok())
                with gr.Column(scale=3):
                    gr.Markdown(
                        "### Mengapa tidak memprediksi 5–10 hari secara berantai?\n"
                        "Fitur hari ke-2 dan seterusnya harus dibuat dari harga yang belum terjadi. Jika harga itu dikarang "
                        "(misalnya dari rata-rata tren), model hanya 'memprediksi tebakan kita sendiri'. Karena itu, untuk lebih "
                        "dari satu hari dashboard ini menampilkan **simulasi Monte Carlo**: ribuan skenario harga yang disusun "
                        "dari return harian historis, sehingga terlihat **rentang** harga yang wajar beserta peluangnya.")
            with gr.Row():
                mc_hari = gr.Slider(5, 60, value=20, step=1, label="Jumlah hari bursa ke depan")
                mc_sim = gr.Slider(500, 10000, value=2000, step=500, label="Jumlah simulasi")
                mc_jendela = gr.Slider(60, 1000, value=252, step=21, label="Return historis yang dipakai (hari terakhir)")
            tombol_mc = gr.Button("🚀 Jalankan simulasi", variant="primary")
            _mf, _mt, _ms = simulasi_mc(20, 2000, 252)
            mc_teks = gr.Markdown(_ms)
            mc_plot = gr.Plot(_mf)
            mc_tabel = gr.Dataframe(_mt, interactive=False, label="Persentil harga simulasi per hari")
            tombol_mc.click(simulasi_mc, [mc_hari, mc_sim, mc_jendela], [mc_plot, mc_tabel, mc_teks])
        with gr.Tab("Banyak tanggal (CSV)"):
            gr.Markdown("Upload CSV harga harian dengan kolom `Date, Open, High, Low, Close, Volume` (format unduhan "
                        "Yahoo Finance), minimal 25 baris. Fitur dihitung otomatis. File `contoh_data.csv` sudah dibuat di "
                        "folder kerja untuk dicoba.")
            with gr.Row():
                model_batch = gr.Radio(list(MODELS), value=MODEL_TERBAIK, label="Pilih model")
                file_in = gr.File(label="Upload CSV", file_types=[".csv"])
            tombol_batch = gr.Button("Prediksi semua", variant="primary")
            ringkas_batch = gr.Markdown()
            plot_batch = gr.Plot()
            tabel_out = gr.Dataframe(label="Hasil", interactive=False)
            file_out = gr.File(label="Unduh hasil")
            tombol_batch.click(prediksi_banyak, inputs=[file_in, model_batch],
                               outputs=[ringkas_batch, plot_batch, tabel_out, file_out])

    # ------------------------------------------------------------------ 9. VALIDASI
    with gr.Tab("✅ Validasi"):
        gr.Markdown("### Validasi perhitungan fitur\nSetiap fitur dihitung ulang secara manual (loop Python biasa, tanpa "
                    "fungsi `rolling` pandas) lalu dibandingkan dengan hasil sistem.")
        with gr.Row():
            val_tgl = gr.Dropdown(PILIHAN_TANGGAL, value=PILIHAN_TANGGAL[0][1], label="Tanggal", filterable=True)
            tombol_val = gr.Button("Validasi", variant="primary")
        _vs, _vt = validasi_fitur(PILIHAN_TANGGAL[0][1])
        val_status = gr.Markdown(_vs)
        val_tabel = gr.Dataframe(_vt, interactive=False, wrap=True)
        tombol_val.click(validasi_fitur, val_tgl, [val_status, val_tabel])
        gr.Markdown("### Validasi metrik model\nAkurasi, presisi, recall, dan F1 dihitung manual dari confusion matrix "
                    "(TP, FN, FP, TN) dan dibandingkan dengan `scikit-learn`.")
        gr.Dataframe(VALIDASI_METRIK, interactive=False, wrap=True)
        gr.Markdown("### Validasi KPI keuangan")
        gr.Dataframe(VALIDASI_KPI, interactive=False, wrap=True)
        gr.HTML('<div class="catatan"><b>Validasi dengan sumber lain:</b> cocokkan harga penutupan beberapa tanggal '
                '(misalnya tanggal pertama, terakhir, dan tanggal dengan lonjakan terbesar di tab Data) dengan halaman '
                'Yahoo Finance <i>GC=F → Historical Data</i> atau Investing.com, lalu masukkan tabel perbandingannya ke laporan.</div>')

    gr.HTML(f'<div class="footer">Data: Yahoo Finance ({TICKER}) · Dibuat dengan Gradio {gr.__version__}, Plotly, '
            'scikit-learn · Hanya untuk tugas kuliah, bukan saran investasi.</div>')

if __name__ == "__main__":
    # ganti share=True untuk membuat tautan publik *.gradio.live
    demo.launch(inbrowser=True, share=False, **KW_LAUNCH)
