"""
Dashboard Sentimen Paylater (Streamlit)
Halaman: Beranda | Perbandingan Aplikasi | Tren Waktu | Kata Kunci | Evaluasi Model

Jalankan dari folder ini:
    streamlit run app.py
"""
from __future__ import annotations

import io
import os
import re
import secrets
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from authlib.integrations.requests_client import OAuth2Session
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from wordcloud import WordCloud

import admin_panel
import db
import mysql_source

# =====================================================================
# 1. KONFIGURASI  (ubah bagian ini kalau perlu)
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent

# Kode internal aplikasi di database (Dim_Application.app_code) -> nama tampilan.
# Kode X/Y/Z tetap dipakai sebagai identifier internal (filter, groupby, join);
# seluruh tampilan dashboard memakai nama asli lewat app_label().
APP_LABELS = {"X": "Kredivo", "Y": "AdaKami", "Z": "Indodana"}

# Sumber sentimen = hasil PREDIKSI model pada data uji (bukan rating bintang).
SOURCE_SVM = "Prediksi SVM (data uji)"
SOURCE_XLM = "Prediksi XLM-RoBERTa (data uji)"
SOURCE_OPTIONS = [SOURCE_SVM, SOURCE_XLM]
PAGES_WITH_SOURCE = ("Beranda", "Perbandingan Aplikasi")  # hanya halaman ini yang menampilkan pemilih sumber

SENTIMENTS = ["positif", "negatif", "netral"]
SENT_TITLE = {"positif": "Positif", "negatif": "Negatif", "netral": "Netral"}
LABEL_TO_SENT = {0: "negatif", 1: "netral", 2: "positif"}
COLORS = {"positif": "#1F9D6B", "negatif": "#E5484D", "netral": "#4F7CDB"}
SOFT = {"positif": "#E8F6EF", "negatif": "#FDECEC", "netral": "#EAF0FB"}

# Metrik evaluasi dihitung dari hasil prediksi yang tersimpan di TiDB Cloud.

STOPWORDS = set(
    """
    yang dan di ke dari ini itu dengan untuk pada adalah saya aku kamu anda kita kami
    mereka dia nya ya yg dg dgn utk tp tapi atau juga sudah udah belum sdh lagi masih
    sangat banget bgt aja saja hanya cuma karena krn jadi jd kalau kalo kl bisa bs
    ada akan mau mah sih deh dong lah kok nih tuh pun lalu terus trus sama dalam oleh
    agar supaya saat ketika sampai sampe hingga setelah sebelum bukan tidak gak nggak
    ga enggak tdk gk si para se
    """.split()
)

def fmt(n) -> str:
    """Angka bulat dengan pemisah ribuan titik (format Indonesia)."""
    try:
        return f"{int(round(float(n))):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def pct(v, digits: int = 1) -> str:
    """Persentase dengan koma desimal (format Indonesia)."""
    try:
        return f"{float(v):.{digits}f}%".replace(".", ",")
    except (TypeError, ValueError):
        return "-"


def app_label(code) -> str:
    """Nama aplikasi asli untuk kode internal (X/Y/Z). Kode tak dikenal ditampilkan apa adanya."""
    return APP_LABELS.get(str(code), str(code))


# Konfigurasi grafik yang seragam agar legend, toolbar, judul, dan axis tidak saling menimpa:
#  - judul di kiri atas, toolbar Plotly di kanan atas (ruang atas dicadangkan lewat margin),
#  - legend SELALU di bawah area plot (tidak pernah di atas, tempat toolbar berada),
#  - toolbar disederhanakan (zoom, pan, reset, unduh PNG), tombol lasso/select dihapus.
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toggleSpikelines"],
}
FONT_FAMILY = "Source Sans Pro, Segoe UI, Helvetica, Arial, sans-serif"


def style_fig(fig: go.Figure, height: int, *, title: str | None = None, legend: bool = True,
              x_title: str | None = None, y_title: str | None = None,
              left: int = 64, right: int = 28, bottom: int | None = None,
              legend_offset: int | None = None) -> go.Figure:
    """Terapkan layout standar ke semua grafik Plotly di dashboard.

    legend_offset = jarak legend di bawah garis axis X (dalam piksel). Legend dihitung dalam
    piksel supaya tidak menabrak tick label / judul axis berapa pun tinggi grafiknya.
    """
    top = 56 if title else 40                      # ruang untuk judul + toolbar (tidak memakai ruang legend)
    if legend_offset is None:
        legend_offset = 70 if x_title else 48      # tick label (+ judul axis) lebih dulu, baru legend
    if bottom is None:
        bottom = (legend_offset + 40) if legend else (56 if x_title else 40)
    plot_h = max(height - top - bottom, 80)
    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(l=left, r=right, t=top, b=bottom, pad=4),
        font=dict(family=FONT_FAMILY, size=13, color="#1B2236"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", xanchor="center", x=0.5, yanchor="top", y=-(legend_offset / plot_h),
                    title_text="", font=dict(size=13), itemsizing="constant", traceorder="normal",
                    bgcolor="rgba(0,0,0,0)"),
        title=dict(text=f"<b>{title}</b>", x=0.0, xanchor="left", y=0.97, yanchor="top",
                   font=dict(size=15), pad=dict(l=4, t=4)) if title else None,
        modebar=dict(orientation="h", bgcolor="rgba(255,255,255,0.0)"),
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(automargin=True, ticks="outside", ticklen=4, showline=True,
                     linecolor="#C9D0DD", gridcolor="#EEF1F6", title_standoff=10)
    fig.update_yaxes(automargin=True, ticks="outside", ticklen=4, showline=True,
                     linecolor="#C9D0DD", gridcolor="#EEF1F6", title_standoff=10)
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def show_chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG, key=key)


st.set_page_config(
    page_title="Sentimen Paylater",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# 2. TAMPILAN (CSS)
# =====================================================================
st.markdown(
    """
<style>
    [data-testid="stSidebar"] { background: #1E2A44; }
    
        /* Tulisan menu navigasi: Beranda, Tren Waktu, dll. */
    [data-testid="stSidebar"] [data-testid="stRadio"] label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label p,
    [data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #FFFFFF !important;
    }

    /* Label Sumber Sentimen */
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label {
        color: #FFFFFF !important;
    }

    /* Isi dropdown Sumber Sentimen */
    [data-testid="stSidebar"] [data-baseweb="select"] input {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #000000 !important;
    }

    /* Pilihan di dalam dropdown */
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="popover"] [role="option"] * {
        color: #000000 !important;
    }

    /* Judul Sentimen Paylater */
    [data-testid="stSidebar"] .side-title {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Identitas Admin / Pengguna */
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] strong {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Email Admin / Pengguna */
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] a {
        color: #93C5FD !important;
        opacity: 1 !important;
    }
    /* Tombol Keluar */
    [data-testid="stSidebar"] button,
    [data-testid="stSidebar"] button * {
        color: #000000 !important;
    }
    /* button "buka tutup panah sidebar" */
    [data-testid="stSidebar"] button[kind^="header"],
    [data-testid="stSidebar"] button[kind^="header"] * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }

    /* Garis pembatas */
    [data-testid="stSidebar"] hr {
        border-color: #33415F;
    }
    [data-testid="stSidebar"] .stRadio label { padding: 6px 4px; }
    [data-testid="stSidebar"] hr { border-color: #33415f; }
    .side-title { font-size: 1.05rem; font-weight: 700; letter-spacing: .02em; margin-bottom: .2rem; }
    .side-foot { font-size: .75rem; letter-spacing: .12em; opacity: .55; margin-top: 2rem; }
    .block-container { padding-top: 4.5rem !important; max-width: 1280px; }
    [data-testid="stAppViewContainer"] .main .block-container {
        padding-top: 4.5rem !important;
        padding-bottom: 3rem !important;
    }
    header[data-testid="stHeader"] { height: 3.5rem; }
    .page-title { font-size: 2rem; font-weight: 800; margin: 0; color: #1B2236; }
    .page-sub { color: #5A6478; margin: 0 0 1rem 0; }
    .kpi { border: 1px solid #E3E7EF; border-radius: 14px; padding: 16px 18px; background: #fff; height: 100%; }
    .kpi .lbl { font-size: .9rem; color: #5A6478; display:flex; align-items:center; gap:8px; }
    .kpi .dot { width: 12px; height: 12px; border-radius: 50%; display:inline-block; }
    .kpi .val { font-size: 2.1rem; font-weight: 800; color: #1B2236; line-height: 1.2; margin-top: 6px; }
    .kpi .sub { font-size: .85rem; color: #5A6478; }
    .kwbox { border-radius: 10px; padding: 10px 12px 4px 12px; margin-bottom: 14px; border: 1px solid rgba(0,0,0,.06); }
    .kwbox .t { font-size: .8rem; font-weight: 600; margin-bottom: 4px; }
    .keyword-strip { display:flex; gap:14px; overflow-x:auto; padding:8px 2px 16px; }
    .keyword-card { flex:0 0 190px; min-width:190px; background:#fff; border:1px solid #E3E7EF;
        border-radius:14px; padding:16px; box-shadow:0 4px 14px rgba(20,35,60,.06); }
    .keyword-rank { font-size:.78rem; font-weight:700; color:#64748B; margin-bottom:12px; }
    .keyword-word { font-size:1.25rem; font-weight:800; color:#1B2236; overflow-wrap:anywhere; }
    .keyword-count { font-size:.88rem; color:#5A6478; margin-top:8px; }
    .keyword-count strong { color:#1B2236; }

    /* ---- Tata letak: grafik & kartu proporsional dan tidak keluar dari container ---- */
    [data-testid="stPlotlyChart"] { width: 100%; max-width: 100%; overflow: hidden; }
    [data-testid="stHorizontalBlock"] { gap: 1rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { overflow: hidden; }
    .page-title { line-height: 1.2; overflow-wrap: anywhere; }
    .kpi { min-height: 118px; box-sizing: border-box; }
    .kpi .val { overflow-wrap: anywhere; }
    .kpi .lbl, .kpi .sub { overflow-wrap: anywhere; }
    [data-testid="stDataFrame"] { max-width: 100%; }
    @media (max-width: 900px) {
        .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
        .page-title { font-size: 1.6rem; }
        .kpi .val { font-size: 1.7rem; }
        .keyword-card { flex-basis: 160px; min-width: 160px; }
    }
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================================
# 2b. LOGIN (st.login bawaan Streamlit + Google) DAN PERAN PENGGUNA
# =====================================================================
db.init_db()


def _secret(key, default=None):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


def auth_configured() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def github_configured() -> bool:
    try:
        return "github" in st.secrets and bool(st.secrets["github"].get("client_id")) and bool(st.secrets["github"].get("client_secret"))
    except Exception:
        return False


def _github_client(state: str | None = None) -> OAuth2Session:
    cfg = st.secrets["github"]
    return OAuth2Session(
        cfg["client_id"], cfg["client_secret"],
        scope="read:user user:email",
        redirect_uri=cfg["redirect_uri"],
        token_endpoint_auth_method="client_secret_post",
        state=state,
    )


def _github_user_from_callback() -> dict | None:
    """Tukar authorization code GitHub menjadi identitas pengguna terverifikasi."""
    if not github_configured() or "code" not in st.query_params:
        return None
    cfg = st.secrets["github"]
    returned_state = st.query_params.get("state", "")
    expected_state = st.session_state.get("github_oauth_state", "")
    if not expected_state or not secrets.compare_digest(str(returned_state), str(expected_state)):
        st.error("Validasi login GitHub gagal. Silakan coba masuk kembali.")
        st.query_params.clear()
        st.stop()
    try:
        client = _github_client(state=expected_state)
        callback_url = f'{cfg["redirect_uri"]}?code={st.query_params.get("code")}&state={returned_state}'
        client.fetch_token(
            "https://github.com/login/oauth/access_token",
            authorization_response=callback_url,
            grant_type="authorization_code",
        )
        profile = client.get("https://api.github.com/user").json()
        emails = client.get("https://api.github.com/user/emails").json()
        verified = next((e["email"] for e in emails if e.get("primary") and e.get("verified")), None)
        email = (verified or profile.get("email") or "").strip().lower()
        if not email:
            st.error("GitHub tidak menyediakan email terverifikasi. Atur email menjadi publik atau berikan izin email pada akun GitHub.")
            st.query_params.clear()
            st.stop()
        st.session_state["github_user"] = {
            "email": email,
            "name": profile.get("name") or profile.get("login") or email,
        }
        st.session_state.pop("github_oauth_state", None)
        st.query_params.clear()
        st.rerun()
    except Exception as exc:
        st.error(f"Login GitHub gagal: {exc}")
        st.query_params.clear()
        st.stop()
    return None


def login_gate() -> dict:
    """Login Google (OIDC) atau GitHub OAuth; hasilkan identitas dan peran pengguna."""
    admins = {str(e).strip().lower() for e in (_secret("admin_emails", []) or [])}

    # Selesaikan callback GitHub terlebih dahulu jika browser kembali dari GitHub.
    _github_user_from_callback()

    google_logged_in = auth_configured() and getattr(st.user, "is_logged_in", False)
    github_user = st.session_state.get("github_user")

    if not google_logged_in and not github_user:
        _, mid, _ = st.columns([1, 1.4, 1])
        with mid:
            st.markdown('<p class="page-title" style="margin-top:3rem">Sentimen Paylater</p>'
                        '<p class="page-sub">Dashboard analisis sentimen ulasan aplikasi paylater di Indonesia.</p>',
                        unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Masuk untuk melanjutkan**")
                if auth_configured():
                    st.button("Masuk dengan Google", on_click=st.login, type="primary", width="stretch")
                else:
                    st.caption("Login Google belum dikonfigurasi.")
                if github_configured():
                    if st.button("Masuk dengan GitHub", width="stretch"):
                        state = secrets.token_urlsafe(32)
                        st.session_state["github_oauth_state"] = state
                        oauth = _github_client(state=state)
                        auth_url, _ = oauth.create_authorization_url("https://github.com/login/oauth/authorize")
                        # Callback ditangani pada halaman utama Streamlit (root URL).
                        # Gunakan link_button agar perpindahan ke GitHub tidak bergantung
                        # pada JavaScript di iframe components.html.
                        st.link_button("Lanjutkan ke GitHub", auth_url, width="stretch")
                        st.info("Klik tombol di atas untuk melanjutkan proses masuk melalui GitHub.")
                        st.stop()
                else:
                    st.caption("Login GitHub akan aktif setelah konfigurasi OAuth GitHub ditambahkan.")
                st.caption("Dengan masuk, alamat email dan nama akun dicatat untuk keperluan penelitian skripsi.")
        st.stop()

    if google_logged_in:
        email = str(st.user.get("email", "")).strip().lower()
        if not email or st.user.get("email_verified") is False:
            st.error("Email akun Google belum terverifikasi.")
            st.button("Keluar", on_click=st.logout)
            st.stop()
        name = st.user.get("name") or email
        provider = "google"
    else:
        email = github_user["email"]
        name = github_user["name"]
        provider = "github"

    role = "admin" if email in admins else "user"
    if st.session_state.get("_recorded") != email:
        db.record_login(email, name, role)
        st.session_state["_recorded"] = email
    return {"email": email, "name": name, "role": role, "provider": provider}


USER = login_gate()
IS_ADMIN = USER["role"] == "admin"

# =====================================================================
# 3. MUAT DATA DARI TiDB CLOUD
#    Dashboard hanya memakai DATA UJI (Model_Predictions) dan sentimen dari
#    HASIL PREDIKSI model terhadap teks ulasan. Rating bintang (score) dan
#    label hasil konversi rating TIDAK dipakai sebagai sentimen dashboard.
# =====================================================================

if not mysql_source.configured():
    st.error("Konfigurasi TiDB Cloud belum tersedia. Isi [mysql] pada .streamlit/secrets.toml.")
    st.stop()

try:
    db.init_db()
    full_df = mysql_source.load_reviews()          # hanya dipakai sebagai referensi teks/tanggal/aplikasi (join reviewId)
    if full_df.empty:
        raise ValueError("Fact_Reviews di TiDB Cloud kosong.")
    svm_df = mysql_source.load_model_predictions("SVM")
    xlm_df = mysql_source.load_model_predictions("XLM-RoBERTa")
    DATA_SOURCE = "TiDB Cloud"
except Exception as exc:
    st.error(f"Tidak dapat membaca TiDB Cloud: {exc}")
    st.info("Dashboard tidak menggunakan CSV fallback. Periksa kredensial, TLS, tabel, dan data di TiDB Cloud.")
    st.stop()

if svm_df is None or svm_df.empty or xlm_df is None or xlm_df.empty:
    st.error("Hasil prediksi data uji SVM dan/atau XLM-RoBERTa belum tersedia di tabel Model_Predictions. "
             "Jalankan migrate_to_tidb.py dengan file prediksi terlebih dahulu. "
             "Dashboard tidak akan memakai rating sebagai pengganti prediksi.")
    st.stop()


def _usable(df: pd.DataFrame) -> pd.DataFrame:
    """Baris prediksi yang punya teks/tanggal/aplikasi (hasil join ke Fact_Reviews) dan label valid."""
    out = df.dropna(subset=["at", "app_name", "pred"]).copy()
    out["sentiment"] = out["pred"].map(LABEL_TO_SENT)
    return out.dropna(subset=["sentiment"])


TEST_DATA = {SOURCE_SVM: _usable(svm_df), SOURCE_XLM: _usable(xlm_df)}
for _name, _raw in ((SOURCE_SVM, svm_df), (SOURCE_XLM, xlm_df)):
    if TEST_DATA[_name].empty:
        st.error(f"{_name}: tidak ada baris dengan tanggal/aplikasi/prediksi yang valid.")
        st.stop()
DATA_NOTICES = [
    f"{_name}: {fmt(len(_raw) - len(TEST_DATA[_name]))} baris prediksi dilewati karena reviewId tidak ditemukan "
    f"di Fact_Reviews atau tanggal/prediksi tidak valid."
    for _name, _raw in ((SOURCE_SVM, svm_df), (SOURCE_XLM, xlm_df))
    if len(_raw) != len(TEST_DATA[_name])
]

# =====================================================================
# 4. SIDEBAR: NAVIGASI (+ SUMBER SENTIMEN hanya di Beranda & Perbandingan Aplikasi)
# =====================================================================
PAGES = ["Beranda", "Perbandingan Aplikasi", "Tren Waktu", "Kata Kunci", "Evaluasi Model"]
if IS_ADMIN:
    PAGES.append("Admin Panel")
ICONS = {"Beranda": "🏠", "Perbandingan Aplikasi": "📈", "Tren Waktu": "🗓️",
         "Kata Kunci": "🏷️", "Evaluasi Model": "✅", "Admin Panel": "🛠️"}

# Pilihan sumber disimpan di session_state "sent_source" (bukan di widget) supaya tetap
# dipakai untuk perhitungan di halaman lain walau pemilihnya hanya tampil di 2 halaman.
if st.session_state.get("sent_source") not in SOURCE_OPTIONS:
    st.session_state["sent_source"] = SOURCE_SVM


def _on_source_change():
    st.session_state["sent_source"] = st.session_state["_w_sent_source"]


with st.sidebar:
    page = st.radio("Menu", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}",
                    label_visibility="collapsed")
    st.caption("Sumber data: **TiDB Cloud**")
    st.markdown("---")
    if page in PAGES_WITH_SOURCE:
        st.session_state["_w_sent_source"] = st.session_state["sent_source"]
        st.selectbox(
            "Sumber sentimen", SOURCE_OPTIONS, key="_w_sent_source", on_change=_on_source_change,
            help="Sentimen berasal dari hasil prediksi model terhadap teks ulasan pada data uji "
                 "(bukan dari rating bintang).",
        )
        st.markdown("---")
    st.caption(f"{'Admin' if IS_ADMIN else 'Pengguna'}: **{USER['name']}**  \n{USER['email']}")
    if USER["provider"] == "google":
        st.button("Keluar", on_click=st.logout, width="stretch")
    else:
        if st.button("Keluar", width="stretch"):
            st.session_state.pop("github_user", None)
            st.session_state.pop("_recorded", None)
            st.rerun()

source = st.session_state["sent_source"]
base = TEST_DATA[source].copy()          # data uji + sentimen hasil prediksi model terpilih

# =====================================================================
# 5. FILTER TANGGAL
#    Rentang tanggal disimpan di session_state ("date_start"/"date_end") dan dipakai bersama
#    oleh semua halaman. Batas tanggal dihitung dari gabungan data uji kedua model sehingga
#    tidak berubah ketika sumber sentimen diganti.
# =====================================================================
_all_dates = pd.concat([TEST_DATA[SOURCE_SVM]["date"], TEST_DATA[SOURCE_XLM]["date"]])
min_d, max_d = _all_dates.min(), _all_dates.max()
DATE_FORMAT = "DD/MM/YYYY"


def _clamp(d, lo, hi):
    return max(lo, min(hi, d))


def _on_date_start():
    st.session_state["date_start"] = st.session_state["_w_date_start"]


def _on_date_end():
    st.session_state["date_end"] = st.session_state["_w_date_end"]


def _reset_dates():
    st.session_state["date_start"], st.session_state["date_end"] = min_d, max_d


def date_filter():
    """Dua date picker (Dari / Sampai) + tombol atur ulang. Mengembalikan (tanggal_awal, tanggal_akhir)."""
    ss = st.session_state
    start = _clamp(ss.get("date_start", min_d), min_d, max_d)
    end = _clamp(ss.get("date_end", max_d), min_d, max_d)
    if start > end:                                  # tanggal awal tidak boleh melewati tanggal akhir
        start, end = min(start, end), max(start, end)
    ss["date_start"], ss["date_end"] = start, end
    # Widget dibuat ulang tiap halaman, jadi nilainya diisi dari state bersama sebelum dirender.
    ss["_w_date_start"], ss["_w_date_end"] = start, end

    c1, c2, c3, _ = st.columns([1, 1, 0.8, 2.2], vertical_alignment="bottom")
    c1.date_input("Dari tanggal", key="_w_date_start", min_value=min_d, max_value=end,
                  format=DATE_FORMAT, on_change=_on_date_start)
    c2.date_input("Sampai tanggal", key="_w_date_end", min_value=start, max_value=max_d,
                  format=DATE_FORMAT, on_change=_on_date_end)
    c3.button("Atur ulang", on_click=_reset_dates, width="stretch",
              help="Kembalikan ke seluruh rentang tanggal data uji.")
    return ss["date_start"], ss["date_end"]


def page_header(title: str, subtitle: str, use_dates: bool = True):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>',
                unsafe_allow_html=True)
    if not use_dates:
        return min_d, max_d
    return date_filter()


def filter_dates(df: pd.DataFrame, d0, d1) -> pd.DataFrame:
    return df[(df["date"] >= d0) & (df["date"] <= d1)]


def source_caption(n: int):
    """Keterangan sumber sentimen (hanya dipanggil di Beranda dan Perbandingan Aplikasi)."""
    st.caption(f"Sumber sentimen: **{source}** · {fmt(n)} ulasan data uji pada rentang tanggal terpilih.")
    for msg in DATA_NOTICES:
        st.caption(f"⚠️ {msg}")


def kpi(col, label, value, sub, color=None):
    dot = f'<span class="dot" style="background:{color}"></span>' if color else ""
    col.markdown(
        f'<div class="kpi"><div class="lbl">{dot}{label}</div>'
        f'<div class="val">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def counts_by_app(df: pd.DataFrame) -> pd.DataFrame:
    ct = pd.crosstab(df["app_name"], df["sentiment"]).reindex(columns=SENTIMENTS, fill_value=0)
    ct["total"] = ct.sum(axis=1)
    return ct.sort_index()


def app_table(ct: pd.DataFrame, with_share: bool = False) -> pd.DataFrame:
    rows = []
    for code, r in ct.iterrows():
        row = {
            "Aplikasi": app_label(code),
            "Total Ulasan": fmt(r["total"]),
            "Positif": f'{fmt(r["positif"])} ({pct(r["positif"] / r["total"] * 100)})',
            "Negatif": f'{fmt(r["negatif"])} ({pct(r["negatif"] / r["total"] * 100)})',
            "Netral": f'{fmt(r["netral"])} ({pct(r["netral"] / r["total"] * 100)})',
        }
        if with_share:
            row["Persentase Positif"] = pct(r["positif"] / r["total"] * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def review_examples(df: pd.DataFrame, per_sentiment: int = 2, max_chars: int = 180) -> pd.DataFrame:
    """Beberapa contoh ulasan sebagai ACUAN pemahaman hasil prediksi (bukan daftar ulasan utama)."""
    rows = []
    for s in SENTIMENTS:
        sub = df[(df["sentiment"] == s) & (df["content"].astype(str).str.strip() != "")]
        if sub.empty:
            continue
        for _, r in sub.sample(min(per_sentiment, len(sub)), random_state=42).iterrows():
            text = " ".join(str(r["content"]).split())
            rows.append({"Prediksi": SENT_TITLE[s], "Aplikasi": app_label(r["app_name"]),
                         "Cuplikan ulasan": text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"})
    return pd.DataFrame(rows)


# =====================================================================
# 6. HALAMAN
# =====================================================================
def page_ikhtisar():
    d0, d1 = page_header("Beranda",
                         "Ringkasan hasil analisis sentimen pada layanan paylater di Indonesia.")
    df = filter_dates(base, d0, d1)
    if df.empty:
        st.warning("Tidak ada data pada rentang tanggal ini.")
        return
    total = len(df)
    c = df["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    source_caption(total)

    cols = st.columns(4)
    kpi(cols[0], "Total Ulasan", fmt(total), "seluruh aplikasi")
    for i, s in enumerate(SENTIMENTS, start=1):
        kpi(cols[i], f"Sentimen {SENT_TITLE[s]}", fmt(c[s]), f"{pct(c[s] / total * 100)} dari total", COLORS[s])

    st.write("")
    left, right = st.columns([1, 1.2])
    with left:
        with st.container(border=True):
            st.markdown("**Distribusi Sentimen Keseluruhan**")
            fig = go.Figure(go.Pie(
                labels=[SENT_TITLE[s] for s in SENTIMENTS], values=[c[s] for s in SENTIMENTS],
                hole=0.62, marker=dict(colors=[COLORS[s] for s in SENTIMENTS]),
                textinfo="percent", textposition="inside", sort=False,
            ))
            style_fig(fig, 360, legend_offset=18, left=16, right=16)
            fig.update_layout(uniformtext=dict(minsize=11, mode="hide"),
                              annotations=[dict(text=f"<b>{fmt(total)}</b><br>Total Ulasan",
                                                x=0.5, y=0.5, showarrow=False, font_size=14)])
            show_chart(fig, key="home_pie")
    with right:
        with st.container(border=True):
            st.markdown("**Ringkasan per Aplikasi**")
            st.dataframe(app_table(counts_by_app(df)), hide_index=True, width="stretch")

    # Ulasan hanya sebagai contoh pendukung: dilipat secara default dan dibatasi 2 per sentimen.
    with st.expander("Contoh ulasan sebagai acuan (opsional)", expanded=False):
        ex = review_examples(df)
        if ex.empty:
            st.caption("Tidak ada teks ulasan pada rentang ini.")
        else:
            st.caption("Cuplikan acak berlabel hasil prediksi model, sekadar membantu memahami arti tiap kategori sentimen.")
            st.dataframe(ex, hide_index=True, width="stretch")

    st.caption("Metrik performa model dihitung pada data uji; komposisi sentimen di atas adalah hasil klasifikasi model, "
               "bukan label dari rating.")


def page_perbandingan():
    d0, d1 = page_header("Perbandingan Aplikasi",
                         "Perbandingan distribusi sentimen pada tiga aplikasi paylater.")
    df = filter_dates(base, d0, d1)
    if df.empty:
        st.warning("Tidak ada data pada rentang tanggal ini.")
        return
    source_caption(len(df))
    ct = counts_by_app(df)
    with st.container(border=True):
        st.markdown("**Distribusi Sentimen per Aplikasi**")
        fig = go.Figure()
        names = [app_label(a) for a in ct.index]
        for s in SENTIMENTS:
            share = (ct[s] / ct["total"] * 100).values
            fig.add_bar(y=names, x=share, name=SENT_TITLE[s], orientation="h",
                        marker_color=COLORS[s], text=[pct(v) for v in share],
                        textposition="inside", insidetextanchor="middle",
                        textfont=dict(color="white", size=13),
                        hovertemplate="%{y} · " + SENT_TITLE[s] + ": %{x:.1f}%<extra></extra>")
        style_fig(fig, 150 + 62 * len(names), x_title="Proporsi ulasan (%)", left=96)
        fig.update_layout(barmode="stack", uniformtext=dict(minsize=11, mode="hide"), bargap=0.35)
        fig.update_xaxes(range=[0, 100], ticksuffix="%")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(fig, key="cmp_bar")

    with st.container(border=True):
        st.markdown("**Detail per Aplikasi**")
        st.dataframe(app_table(ct, with_share=True), hide_index=True, width="stretch")


def trend_matrix(df: pd.DataFrame, mode: str):
    """Agregasi bulanan per sentimen (jumlah atau proporsi) - perhitungan tidak diubah."""
    g = df.groupby(["month", "sentiment"]).size().unstack(fill_value=0).reindex(columns=SENTIMENTS, fill_value=0)
    if mode.startswith("Proporsi"):
        g = g.div(g.sum(axis=1), axis=0) * 100
        return g, ".1f", "Proporsi (%)"
    return g, ",d", "Jumlah ulasan"


def trend_figure(df: pd.DataFrame, mode: str, title: str) -> go.Figure:
    """Satu grafik terpadu: tiga garis sentimen (Negatif, Netral, Positif) terhadap waktu."""
    g, yfmt, ytitle = trend_matrix(df, mode)
    fig = go.Figure()
    for s in ("negatif", "netral", "positif"):
        fig.add_scatter(x=g.index, y=g[s], mode="lines+markers", name=SENT_TITLE[s],
                        line=dict(color=COLORS[s], width=2.5), marker=dict(size=7),
                        hovertemplate=f"{SENT_TITLE[s]}: %{{y:{yfmt}}}<extra></extra>")
    style_fig(fig, 420, title=title, x_title="Bulan", y_title=ytitle)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickformat="%b %Y", hoverformat="%B %Y")
    fig.update_yaxes(rangemode="tozero")
    return fig


def trend_by_app_figure(df: pd.DataFrame, mode: str) -> go.Figure:
    """Tren per aplikasi dalam SATU grafik: satu panel per aplikasi, tiga garis sentimen tiap panel."""
    from plotly.subplots import make_subplots

    codes = sorted(df["app_name"].unique())
    fig = make_subplots(rows=len(codes), cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"<b>{app_label(c)}</b>" for c in codes])
    ytitle = ""
    for i, code in enumerate(codes, start=1):
        g, yfmt, ytitle = trend_matrix(df[df["app_name"] == code], mode)
        for s in ("negatif", "netral", "positif"):
            fig.add_scatter(x=g.index, y=g[s], mode="lines+markers", name=SENT_TITLE[s],
                            legendgroup=s, showlegend=(i == 1),
                            line=dict(color=COLORS[s], width=2.3), marker=dict(size=6),
                            hovertemplate=f"{app_label(code)} · {SENT_TITLE[s]}: %{{y:{yfmt}}}<br>%{{x|%B %Y}}<extra></extra>",
                            row=i, col=1)
    style_fig(fig, 130 + 250 * len(codes), left=72, legend_offset=56)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickformat="%b %Y", showticklabels=True)
    fig.update_xaxes(title_text="Bulan", row=len(codes), col=1)
    fig.update_yaxes(rangemode="tozero")
    fig.update_yaxes(title_text=ytitle, row=(len(codes) + 1) // 2, col=1)
    fig.update_annotations(font_size=14, xanchor="left", x=0.0)   # judul panel rata kiri, tidak menimpa grafik
    return fig


def page_tren():
    d0, d1 = page_header("Tren Waktu", "Pergerakan sentimen dari waktu ke waktu (per bulan).")
    mode = st.radio("Tampilkan sebagai", ["Proporsi (%)", "Jumlah ulasan"], horizontal=True)
    df = filter_dates(base, d0, d1)
    if df.empty:
        st.warning("Tidak ada data pada rentang tanggal ini.")
        return
    if df["month"].nunique() < 2:
        st.info("Rentang tanggal kurang dari dua bulan, grafik tren belum informatif.")

    with st.container(border=True):
        show_chart(trend_figure(df, mode, "Tren Sentimen Berdasarkan Waktu"), key="trend_all")

    with st.container(border=True):
        st.markdown("**Tren per Aplikasi**")
        show_chart(trend_by_app_figure(df, mode), key="trend_per_app")

    peak = (df[df["sentiment"] == "negatif"].groupby("month").size())
    if len(peak):
        st.caption(f"Bulan dengan ulasan negatif terbanyak: **{peak.idxmax():%B %Y}** ({fmt(peak.max())} ulasan).")


@st.cache_data(show_spinner="Menghitung kata kunci...")
def word_freq(texts: tuple[str, ...], extra_stop: tuple[str, ...], min_len: int, bigram: bool = False) -> Counter:
    stop = STOPWORDS | set(extra_stop)
    cnt: Counter = Counter()
    for t in texts:
        toks = re.findall(r"[a-z]+", t.lower())
        if not bigram:
            for w in toks:
                if len(w) >= min_len and w not in stop:
                    cnt[w] += 1
        else:
            # frasa = dua kata yang bersebelahan di teks asli (mis. "terima kasih"); dibuang hanya jika
            # salah satu kata terlalu pendek atau KEDUANYA stopword.
            for a, b in zip(toks, toks[1:]):
                if len(a) < min_len or len(b) < min_len or (a in stop and b in stop) or a == b:
                    continue
                if a in extra_stop or b in extra_stop:
                    continue
                cnt[f"{a} {b}"] += 1
    return cnt


def cloud_image(freq: Counter, color: str):
    wc = WordCloud(width=1000, height=260, background_color=None, mode="RGBA",
                   max_words=40, prefer_horizontal=0.95, relative_scaling=0.5,
                   color_func=lambda *a, **k: color, random_state=42).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.patch.set_alpha(0)
    plt.tight_layout(pad=0)
    return fig


def keyword_examples(sub: pd.DataFrame, words: list[str], max_chars: int = 180) -> pd.DataFrame:
    """Satu contoh ulasan asli untuk tiap kata kunci (sekadar acuan konteks, bukan daftar ulasan)."""
    rows = []
    for rank, w in enumerate(words, start=1):
        hit = sub[sub["clean_text"].str.contains(rf"\b{re.escape(w)}\b", regex=True, na=False)
                  & (sub["content"].astype(str).str.strip() != "")]
        if hit.empty:
            continue
        r = hit.sample(1, random_state=42).iloc[0]
        text = " ".join(str(r["content"]).split())
        rows.append({"Kata kunci": f"{rank}. {w}", "Aplikasi": app_label(r["app_name"]),
                     "Contoh ulasan": text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"})
    return pd.DataFrame(rows)


def highlight_keyword(text: str, kw: str, max_chars: int = 260) -> str:
    """Potong ulasan di sekitar kata kunci dan tebalkan kata tersebut (untuk markdown)."""
    text = " ".join(str(text).split())
    m = re.search(rf"\b{re.escape(kw)}\b", text, flags=re.I)
    if not m:
        return text[:max_chars]
    start = max(0, m.start() - max_chars // 2)
    end = min(len(text), m.end() + max_chars // 2)
    snippet = text[start:end]
    snippet = re.sub(rf"\b{re.escape(kw)}\b", lambda x: f"**{x.group(0)}**", snippet, flags=re.I)
    return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")


def page_kata_kunci():
    d0, d1 = page_header(
        "Kata Kunci",
        "Peringkat 10 kata yang paling sering muncul pada ulasan berdasarkan kategori sentimen hasil prediksi."
    )
    df = filter_dates(base, d0, d1)
    if "clean_text" not in df.columns or df.empty:
        st.warning("Data teks tidak tersedia pada sumber/rentang ini.")
        return

    unit = st.radio("Satuan kata kunci", ["Kata tunggal", "Frasa dua kata"], horizontal=True,
                    help="Frasa dua kata memisahkan konteks, mis. 'terima kasih' vs 'kasih bintang'.")
    bigram = unit == "Frasa dua kata"
    st.caption("Peringkat dihitung dari **frekuensi kemunculan** pada ulasan yang diprediksi model masuk kategori tersebut. "
               "Ini bukan penilaian makna kata: kata yang sama bisa muncul di beberapa kategori dan artinya bergantung "
               "pada konteks kalimat (lihat contoh ulasan di bawah tiap grafik).")

    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    app_opts = ["Semua Aplikasi"] + [app_label(a) for a in sorted(df["app_name"].unique())]
    pick = c1.selectbox("Aplikasi", app_opts)
    extra = c2.text_input("Kata yang disembunyikan (pisahkan koma)", "")
    min_len = c3.slider("Panjang kata minimum", 2, 6, 3)

    if pick != "Semua Aplikasi":
        df = df[df["app_name"].map(app_label) == pick]
    extra_stop = tuple(w.strip().lower() for w in extra.split(",") if w.strip())

    for s in SENTIMENTS:
        texts = tuple(df.loc[df["sentiment"] == s, "clean_text"])
        freq = word_freq(texts, extra_stop, min_len, bigram)
        st.markdown(
            f'<div class="kwbox" style="background:{SOFT[s]}">'
            f'<div class="t" style="color:{COLORS[s]}">Top 10 Kata Kunci Sentimen '
            f'{SENT_TITLE[s]} ({fmt(len(texts))} ulasan)</div></div>',
            unsafe_allow_html=True,
        )

        top_words = freq.most_common(10)
        if not top_words:
            st.caption("Tidak ada kata yang dapat ditampilkan.")
            continue

        ranked_labels = [f"{i}. {word}" for i, (word, _) in enumerate(top_words, start=1)]
        counts = [count for _, count in top_words]
        fig = go.Figure(
            go.Bar(
                x=counts,
                y=ranked_labels,
                orientation="h",
                marker_color=COLORS[s],
                text=[fmt(v) for v in counts],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}<br>Jumlah kemunculan: %{x:,}<extra></extra>",
            )
        )
        style_fig(fig, 430, legend=False, x_title="Jumlah kemunculan", left=150 if bigram else 110, right=72)
        fig.update_xaxes(rangemode="tozero")
        fig.update_yaxes(autorange="reversed", showgrid=False)
        with st.container(border=True):
            show_chart(fig, key=f"keyword_chart_{s}")
            with st.expander(f"Contoh ulasan untuk kata kunci sentimen {SENT_TITLE[s]}", expanded=False):
                ex = keyword_examples(df[df["sentiment"] == s], [w for w, _ in top_words])
                if ex.empty:
                    st.caption("Tidak ada contoh ulasan untuk kata kunci ini.")
                else:
                    st.caption("Satu cuplikan ulasan asli per kata kunci, hanya sebagai acuan konteks.")
                    st.dataframe(ex, hide_index=True, width="stretch")
                    sel = st.selectbox("Lihat beberapa konteks untuk kata/frasa tertentu", [w for w, _ in top_words],
                                       key=f"kw_ctx_{s}_{int(bigram)}")
                    sub = df[df["sentiment"] == s]
                    hit = sub[sub["clean_text"].str.contains(rf"\b{re.escape(sel)}\b", regex=True, na=False)]
                    for _, r in hit.sample(min(3, len(hit)), random_state=42).iterrows():
                        st.markdown(f"- {highlight_keyword(r['content'], sel)}  \n  <small>{app_label(r['app_name'])}</small>",
                                    unsafe_allow_html=True)


# ---------- evaluasi model ----------
def metrics_from_preds(df: pd.DataFrame) -> dict:
    y, p = df["label"].to_numpy(), df["pred"].to_numpy()
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    return {"accuracy": accuracy_score(y, p), "precision": list(pr), "recall": list(rc),
            "f1": list(f1), "support": list(sup),
            "cm": confusion_matrix(y, p, labels=[0, 1, 2]).tolist()}


def mcnemar(svm: pd.DataFrame, xlm: pd.DataFrame):
    """Uji McNemar pada prediksi benar/salah kedua model untuk ulasan yang sama."""
    if "reviewId" in svm.columns and "reviewId" in xlm.columns:
        m = svm[["reviewId", "label", "pred"]].merge(
            xlm[["reviewId", "pred"]], on="reviewId", suffixes=("_svm", "_xlm"))
    elif len(svm) == len(xlm):
        m = pd.DataFrame({"label": svm["label"].values, "pred_svm": svm["pred"].values,
                          "pred_xlm": xlm["pred"].values})
    else:
        return None
    s_ok, x_ok = m["pred_svm"] == m["label"], m["pred_xlm"] == m["label"]
    b = int((s_ok & ~x_ok).sum())   # SVM benar, XLM salah
    c = int((~s_ok & x_ok).sum())   # SVM salah, XLM benar
    if b + c == 0:
        return {"b": b, "c": c, "n": len(m), "p": 1.0, "metode": "-"}
    if b + c < 25:
        p, metode = binomtest(min(b, c), b + c, 0.5).pvalue, "exact binomial"
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p, metode = float(chi2.sf(stat, 1)), "chi-square (koreksi kontinuitas)"
    return {"b": b, "c": c, "n": len(m), "p": p, "metode": metode}


def cm_figure(cm, title):
    names = ["Negatif", "Netral", "Positif"]
    cm = np.array(cm)
    fig = go.Figure(go.Heatmap(z=cm, x=names, y=names, colorscale="Blues", showscale=False,
                               text=cm, texttemplate="%{text}",
                               hovertemplate="Aktual %{y} → Prediksi %{x}: %{z}<extra></extra>"))
    style_fig(fig, 380, title=title, legend=False, x_title="Prediksi", y_title="Aktual", left=84)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def page_evaluasi():
    page_header("Evaluasi Model",
                "Perbandingan kinerja SVM (TF-IDF) dan XLM-RoBERTa pada data uji yang sama.", use_dates=False)
    res = {}
    for name, d in (("SVM", svm_df), ("XLM-RoBERTa", xlm_df)):
        if d is None or d.empty:
            st.error(f"Hasil prediksi {name} belum tersedia di TiDB Cloud. Jalankan migrasi hasil model terlebih dahulu.")
            return
        res[name] = metrics_from_preds(d)
    st.caption(f"Evaluasi dihitung dari prediksi yang tersimpan di TiDB Cloud: SVM {fmt(len(svm_df))} data uji dan XLM-RoBERTa {fmt(len(xlm_df))} data uji.")
    if set(svm_df["reviewId"]) != set(xlm_df["reviewId"]):
        st.warning("Himpunan reviewId data uji SVM dan XLM-RoBERTa tidak identik; perbandingan antar model "
                   "hanya valid untuk ulasan yang sama.")

    rows = []
    for name, r in res.items():
        rows.append({"Model": name, "Accuracy": r["accuracy"],
                     "Precision (macro)": float(np.mean(r["precision"])),
                     "Recall (macro)": float(np.mean(r["recall"])),
                     "F1-Score (macro)": float(np.mean(r["f1"]))})
    summ = pd.DataFrame(rows)

    left, right = st.columns([1.1, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Ringkasan Metrik**")
            st.dataframe(summ.style.format({c: "{:.4f}" for c in summ.columns if c != "Model"})
                         .highlight_max(subset=[c for c in summ.columns if c != "Model"], color="#DDF3E8"),
                         hide_index=True, width="stretch")
            best = summ.loc[summ["F1-Score (macro)"].idxmax(), "Model"]
            st.caption(f"Macro-F1 tertinggi: **{best}**. Sel hijau = nilai terbaik per metrik.")
    with right:
        with st.container(border=True):
            st.markdown("**Radar Chart**")
            cats = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1-Score (macro)"]
            fig = go.Figure()
            palette = {"SVM": "#E08A1E", "XLM-RoBERTa": "#4F7CDB"}
            vals = summ[cats].to_numpy().ravel()
            lo = max(0.0, float(np.floor(vals.min() * 10) / 10) - 0.1)     # rentang radial mengikuti nilai metrik
            hi = min(1.0, float(np.ceil(vals.max() * 10) / 10) + 0.05)
            for _, r in summ.iterrows():
                v = [r[c] for c in cats]
                fig.add_scatterpolar(r=v + v[:1], theta=cats + cats[:1], fill="toself", name=r["Model"],
                                     line_color=palette[r["Model"]], opacity=0.75)
            style_fig(fig, 430, left=84, right=84, legend_offset=66, bottom=108)
            fig.update_layout(polar=dict(radialaxis=dict(range=[lo, hi], tickfont_size=11),
                                         angularaxis=dict(tickfont_size=12, tickvals=cats,
                                                          ticktext=[c.replace(" (macro)", "<br>(macro)") for c in cats])))
            show_chart(fig, key="eval_radar")

    with st.container(border=True):
        st.markdown("**Kinerja per Kelas**")
        names = ["Negatif", "Netral", "Positif"]
        rows = []
        for name, r in res.items():
            for i, k in enumerate(names):
                rows.append({"Model": name, "Kelas": k, "Precision": r["precision"][i],
                             "Recall": r["recall"][i], "F1-Score": r["f1"][i], "Support": int(r["support"][i])})
        st.dataframe(pd.DataFrame(rows).style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}),
                     hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    for col, name in zip((c1, c2), res):
        with col, st.container(border=True):
            if res[name]["cm"] is not None:
                show_chart(cm_figure(res[name]["cm"], f"Confusion Matrix - {name}"), key=f"cm_{name}")
            else:
                st.caption(f"Confusion matrix {name} belum tersedia di TiDB Cloud.")

    with st.container(border=True):
        st.markdown("**Uji Signifikansi (McNemar)**")
        r = mcnemar(svm_df, xlm_df)
        if r is None:
            st.warning("Baris data uji kedua model tidak bisa disejajarkan (tidak ada reviewId dan jumlah baris berbeda).")
        else:
            a, b_, c_ = st.columns(3)
            a.metric("SVM benar, XLM-R salah", fmt(r["b"]))
            b_.metric("SVM salah, XLM-R benar", fmt(r["c"]))
            c_.metric("p-value", f'{r["p"]:.4g}')
            if r["p"] < 0.05:
                st.success(f"Perbedaan akurasi signifikan secara statistik pada α = 0,05 ({r['metode']}, n = {fmt(r['n'])}).")
            else:
                st.info(f"Perbedaan akurasi belum signifikan secara statistik pada α = 0,05 ({r['metode']}, n = {fmt(r['n'])}).")


# =====================================================================
# 7. ROUTER
# =====================================================================
{"Beranda": page_ikhtisar, "Perbandingan Aplikasi": page_perbandingan, "Tren Waktu": page_tren,
 "Kata Kunci": page_kata_kunci, "Evaluasi Model": page_evaluasi,
 "Admin Panel": lambda: admin_panel.render(set(full_df["reviewId"].astype(str)), APP_LABELS, USER)}[page]()