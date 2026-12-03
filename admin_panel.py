"""Halaman Admin Panel: tambah data ulasan, kelola data tambahan, dan lihat pengguna."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import db

BASE_DIR = Path(__file__).resolve().parent
REQUIRED = ["app_name", "at", "content", "score"]

# Data tambahan dibatasi pada satu periode. Data ini hanya disimpan di database (terpisah dari data uji)
# dan TIDAK dipakai dashboard, sehingga hasil evaluasi tidak berubah.
PERIOD_START, PERIOD_END = date(2026, 7, 1), date(2026, 8, 31)
PERIOD_LABEL = "1 Juli - 31 Agustus 2026"


@st.cache_resource(show_spinner=False)
def load_svm_model():
    """Cari model SVM tersimpan (.joblib/.pkl). Kembalikan None kalau tidak ada atau tidak cocok."""
    try:
        import joblib
    except ImportError:
        return None
    roots = [BASE_DIR, BASE_DIR.parent, BASE_DIR.parent / "output_etl"]
    for root in roots:
        if not root.exists():
            continue
        for pat in ("*svm*.joblib", "*svm*.pkl", "*svm*.pickle"):
            for f in sorted(root.rglob(pat)) if root.name == "output_etl" else sorted(root.glob(pat)):
                try:
                    m = joblib.load(f)
                    if hasattr(m, "predict"):
                        return m
                except Exception:
                    continue
    return None


def predict_svm(texts: list[str]):
    model = load_svm_model()
    if model is None:
        return None
    try:
        pred = model.predict(texts)
        rev = {v: k for k, v in db.LABEL_TO_SENT.items()}
        return [int(p) if str(p).lstrip("-").isdigit() else rev.get(str(p).lower()) for p in pred]
    except Exception:
        return None


def _to_code(value: str, app_labels: dict[str, str]) -> str:
    """Nama aplikasi asli (Kredivo/AdaKami/Indodana) atau kode internal -> kode internal (X/Y/Z)."""
    v = str(value).strip()
    by_name = {name.lower(): code for code, name in app_labels.items()}
    if v in app_labels:
        return v
    return by_name.get(v.lower(), v)


def _prepare(df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return None, f"Kolom wajib tidak ada: {', '.join(missing)}"
    out = df.copy()
    out["app_name"] = out["app_name"].astype(str).str.strip()
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out["at"] = pd.to_datetime(out["at"], errors="coerce", format="mixed")   # format tanggal/jam boleh campur
    out["content"] = out["content"].fillna("").astype(str)
    bad = out["score"].isna() | ~out["score"].isin([1, 2, 3, 4, 5]) | out["at"].isna() | (out["content"].str.strip() == "")
    if bad.all():
        return None, "Tidak ada baris valid (cek score 1-5, format tanggal, dan isi ulasan)."
    note = f"{int(bad.sum())} baris dibuang karena skor/tanggal/isi ulasan tidak valid." if bad.any() else None
    out = out[~bad].copy()
    out["score"] = out["score"].astype(int)
    out["clean_text"] = out["content"].map(db.clean_text)
    out = out[out["clean_text"].str.strip() != ""]
    preds = predict_svm(out["clean_text"].tolist())
    out["svm_pred"] = preds if preds is not None else None
    return out, note


def render(existing_ids: set[str], app_labels: dict[str, str], user: dict) -> None:
    st.markdown('<p class="page-title">Admin Panel</p>'
                '<p class="page-sub">Tambah data ulasan, kelola data tambahan, dan lihat pengguna.</p>',
                unsafe_allow_html=True)
    if msg := st.session_state.pop("flash", None):
        st.success(msg)

    tab_add, tab_data, tab_users = st.tabs(["Tambah Data", "List Data", "Pengguna"])

    # ---------------- tambah data ----------------
    with tab_add:
        st.markdown("**Unggah CSV ulasan baru**")
        st.caption("Kolom wajib: `app_name` (Kredivo / AdaKami / Indodana), `at` (tanggal), `content` (teks ulasan), `score` (1-5). "
                   "Kolom `reviewId` opsional (dibuat otomatis kalau kosong).")
        st.info(f"Hanya ulasan periode **{PERIOD_LABEL}** dari Kredivo, AdaKami, dan Indodana yang diterima. "
                "Data tersimpan terpisah dan **tidak dipakai dashboard**, jadi hasil evaluasi tidak berubah.")
        with st.expander("Untuk apa dan bagaimana fitur ini?", expanded=False):
            st.markdown(
                f"""
**Untuk apa**
- Menyimpan ulasan baru periode **{PERIOD_LABEL}** (Kredivo, AdaKami, Indodana) di basis data sebagai data tambahan.
- Data tambahan **tidak ditampilkan di dashboard** dan **tidak ikut perhitungan evaluasi model**, karena bukan data uji.
  Dengan begitu hasil evaluasi yang sudah ditetapkan tetap sama.

**Bagaimana**
1. Siapkan file CSV dengan kolom `app_name`, `at`, `content`, dan `score`. Isinya boleh data mentah, tidak perlu melewati ETL.
2. Unggah file lewat kotak **File CSV** di bawah.
3. Periksa **pratinjau** dan peringatan yang muncul. Baris yang di luar periode, aplikasinya tidak dikenal,
   skornya bukan 1-5, atau ulasannya kosong akan dibuang otomatis.
4. Tekan **Simpan ke database** satu kali, lalu tunggu sampai pesan hijau muncul. Jangan memuat ulang halaman saat proses berjalan.
5. Cek hasilnya di tab **List Data**. Ulasan yang `reviewId`-nya sudah ada tidak disimpan dua kali, jadi aman jika terpaksa mengunggah ulang.

**Catatan**
- Teks ulasan dibersihkan secara sederhana (huruf kecil, hapus URL dan simbol, normalisasi slang) dan disimpan di kolom `clean_text`.
- Prediksi SVM terisi hanya jika file model SVM tersimpan ditemukan oleh aplikasi. Prediksi XLM-RoBERTa tidak dibuat untuk data ini.
"""
            )
        up = st.file_uploader("File CSV", type="csv", key="csv_up")
        if up is not None:
            try:
                raw = pd.read_csv(up)
            except Exception as e:
                st.error(f"CSV tidak bisa dibaca: {e}")
                raw = None
            if raw is not None:
                prepared, note = _prepare(raw)
                if prepared is None:
                    st.error(note)
                else:
                    if note:
                        st.warning(note)
                    prepared["app_name"] = prepared["app_name"].map(lambda v: _to_code(v, app_labels))
                    # Hanya tiga aplikasi yang dikenal dan hanya periode yang ditentukan.
                    unknown = sorted(set(prepared["app_name"]) - set(app_labels))
                    if unknown:
                        st.warning(f"Baris aplikasi tidak dikenal dibuang: {', '.join(unknown)}. "
                                   f"Yang diterima: {', '.join(app_labels.values())}.")
                    prepared = prepared[prepared["app_name"].isin(app_labels)]
                    in_period = prepared["at"].dt.date.between(PERIOD_START, PERIOD_END)
                    if (~in_period).any():
                        st.warning(f"{int((~in_period).sum())} baris dibuang karena tanggalnya di luar {PERIOD_LABEL}.")
                    prepared = prepared[in_period]
                    if prepared.empty:
                        st.error(f"Tidak ada baris yang valid untuk periode {PERIOD_LABEL} dan tiga aplikasi yang dikenal.")
                    else:
                        st.write(f"Pratinjau ({len(prepared)} baris valid):")
                        preview = prepared[["app_name", "at", "score", "content", "clean_text"]].head(10).copy()
                        preview["app_name"] = preview["app_name"].map(lambda c: app_labels.get(str(c), str(c)))
                        st.dataframe(preview, hide_index=True, width="stretch")
                        if st.button("Simpan ke database", type="primary", key="save_csv"):
                            try:
                                with st.spinner(f"Menyimpan {len(prepared):,} ulasan ke database... jangan menutup atau menyentuh halaman ini.".replace(",", ".")):
                                    saved, skipped = db.add_reviews(prepared, user["email"], existing_ids)
                            except Exception as exc:
                                # Tampilkan pesan asli (Streamlit menyembunyikannya kalau error tidak ditangkap).
                                st.error(f"Gagal menyimpan ke database: {type(exc).__name__}: {exc}")
                                st.caption("Transaksi dibatalkan, jadi tidak ada data yang tersimpan. Unggah ulang setelah masalahnya diperbaiki.")
                            else:
                                st.session_state["flash"] = f"{saved} ulasan disimpan, {skipped} dilewati (reviewId sudah ada)."
                                st.rerun()


        if load_svm_model() is None:
            st.caption("Model SVM tersimpan (.joblib) tidak ditemukan, jadi prediksi sentimen untuk data yang diunggah belum dibuat. "
                       "Salin `svm_best_pipeline.joblib` ke folder aplikasi atau `output_etl` untuk mengaktifkan prediksi otomatis.")

    # ---------------- data tambahan ----------------
    with tab_data:
        new = db.load_new_reviews()
        if new.empty:
            st.info("Belum ada data tambahan. Data yang diunggah di tab **Tambah Data** akan muncul di sini.")
        else:
            st.caption(f"Data tambahan periode {PERIOD_LABEL}, terpisah dari dashboard. Pilih baris pada tabel lalu tekan "
                       "tombol hapus bila ada data yang salah unggah.")
            per_app = new["app_name"].map(lambda c: app_labels.get(str(c), str(c))).value_counts()
            cols = st.columns(1 + len(per_app))
            cols[0].metric("Jumlah ulasan tambahan", f"{len(new):,}".replace(",", "."))
            for col, (name, n) in zip(cols[1:], per_app.items()):
                col.metric(name, f"{n:,}".replace(",", "."))
            show = new[["reviewId", "app_name", "at", "score", "sentiment", "content", "added_by"]].copy()
            show["app_name"] = show["app_name"].map(lambda c: app_labels.get(str(c), str(c)))
            show = show.rename(columns={"sentiment": "sentimen (dari rating)"})
            sel = st.dataframe(show, hide_index=True, width="stretch",
                               on_select="rerun", selection_mode="multi-row", key="tbl_new")
            rows = sel.selection.rows if sel and sel.selection else []
            if rows and st.button(f"Hapus {len(rows)} baris terpilih"):
                n = db.delete_reviews(show.iloc[rows]["reviewId"].tolist())
                st.session_state["flash"] = f"{n} ulasan dihapus."
                st.rerun()

    # ---------------- pengguna ----------------
    with tab_users:
        users = db.list_users()
        a, b = st.columns(2)
        a.metric("Total pengguna terdaftar", len(users))
        b.metric("Admin", int((users["role"] == "admin").sum()) if len(users) else 0)
        st.dataframe(users, hide_index=True, width="stretch")
        st.download_button("Unduh daftar pengguna (CSV)", users.to_csv(index=False).encode("utf-8-sig"),
                           "pengguna_dashboard.csv", "text/csv")
        st.caption("Daftar akun yang pernah masuk ke dashboard (email, peran, waktu login). "
                   "Data ini berisi email pribadi. Gunakan seperlunya untuk penelitian dan jangan dibagikan.")