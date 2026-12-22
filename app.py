import json, datetime as dt
from pathlib import Path
import joblib, pandas as pd, streamlit as st

NAMA, NIM = "Isi nama kamu", "Isi NIM kamu"   # ganti dengan identitasmu
BASE = Path(__file__).parent

st.set_page_config(page_title="Cek Risiko Retur", page_icon="📦", layout="wide")

@st.cache_resource
def load():
    meta = json.loads((BASE / "meta.json").read_text())
    return joblib.load(BASE / "model.joblib"), meta

model, meta = load()
opsi, med, modus = meta["options"], meta["defaults"], meta["mode"]

# nama kolom: (label, min, maks, langkah)
ANGKA = {
    "support_contact_count": ("Kontak ke layanan dukungan", 0, 20, 1),
    "survey_satisfaction_score": ("Skor survei kepuasan (1-10)", 1.0, 10.0, 0.1),
    "order_amount_hike_pct": ("Kenaikan nilai pesanan (%)", 0.0, 100.0, 0.1),
    "customer_rating": ("Rating pesanan (1-5)", 1, 5, 1),
    "product_weight_kg": ("Berat produk (kg)", 0.0, 100.0, 0.1),
    "promised_delivery_days": ("Janji lama kirim (hari)", 0, 30, 1),
    "delivery_attempts": ("Percobaan pengiriman", 1, 5, 1),
    "warehouse_processing_hours": ("Proses di gudang (jam)", 0.0, 720.0, 0.5),
    "locker_distance_km": ("Jarak ke loker paket (km)", 0.0, 50.0, 0.1),
    "account_age_months": ("Usia akun (bulan, 21 = lebih dari 20)", 0, 21, 1),
    "estimated_monthly_spend_usd": ("Belanja bulanan (USD)", 0.0, 5000.0, 10.0),
}
PILIHAN = {
    "product_category": "Kategori produk", "order_value_band": "Rentang nilai pesanan",
    "order_priority": "Prioritas", "payment_method": "Metode pembayaran",
    "package_size": "Ukuran paket", "shipping_method": "Metode pengiriman",
    "delivery_status": "Status pengiriman", "customer_city": "Kota",
    "customer_segment": "Segmen pelanggan", "preferred_contact_channel": "Saluran komunikasi",
}
CONTOH = {
    "Pesanan biasa": {},
    "Pelanggan bermasalah": {"support_contact_count": 6, "survey_satisfaction_score": 2.0,
                             "order_amount_hike_pct": 11.0, "customer_rating": 2},
}

def isi_contoh():
    ubah = CONTOH[st.session_state.contoh]
    for k, (_, lo, hi, _s) in ANGKA.items():
        st.session_state[k] = type(lo)(min(max(ubah.get(k, med[k]), lo), hi))
    for k in PILIHAN:
        st.session_state[k] = modus[k]

if "support_contact_count" not in st.session_state:
    st.session_state.contoh = "Pesanan biasa"
    isi_contoh()

def angka(k):
    label, lo, hi, step = ANGKA[k]
    st.number_input(label, lo, hi, step=type(lo)(step), key=k)

def pilih(k):
    st.selectbox(PILIHAN[k], opsi[k], key=k, format_func=str.title)

st.title("📦 Cek risiko retur")
st.caption(f"Capstone Bimbingan Karir Data Science, {NAMA} ({NIM})")
tab_cek, tab_model, tab_info = st.tabs(["Cek pesanan", "Perbandingan model", "Tentang data"])

with tab_cek:
    form, hasil = st.columns([3, 2], gap="large")
    with form:
        st.radio("Mulai dari contoh", list(CONTOH), key="contoh", on_change=isi_contoh, horizontal=True)
        with st.expander("Pengalaman pelanggan", expanded=True):
            a, b = st.columns(2)
            with a: angka("support_contact_count"); angka("order_amount_hike_pct")
            with b: angka("survey_satisfaction_score"); angka("customer_rating")
        with st.expander("Pesanan dan produk"):
            a, b = st.columns(2)
            with a:
                for k in ["product_category", "order_value_band", "order_priority"]: pilih(k)
            with b:
                pilih("payment_method"); pilih("package_size"); angka("product_weight_kg")
            tanggal = st.date_input("Tanggal pesan", dt.date(2026, 12, 1))
        with st.expander("Pengiriman"):
            a, b = st.columns(2)
            with a:
                pilih("shipping_method"); pilih("delivery_status"); angka("promised_delivery_days")
            with b:
                for k in ["delivery_attempts", "warehouse_processing_hours", "locker_distance_km"]: angka(k)
        with st.expander("Profil pelanggan"):
            a, b = st.columns(2)
            with a:
                pilih("customer_city"); pilih("customer_segment"); pilih("preferred_contact_channel")
            with b: angka("account_age_months"); angka("estimated_monthly_spend_usd")

    baris = {k: st.session_state[k] for k in [*ANGKA, *PILIHAN]}
    baris["order_date"] = tanggal.strftime("%m/%d/%Y")

    with hasil:
        # hasil ikut berubah setiap kali input diubah
        p = float(model.predict_proba(pd.DataFrame([baris]))[0, 1])
        with st.container(border=True):
            st.metric("Skor risiko retur", f"{p:.0%}")
            st.progress(p)
            if p >= 0.5:
                st.error("**Berpotensi diretur.** Hubungi pelanggan dan periksa pesanannya.")
            elif p >= 0.3:
                st.warning("**Perlu dipantau.** Belum melewati batas 50%.")
            else:
                st.success("**Kemungkinan tidak diretur.** Proses seperti biasa.")
        st.subheader("Bagaimana jika kontak dukungan berubah?")
        coba = pd.DataFrame([{**baris, "support_contact_count": n} for n in range(11)])
        st.line_chart(pd.DataFrame({"Jumlah kontak": range(11),
                                    "Skor risiko (%)": model.predict_proba(coba)[:, 1] * 100}),
                      x="Jumlah kontak", y="Skor risiko (%)")
        st.caption("Input lain dibuat tetap. Grafik ini menunjukkan perilaku model, bukan sebab-akibat.")

with tab_model:
    # angka disalin dari output notebook; perbarui jika hasil Colab berbeda
    tabel = pd.DataFrame(
        [["Logistic Regression", "Direct", .9034, .9007, .6896, .7812],
         ["Random Forest", "Direct", .9636, .9619, .8896, .9244],
         ["Voting", "Direct", .8976, .9382, .6320, .7553],
         ["Logistic Regression", "Preprocessing", .8214, .6093, .7960, .6903],
         ["Random Forest", "Preprocessing", .9076, .8311, .7912, .8107],
         ["Voting", "Preprocessing", .8824, .7749, .7464, .7604],
         ["Logistic Regression", "Tuning", .8252, .6155, .8016, .6963],
         ["Random Forest", "Tuning", .9076, .8311, .7912, .8107],
         ["Voting", "Tuning", .8824, .7749, .7464, .7604]],
        columns=["Model", "Skenario", "Accuracy", "Precision", "Recall", "F1"])
    metrik = st.segmented_control("Metrik", ["F1", "Recall", "Precision", "Accuracy"], default="F1") or "F1"
    st.bar_chart(tabel, x="Model", y=metrik, color="Skenario", stack=False)
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.info("Skor Direct tidak bisa dipakai karena `return_reason` baru diketahui setelah retur diajukan (data leakage).")
    st.write(f"Model yang dipakai aplikasi: **{meta['model']}** hasil tuning.")

with tab_info:
    st.write("Dataset berisi 25.000 pesanan. Sekitar 25% diajukan retur, sehingga metrik utamanya F1.")
    st.subheader("Fitur paling berpengaruh")
    nama = {**{k: v[0] for k, v in ANGKA.items()}, **PILIHAN}
    imp = pd.Series(meta["importance"]).rename(index=nama)
    st.bar_chart(imp, horizontal=True, x_label="Penurunan F1 saat fitur diacak", sort=False)
    st.caption("Prediksi diasumsikan dilakukan setelah pesanan diterima dan sebelum retur diajukan.")
