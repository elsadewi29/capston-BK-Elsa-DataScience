import json, datetime as dt
from pathlib import Path
import altair as alt
import joblib, pandas as pd, streamlit as st

NAMA, NIM, PRODI = "ELSA DEWI ANGGRAINI", "A12.2023.07114", "Sistem Informasi - S1"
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

# pertahankan isian saat pindah halaman
st.session_state.setdefault("tanggal", dt.date(2026, 12, 1))
for k in ["contoh", "tanggal", *ANGKA, *PILIHAN]:
    st.session_state[k] = st.session_state[k]

st.markdown("""<style>
.stApp {background: radial-gradient(circle at 70% 0%, #3A2A37 0%, #1D171C 45%, #140F14 100%);}
[data-testid="stSidebar"] {border-right: 1px solid #33272F;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: .65rem 1rem; border-radius: 12px; width: 100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: linear-gradient(90deg, #8A5C7E, #2A1D28);}
[class*="st-key-kartu"] {background: #100C10; border: 1px solid #40333D; border-radius: 18px; padding: 1.1rem;}
[data-testid="stMetricValue"] {font-size: 2.6rem;}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📦 Retur Insight")
    halaman = st.radio("Menu", ["Dashboard", "Perbandingan model", "Tentang data"], label_visibility="collapsed")
    st.divider()
    st.caption(f"{NAMA}  \n{NIM}  \n{PRODI}")

def area(data, x, y, sumbu_x, sumbu_y):
    warna = alt.Gradient(gradient="linear", x1=0, x2=0, y1=1, y2=0,
                         stops=[alt.GradientStop(color="rgba(181,123,166,0)", offset=0),
                                alt.GradientStop(color="rgba(181,123,166,0.55)", offset=1)])
    g = alt.Chart(data).mark_area(line={"color": "#E7C3DD"}, color=warna, point={"color": "#F6DDEF"}).encode(
        x=alt.X(x, title=sumbu_x), y=alt.Y(y, title=sumbu_y, scale=alt.Scale(domain=[0, 100])), tooltip=[x, y])
    st.altair_chart(g.properties(height=260, background="transparent"), width="stretch")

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

if halaman == "Dashboard":
    st.title("Cek risiko retur")
    st.caption("Ringkasan risiko untuk satu pesanan")
    baris = {k: st.session_state[k] for k in [*ANGKA, *PILIHAN]}
    baris["order_date"] = st.session_state.tanggal.strftime("%m/%d/%Y")
    p = float(model.predict_proba(pd.DataFrame([baris]))[0, 1])
    terbaik = tabel[(tabel.Model == meta["model"]) & (tabel.Skenario == "Tuning")].iloc[0]

    a, b, c = st.columns(3)
    with a.container(key="kartu_skor", height=190):
        st.metric("Skor risiko retur", f"{p:.0%}")
        st.progress(p)
    with b.container(key="kartu_status", height=190):
        status, saran = (("Berpotensi diretur", "Hubungi pelanggan dan periksa pesanannya.") if p >= 0.5 else
                         ("Perlu dipantau", "Belum melewati batas 50%.") if p >= 0.3 else
                         ("Kemungkinan aman", "Proses pesanan seperti biasa."))
        st.subheader(status)
        st.write(saran)
    with c.container(key="kartu_mutu", height=190):
        st.metric(f"F1 {meta['model']}", f"{terbaik.F1:.3f}")
        st.caption(f"Precision {terbaik.Precision:.3f}, recall {terbaik.Recall:.3f} (data uji)")

    with st.container(key="kartu_grafik"):
        st.subheader("Skor risiko menurut jumlah kontak dukungan")
        coba = pd.DataFrame([{**baris, "support_contact_count": n} for n in range(11)])
        area(pd.DataFrame({"kontak": range(11), "risiko": model.predict_proba(coba)[:, 1] * 100}),
             "kontak:O", "risiko:Q", "Jumlah kontak", "Skor risiko (%)")
        st.caption("Input lain dibuat tetap. Ini perilaku model, bukan sebab-akibat.")

    with st.container(key="kartu_form"):
        st.subheader("Data pesanan")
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
            st.date_input("Tanggal pesan", key="tanggal")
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

elif halaman == "Perbandingan model":
    st.title("Perbandingan 9 model")
    with st.container(key="kartu_banding"):
        metrik = st.segmented_control("Metrik", ["F1", "Recall", "Precision", "Accuracy"], default="F1") or "F1"
        st.bar_chart(tabel, x="Model", y=metrik, color="Skenario", stack=False)
        st.dataframe(tabel, hide_index=True, width="stretch")
    st.info("Skor Direct tidak bisa dipakai karena `return_reason` baru diketahui setelah retur diajukan (data leakage).")

else:
    st.title("Tentang data")
    st.write("Dataset berisi 25.000 pesanan. Sekitar 25% diajukan retur, sehingga metrik utamanya F1.")
    st.subheader("Fitur paling berpengaruh")
    nama = {**{k: v[0] for k, v in ANGKA.items()}, **PILIHAN}
    imp = pd.Series(meta["importance"]).rename(index=nama)
    st.bar_chart(imp, horizontal=True, x_label="Penurunan F1 saat fitur diacak", sort=False)
    st.caption("Prediksi diasumsikan dilakukan setelah pesanan diterima dan sebelum retur diajukan.")
