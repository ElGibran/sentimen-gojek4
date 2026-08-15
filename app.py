"""
Aplikasi Streamlit — Analisis Sentimen Review Gojek
Model: Pipeline sklearn (TF-IDF + LinearSVC/SVM)
"""

import io
import joblib
import pandas as pd
import streamlit as st
import altair as alt

from utils.preprocessing import clean_text, clean_batch

# ------------------------------------------------------------------
# Konfigurasi halaman
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis Sentimen Review Gojek",
    page_icon="🛵",
    layout="wide",
)

MODEL_PATH = "model/svm_tfidf_model.pkl"

# Mapping label hasil prediksi model (0/1/2) -> nama kelas.
# Urutan ini disimpulkan dari pengujian model: 0 = Negatif, 1 = Netral, 2 = Positif.
# Sesuaikan jika label asli training kamu berbeda.
LABEL_MAP = {0: "Negatif", 1: "Netral", 2: "Positif"}
LABEL_COLOR = {"Negatif": "#e74c3c", "Netral": "#f1c40f", "Positif": "#2ecc71"}


# ------------------------------------------------------------------
# Load model (cache supaya tidak reload tiap interaksi)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path: str):
    return joblib.load(path)


def predict_texts(model, texts):
    cleaned = clean_batch(texts)
    preds = model.predict(cleaned)
    labels = [LABEL_MAP.get(p, str(p)) for p in preds]

    # LinearSVC tidak punya predict_proba, tapi punya decision_function
    # yang bisa dipakai sebagai indikator confidence relatif.
    try:
        scores = model.decision_function(cleaned)
    except Exception:
        scores = None

    return labels, scores


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.title("🛵 Gojek Sentiment")
    st.markdown(
        "Aplikasi ini memprediksi sentimen review pengguna Gojek "
        "menggunakan model **SVM (LinearSVC) + TF-IDF**."
    )
    st.divider()
    st.subheader("Tentang Model")
    st.markdown(
        "- Algoritma: `LinearSVC`\n"
        "- Fitur: `TfidfVectorizer` (n-gram 1–3)\n"
        "- Kelas: Negatif, Netral, Positif"
    )
    st.divider()
    st.caption("Dibuat dengan Streamlit")

st.title("Analisis Sentimen Review Gojek")
st.write(
    "Masukkan satu review secara manual, atau unggah file CSV berisi "
    "banyak review untuk diprediksi sekaligus."
)

# Load model sekali di awal
try:
    model = load_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan file svm_tfidf_model.pkl ada di folder `model/`."
    )
    st.stop()

tab_single, tab_batch = st.tabs(["📝 Prediksi Satu Review", "📂 Prediksi Batch (CSV)"])

# ------------------------------------------------------------------
# TAB 1 — Prediksi satu review
# ------------------------------------------------------------------
with tab_single:
    st.subheader("Prediksi Satu Review")

    example = st.selectbox(
        "Coba contoh review (opsional):",
        [
            "-- pilih contoh --",
            "Driver ramah dan cepat sampai, terima kasih Gojek!",
            "Aplikasi sering error dan driver lama banget datangnya, kecewa",
            "Lumayan, kadang bagus kadang lambat",
        ],
    )

    default_text = "" if example == "-- pilih contoh --" else example
    user_text = st.text_area(
        "Tulis review di sini:",
        value=default_text,
        height=120,
        placeholder="Contoh: Pelayanan driver sangat memuaskan, aplikasi juga mudah dipakai",
    )

    if st.button("Prediksi Sentimen", type="primary"):
        if not user_text.strip():
            st.warning("Tulis dulu review-nya sebelum prediksi ya.")
        else:
            labels, scores = predict_texts(model, [user_text])
            label = labels[0]

            st.markdown(
                f"### Hasil: :{'red' if label=='Negatif' else 'orange' if label=='Netral' else 'green'}"
                f"[{label}]"
            )

            with st.expander("Lihat teks setelah preprocessing"):
                st.code(clean_text(user_text))

            if scores is not None:
                score_df = pd.DataFrame(
                    {
                        "Kelas": [LABEL_MAP[i] for i in range(len(scores[0]))],
                        "Skor Decision Function": scores[0],
                    }
                )
                chart = (
                    alt.Chart(score_df)
                    .mark_bar()
                    .encode(
                        x="Kelas",
                        y="Skor Decision Function",
                        color=alt.Color(
                            "Kelas",
                            scale=alt.Scale(
                                domain=list(LABEL_COLOR.keys()),
                                range=list(LABEL_COLOR.values()),
                            ),
                            legend=None,
                        ),
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart, use_container_width=True)
                st.caption(
                    "Skor decision function menunjukkan seberapa jauh teks dari "
                    "batas antar kelas (bukan probabilitas asli)."
                )

# ------------------------------------------------------------------
# TAB 2 — Prediksi batch dari CSV
# ------------------------------------------------------------------
with tab_batch:
    st.subheader("Prediksi Batch dari File CSV")
    st.write(
        "Unggah file CSV yang punya kolom berisi teks review. "
        "Setelah diprediksi, hasilnya bisa diunduh kembali sebagai CSV."
    )

    uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
            df = None

        if df is not None:
            st.write("Pratinjau data:")
            st.dataframe(df.head(), use_container_width=True)

            text_col = st.selectbox(
                "Pilih kolom yang berisi teks review:", df.columns.tolist()
            )

            if st.button("Prediksi Semua Review", type="primary"):
                with st.spinner("Memprediksi..."):
                    texts = df[text_col].astype(str).tolist()
                    labels, scores = predict_texts(model, texts)
                    df["sentimen_prediksi"] = labels

                st.success(f"Selesai memprediksi {len(df)} review.")
                st.dataframe(df, use_container_width=True)

                # Ringkasan distribusi sentimen
                dist = df["sentimen_prediksi"].value_counts().reset_index()
                dist.columns = ["Sentimen", "Jumlah"]

                col1, col2 = st.columns([1, 1])
                with col1:
                    chart = (
                        alt.Chart(dist)
                        .mark_bar()
                        .encode(
                            x="Sentimen",
                            y="Jumlah",
                            color=alt.Color(
                                "Sentimen",
                                scale=alt.Scale(
                                    domain=list(LABEL_COLOR.keys()),
                                    range=list(LABEL_COLOR.values()),
                                ),
                                legend=None,
                            ),
                        )
                        .properties(height=350, title="Distribusi Sentimen")
                    )
                    st.altair_chart(chart, use_container_width=True)
                with col2:
                    pie = (
                        alt.Chart(dist)
                        .mark_arc()
                        .encode(
                            theta="Jumlah",
                            color=alt.Color(
                                "Sentimen",
                                scale=alt.Scale(
                                    domain=list(LABEL_COLOR.keys()),
                                    range=list(LABEL_COLOR.values()),
                                ),
                            ),
                        )
                        .properties(height=350, title="Proporsi Sentimen")
                    )
                    st.altair_chart(pie, use_container_width=True)

                csv_buffer = io.StringIO()
                df.to_csv(csv_buffer, index=False)
                st.download_button(
                    "⬇️ Unduh Hasil Prediksi (CSV)",
                    data=csv_buffer.getvalue(),
                    file_name="hasil_prediksi_sentimen_gojek.csv",
                    mime="text/csv",
                )
