"""Module 5 ML Studio — Versi Streamlit (sesuai Modul 6 UMM).

Jalankan dari folder ``streamlit_app``:
    python src/train_and_save.py --tabular-csv path/ke/tabular.csv --citra-zip path/ke/citra.zip
    streamlit run src/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import zipfile
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Module 5 ML Studio — Streamlit",
    page_icon="📊",
    layout="wide",
)


def clean_review_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_text_artifacts():
    vec_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    clf_path = MODELS_DIR / "text_model.pkl"
    if not (vec_path.exists() and clf_path.exists()):
        return None, None
    return joblib.load(vec_path), joblib.load(clf_path)


@st.cache_resource
def load_tabular_artifacts():
    prep_path = MODELS_DIR / "tabular_preprocessor.pkl"
    clf_path = MODELS_DIR / "tabular_model.pkl"
    if not (prep_path.exists() and clf_path.exists()):
        return None, None
    return joblib.load(prep_path), joblib.load(clf_path)


@st.cache_resource
def load_bonus_bundle():
    path = MODELS_DIR / "bonus_bundle.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_resource
def load_image_labels() -> list[str]:
    lbl_path = MODELS_DIR / "image_labels.json"
    if lbl_path.exists():
        return json.loads(lbl_path.read_text(encoding="utf-8"))
    return ["Batu", "Gunting", "Kertas"]


@st.cache_resource
def load_mobilenet_imagenet():
    from tensorflow.keras.applications import MobileNetV2, mobilenet_v2

    model = MobileNetV2(weights="imagenet")
    return model, mobilenet_v2


def render_overview() -> None:
    st.title("Module 5 ML Studio")
    st.write(
        "Versi **Streamlit** dari dashboard multi-model Modul 5 & Modul 6 "
        "(**Batu-Gunting-Kertas**, **Text Sentiment**, **Adult Income tabular.csv**, dan **Bonus Iris/Wine**)."
    )

    artifacts = {
        "Image Keras (`image_mobilenetv2.keras`)": (MODELS_DIR / "image_mobilenetv2.keras").exists(),
        "Text (`tfidf_vectorizer.pkl` + `text_model.pkl`)": (MODELS_DIR / "text_model.pkl").exists(),
        "Tabular (`tabular_preprocessor.pkl` + `tabular_model.pkl`)": (MODELS_DIR / "tabular_model.pkl").exists(),
        "Bonus (`bonus_bundle.pkl`)": (MODELS_DIR / "bonus_bundle.pkl").exists(),
    }

    cols = st.columns(4)
    for col, (label, ready) in zip(cols, artifacts.items()):
        with col:
            st.metric("Status", "Siap" if ready else "Belum dibuat")
            st.caption(label)

    if not any(list(artifacts.values())[1:]):
        st.warning(
            "File `.pkl` belum ditemukan di `src/models/`. "
            "Jalankan dulu: `python src/train_and_save.py`"
        )


def render_image_lab() -> None:
    st.header("Task 1 · Image Classification (Batu · Gunting · Kertas)")
    st.caption(
        "Sesuai Modul 6 hal. 8, model MobileNetV2 Keras disimpan dengan `model.save()` (`.keras`), "
        "bukan `.pkl`."
    )

    labels = load_image_labels()
    custom_model_path = MODELS_DIR / "image_mobilenetv2.keras"

    tab_pred, tab_dataset = st.tabs(["Prediksi Gambar", "Upload Dataset ZIP"])

    with tab_dataset:
        st.write(
            "Upload file `citra.zip` berisi subfolder **`Batu/`**, **`Gunting/`**, **`Kertas/`** "
            "(atau `rock/`, `scissors/`, `paper/`) untuk melihat ringkasan jumlah gambar."
        )
        zip_file = st.file_uploader("Upload citra.zip", type=["zip"])
        if zip_file is not None:
            with zipfile.ZipFile(zip_file) as zf:
                counts: dict[str, int] = {}
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    ext = Path(info.filename).suffix.lower()
                    if ext not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                        continue
                    parts = [p for p in Path(info.filename).parts if not p.startswith((".", "__"))]
                    if len(parts) >= 2:
                        cls = parts[-2]
                        counts[cls] = counts.get(cls, 0) + 1
                if counts:
                    df_ds = pd.DataFrame(
                        [{"Kelas": k, "Jumlah Gambar": v} for k, v in sorted(counts.items())]
                    )
                    st.dataframe(df_ds, hide_index=True, use_container_width=True)
                    st.bar_chart(df_ds.set_index("Kelas"))
                    st.info(
                        "Untuk melatih model `.keras` dari ZIP ini di Google Colab, jalankan:\n"
                        "`!python train_and_save.py --citra-zip citra.zip --image-epochs 10`"
                    )
                else:
                    st.warning("Tidak ditemukan gambar di dalam subfolder ZIP.")

    with tab_pred:
        uploaded = st.file_uploader(
            "Upload gambar Batu / Gunting / Kertas (JPG/PNG/WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.image(img, caption=f"{uploaded.name} ({img.size[0]}×{img.size[1]})", use_container_width=True)
            with col2:
                if st.button("Klasifikasi Gambar", type="primary"):
                    try:
                        import tensorflow as tf

                        with st.spinner("Memuat MobileNetV2..."):
                            if custom_model_path.exists():
                                model = tf.keras.models.load_model(custom_model_path)
                                arr = np.expand_dims(
                                    np.asarray(img.resize((224, 224)), dtype=np.float32), axis=0
                                )
                                probs = model.predict(arr, verbose=0)[0]
                                class_names = (
                                    labels
                                    if len(labels) == len(probs)
                                    else [f"Class {i}" for i in range(len(probs))]
                                )
                                best_idx = int(np.argmax(probs))
                                st.success(
                                    f"Prediksi: **{class_names[best_idx]}** ({probs[best_idx] * 100:.1f}%)"
                                )
                                df_res = pd.DataFrame({"Kelas": class_names, "Probability": probs})
                                st.bar_chart(df_res.set_index("Kelas"))
                            else:
                                model, mv2 = load_mobilenet_imagenet()
                                arr = np.asarray(img.resize((224, 224)), dtype=np.float32)
                                arr = mv2.preprocess_input(np.expand_dims(arr, axis=0))
                                preds = model.predict(arr, verbose=0)
                                decoded = mv2.decode_predictions(preds, top=5)[0]
                                st.subheader("Top-5 MobileNetV2 (ImageNet)")
                                df_res = pd.DataFrame(
                                    [{"Label": label, "Confidence": float(score)} for (_, label, score) in decoded]
                                )
                                st.dataframe(df_res, hide_index=True, use_container_width=True)
                                st.bar_chart(df_res.set_index("Label"))
                    except ImportError:
                        st.error("Library `tensorflow` belum terpasang. Jalankan `pip install tensorflow`.")


def render_text_lab() -> None:
    st.header("Task 2 · Text Classification (Sentiment)")
    st.caption("Memuat `tfidf_vectorizer.pkl` dan `text_model.pkl` menggunakan `joblib.load()`.")

    vectorizer, clf = load_text_artifacts()
    if vectorizer is None or clf is None:
        st.warning("Jalankan `python src/train_and_save.py` terlebih dahulu untuk membuat file `.pkl`.")
        return

    review = st.text_area(
        "Masukkan ulasan produk",
        value="Battery lasts all day and shipping was super fast, really happy!",
        height=110,
    )
    if st.button("Prediksi Sentiment", type="primary"):
        cleaned = clean_review_text(review)
        X_vec = vectorizer.transform([cleaned])
        pred = clf.predict(X_vec)[0]
        probs = clf.predict_proba(X_vec)[0]
        classes = list(clf.classes_)

        st.success(f"Hasil prediksi: **{pred.upper()}**")
        st.caption(f"Teks setelah preprocessing: `{cleaned}`")
        df_probs = pd.DataFrame({"Sentiment": classes, "Probability": probs})
        st.bar_chart(df_probs.set_index("Sentiment"))


def render_tabular_lab() -> None:
    st.header("Task 3 · Tabular Classification (Adult Income)")
    st.caption(
        "Memuat `tabular_preprocessor.pkl` dan `tabular_model.pkl` sesuai skema asli `tabular.csv` "
        "(`educational-num`, `gender`, `income_>50K`)."
    )

    preprocessor, clf = load_tabular_artifacts()
    if preprocessor is None or clf is None:
        st.warning("Jalankan `python src/train_and_save.py` terlebih dahulu untuk membuat file `.pkl`.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.slider("Age", 17, 90, 42)
        hours = st.slider("Hours per week", 1, 99, 45)
        cap_gain = st.number_input("Capital gain ($)", 0, 100000, 5000, step=500)
    with c2:
        edu_options = {
            "Preschool": 1,
            "1st-4th": 2,
            "5th-6th": 3,
            "7th-8th": 4,
            "9th": 5,
            "10th": 6,
            "11th": 7,
            "12th": 8,
            "HS-grad": 9,
            "Some-college": 10,
            "Assoc-voc": 11,
            "Assoc-acdm": 12,
            "Bachelors": 13,
            "Masters": 14,
            "Prof-school": 15,
            "Doctorate": 16,
        }
        education = st.selectbox("Education", list(edu_options.keys()), index=12)
        workclass = st.selectbox(
            "Workclass",
            ["Private", "Self-emp-not-inc", "Self-emp-inc", "Local-gov", "State-gov", "Federal-gov", "Without-pay", ""],
        )
        gender = st.selectbox("Gender", ["Male", "Female"])
    with c3:
        marital = st.selectbox(
            "Marital status",
            [
                "Married-civ-spouse",
                "Never-married",
                "Divorced",
                "Widowed",
                "Separated",
                "Married-spouse-absent",
                "Married-AF-spouse",
            ],
        )
        occupation = st.selectbox(
            "Occupation",
            [
                "Exec-managerial",
                "Prof-specialty",
                "Craft-repair",
                "Adm-clerical",
                "Sales",
                "Other-service",
                "Machine-op-inspct",
                "Transport-moving",
                "Handlers-cleaners",
                "Farming-fishing",
                "Tech-support",
                "Protective-serv",
                "Priv-house-serv",
                "Armed-Forces",
                "",
            ],
        )

    if st.button("Prediksi Pendapatan", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "age": age,
                    "workclass": np.nan if workclass == "" else workclass,
                    "education": education,
                    "educational-num": edu_options[education],
                    "marital-status": marital,
                    "occupation": np.nan if occupation == "" else occupation,
                    "gender": gender,
                    "capital-gain": cap_gain,
                    "hours-per-week": hours,
                }
            ]
        )
        X_t = preprocessor.transform(row)
        prob_gt50k = float(clf.predict_proba(X_t)[0][1])
        label = ">50K (1)" if prob_gt50k >= 0.5 else "<=50K (0)"
        st.metric("Prediksi income_>50K", label, f"Probabilitas >50K: {prob_gt50k * 100:.1f}%")
        st.progress(min(1.0, max(0.0, prob_gt50k)))


def render_bonus_lab() -> None:
    st.header("Bonus · Benchmark Multi-Model")
    st.caption("Membandingkan 3 model scikit-learn pada dataset Iris & Wine dari `bonus_bundle.pkl`.")

    bundle = load_bonus_bundle()
    if bundle is None:
        st.warning("Jalankan `python src/train_and_save.py` terlebih dahulu untuk membuat `bonus_bundle.pkl`.")
        return

    ds_key = st.radio("Pilih dataset", ["iris", "wine"], horizontal=True, format_func=lambda s: s.title())
    info = bundle[ds_key]
    df_metrics = pd.DataFrame(info["metrics"]).sort_values("Accuracy", ascending=False)
    st.subheader("Leaderboard Model")
    st.dataframe(df_metrics, hide_index=True, use_container_width=True)
    st.bar_chart(df_metrics.set_index("Model")[["Accuracy", "Macro F1"]])


def main() -> None:
    st.sidebar.title("Module 5 Studio")
    page = st.sidebar.radio(
        "Pilih Halaman",
        ["Ringkasan", "Image Lab", "Text Lab", "Tabular Lab", "Bonus Benchmark"],
    )
    st.sidebar.divider()
    st.sidebar.caption("Streamlit + PDM · Modul 6")

    if page == "Ringkasan":
        render_overview()
    elif page == "Image Lab":
        render_image_lab()
    elif page == "Text Lab":
        render_text_lab()
    elif page == "Tabular Lab":
        render_tabular_lab()
    else:
        render_bonus_lab()


if __name__ == "__main__":
    main()
