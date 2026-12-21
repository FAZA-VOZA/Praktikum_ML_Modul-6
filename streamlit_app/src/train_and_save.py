"""Skrip training & penyimpanan model sesuai ketentuan Modul 6.

Menghasilkan file artefak di folder ``src/models/``:
- ``tfidf_vectorizer.pkl``    : TfidfVectorizer untuk Task 2 (Text Classification)
- ``text_model.pkl``          : LogisticRegression sentiment classifier (Task 2)
- ``tabular_preprocessor.pkl``: ColumnTransformer (Median/StandardScaler + Mode/OneHot) (Task 3)
- ``tabular_model.pkl``       : MLPClassifier untuk Adult Income tabular.csv (Task 3)
- ``bonus_bundle.pkl``        : Model pembanding untuk Benchmark Bonus (Iris & Wine)
- ``image_mobilenetv2.keras`` : (Opsional via --citra-zip / --citra-dir) Model Keras Batu-Gunting-Kertas
- ``image_labels.json``       : Daftar label kelas untuk model Keras Task 1

Catatan Task 3 (tabular.csv asli):
Skrip ini mendukung kedua format nama kolom:
- ``educational-num`` atau ``education-num``
- ``gender`` atau ``sex``
Nilai kosong (``""``) maupun ``"?"`` otomatis diperlakukan sebagai NaN lalu diimputasi.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def clean_review_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_fallback_text_df() -> pd.DataFrame:
    samples = [
        ("Battery lasts all day and shipping was super fast really happy", "positive"),
        ("Excellent build quality works smoothly right out of the box", "positive"),
        ("Love this product great value for money highly recommended", "positive"),
        ("Customer support solved my issue quickly very satisfied", "positive"),
        ("Screen is crisp and audio sounds amazing worth every penny", "positive"),
        ("Simple setup and reliable performance exceeded my expectations", "positive"),
        ("Fast delivery packaging neat and product works perfectly", "positive"),
        ("Comfortable to use daily and feels very durable", "positive"),
        ("Best purchase this year would definitely buy again", "positive"),
        ("Super quiet motor and very efficient energy usage", "positive"),
        ("Product arrived on time and matches the description", "neutral"),
        ("It works fine for basic tasks nothing too special", "neutral"),
        ("Average quality acceptable for the price paid", "neutral"),
        ("Okay experience delivery was normal packaging standard", "neutral"),
        ("Does what it says neither impressive nor disappointing", "neutral"),
        ("Decent option if you are on a tight budget", "neutral"),
        ("Design looks fine but features are fairly standard", "neutral"),
        ("Works as expected no major issues so far", "neutral"),
        ("Stopped working after two days completely disappointed", "negative"),
        ("Terrible battery life barely lasts an hour waste of money", "negative"),
        ("Package arrived damaged and missing important parts", "negative"),
        ("Very slow performance keeps freezing every few minutes", "negative"),
        ("Poor build quality feels cheap and broke immediately", "negative"),
        ("Customer service never replied to my refund request", "negative"),
        ("Overheating badly during normal usage unsafe product", "negative"),
        ("Wrong item sent and return process is frustrating", "negative"),
    ]
    return pd.DataFrame(samples, columns=["cleaned_review", "sentiments"])


def train_text_model(csv_path: Path | None = None) -> None:
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = build_fallback_text_df()

    df = df.dropna(subset=["cleaned_review", "sentiments"]).copy()
    df["cleaned_review"] = df["cleaned_review"].apply(clean_review_text)
    df["sentiments"] = df["sentiments"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["cleaned_review"])

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_review"],
        df["sentiments"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiments"],
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train_vec, y_train)

    preds = clf.predict(X_test_vec)
    print(
        f"[Task 2 - Text] Acc: {accuracy_score(y_test, preds):.3f} | "
        f"Macro F1: {f1_score(y_test, preds, average='macro', zero_division=0):.3f}"
    )

    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(clf, MODELS_DIR / "text_model.pkl")
    print("  Saved: tfidf_vectorizer.pkl, text_model.pkl")


def build_fallback_tabular_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 240
    workclasses = ["Private", "Self-emp-not-inc", "Local-gov", "Federal-gov", np.nan]
    educations = ["HS-grad", "Some-college", "Bachelors", "Masters", "Doctorate"]
    edu_map = {"HS-grad": 9, "Some-college": 10, "Bachelors": 13, "Masters": 14, "Doctorate": 16}
    maritals = ["Never-married", "Married-civ-spouse", "Divorced"]
    occupations = ["Exec-managerial", "Prof-specialty", "Sales", "Craft-repair", "Adm-clerical", np.nan]
    genders = ["Male", "Female"]

    rows = []
    for _ in range(n):
        age = int(rng.integers(20, 66))
        edu = str(rng.choice(educations))
        edu_num = edu_map[edu]
        marital = str(rng.choice(maritals))
        occ = rng.choice(occupations)
        wc = rng.choice(workclasses, p=[0.6, 0.12, 0.12, 0.08, 0.08])
        gender = str(rng.choice(genders))
        hours = int(rng.integers(20, 65))
        cap_gain = int(rng.choice([0, 0, 0, 0, 3103, 7688, 15024]))
        score = (
            (edu_num - 11) * 0.45
            + (1.2 if marital == "Married-civ-spouse" else -0.6)
            + (0.7 if occ in {"Exec-managerial", "Prof-specialty"} else -0.2)
            + (hours - 40) * 0.04
            + (cap_gain > 0) * 1.4
            + rng.normal(0, 0.7)
        )
        rows.append(
            {
                "age": age,
                "workclass": wc,
                "education": edu,
                "educational-num": edu_num,
                "marital-status": marital,
                "occupation": occ,
                "gender": gender,
                "capital-gain": cap_gain,
                "hours-per-week": hours,
                "income_>50K": 1 if score > 0.6 else 0,
            }
        )
    return pd.DataFrame(rows)


def normalize_tabular_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "education-num" in df.columns and "educational-num" not in df.columns:
        df["educational-num"] = df["education-num"]
    if "sex" in df.columns and "gender" not in df.columns:
        df["gender"] = df["sex"]
    df = df.replace(["?", ""], np.nan)
    return df


def train_tabular_model(csv_path: Path | None = None) -> None:
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        default_csv = BASE_DIR.parent.parent / "public" / "assets" / "aistudio" / "tabular_16987297.csv"
        df = pd.read_csv(default_csv) if default_csv.exists() else build_fallback_tabular_df()

    df = normalize_tabular_df(df)
    num_cols = ["age", "educational-num", "capital-gain", "hours-per-week"]
    cat_cols = ["workclass", "education", "marital-status", "occupation", "gender"]
    target_col = "income_>50K"

    df = df.dropna(subset=[target_col])
    X = df[num_cols + cat_cols].copy()
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=42)
    clf.fit(X_train_t, y_train)

    preds = clf.predict(X_test_t)
    print(
        f"[Task 3 - Tabular] Rows: {len(df)} | Acc: {accuracy_score(y_test, preds):.3f} | "
        f"Macro F1: {f1_score(y_test, preds, average='macro', zero_division=0):.3f}"
    )

    joblib.dump(preprocessor, MODELS_DIR / "tabular_preprocessor.pkl")
    joblib.dump(clf, MODELS_DIR / "tabular_model.pkl")
    print("  Saved: tabular_preprocessor.pkl, tabular_model.pkl")


def train_bonus_models() -> None:
    payload: dict[str, dict] = {}
    for name, loader in [("iris", load_iris), ("wine", load_wine)]:
        bunch = loader()
        X, y = bunch.data, bunch.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_test_s = scaler.transform(X_test)

        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42),
            "MLP Neural Net": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42),
        }
        fitted = {}
        metrics = []
        for label, model in candidates.items():
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            fitted[label] = model
            metrics.append(
                {
                    "Model": label,
                    "Accuracy": float(accuracy_score(y_test, preds)),
                    "Macro F1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
                }
            )

        payload[name] = {
            "feature_names": list(bunch.feature_names),
            "target_names": list(bunch.target_names),
            "scaler": scaler,
            "models": fitted,
            "metrics": metrics,
        }
        print(f"[Bonus - {name.title()}] Trained {len(fitted)} models.")

    joblib.dump(payload, MODELS_DIR / "bonus_bundle.pkl")
    print("  Saved: bonus_bundle.pkl")


def resolve_image_root(root_dir: Path) -> Path:
    subdirs = [p for p in root_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
    if len(subdirs) == 1:
        nested = [p for p in subdirs[0].iterdir() if p.is_dir() and not p.name.startswith((".", "__"))]
        if len(nested) >= 2:
            return subdirs[0]
    return root_dir


def train_image_model(citra_zip: Path | None = None, citra_dir: Path | None = None, epochs: int = 10) -> None:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2

    tmp_dir: Path | None = None
    try:
        if citra_zip and citra_zip.exists():
            tmp_dir = Path(tempfile.mkdtemp(prefix="citra_rps_"))
            with zipfile.ZipFile(citra_zip, "r") as zf:
                zf.extractall(tmp_dir)
            data_root = resolve_image_root(tmp_dir)
        elif citra_dir and citra_dir.exists():
            data_root = resolve_image_root(citra_dir)
        else:
            data_root = None

        if data_root is not None:
            train_ds = tf.keras.utils.image_dataset_from_directory(
                data_root,
                validation_split=0.2,
                subset="training",
                seed=42,
                image_size=(224, 224),
                batch_size=32,
            )
            val_ds = tf.keras.utils.image_dataset_from_directory(
                data_root,
                validation_split=0.2,
                subset="validation",
                seed=42,
                image_size=(224, 224),
                batch_size=32,
            )
            class_names = list(train_ds.class_names)
            num_classes = len(class_names)
        else:
            train_ds = None
            val_ds = None
            class_names = ["Batu", "Gunting", "Kertas"]
            num_classes = len(class_names)

        base_model = MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
        base_model.trainable = False
        inputs = layers.Input(shape=(224, 224, 3))
        x = layers.RandomFlip("horizontal")(inputs)
        x = layers.RandomRotation(0.08)(x)
        x = layers.RandomZoom(0.15)(x)
        x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        model = models.Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        if train_ds is not None and val_ds is not None:
            es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
            model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[es])

        out_path = MODELS_DIR / "image_mobilenetv2.keras"
        model.save(out_path)
        (MODELS_DIR / "image_labels.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
        print(f"[Task 1 - Image] Saved {out_path.name} & image_labels.json ({class_names})")
    finally:
        if tmp_dir and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save Module 5 models for Streamlit.")
    parser.add_argument("--text-csv", type=Path, default=None, help="Path ke teks.csv asli")
    parser.add_argument("--tabular-csv", type=Path, default=None, help="Path ke tabular.csv asli")
    parser.add_argument("--citra-zip", type=Path, default=None, help="Path ke citra.zip (Batu-Gunting-Kertas)")
    parser.add_argument("--citra-dir", type=Path, default=None, help="Path ke folder dataset gambar")
    parser.add_argument("--image-epochs", type=int, default=10, help="Jumlah epoch training MobileNetV2")
    parser.add_argument(
        "--with-image-demo",
        action="store_true",
        help="Simpan kerangka MobileNetV2 3 kelas (Batu/Gunting/Kertas) ke .keras",
    )
    args = parser.parse_args()

    train_text_model(args.text_csv)
    train_tabular_model(args.tabular_csv)
    train_bonus_models()
    if args.citra_zip or args.citra_dir or args.with_image_demo:
        train_image_model(args.citra_zip, args.citra_dir, epochs=args.image_epochs)
    print("\nSelesai! Jalankan dashboard dengan: streamlit run src/app.py")


if __name__ == "__main__":
    main()
