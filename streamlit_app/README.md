# Module 5 ML Studio — Versi Streamlit (Modul 6)

Folder ini adalah versi **Python + Streamlit** dari dashboard web TensorFlow.js, mengikuti alur **`.pkl` (joblib) + Keras `.keras`** pada Modul 6.

## Struktur Folder
```text
streamlit_app/
├── pyproject.toml          # Konfigurasi PDM
├── requirements.txt        # Untuk pip & Streamlit Community Cloud
├── run_mac.sh              # Script otomatis 1 perintah untuk macOS
└── src/
    ├── train_and_save.py   # Training & simpan file .pkl / .keras
    ├── app.py              # Aplikasi utama Streamlit
    └── models/             # Otomatis berisi file .pkl setelah training
```

## 1. Cara Menjalankan di macOS

### Cara Paling Mudah (Otomatis, tanpa PDM)
Buka Terminal, lalu jalankan:
```bash
cd streamlit_app
bash run_mac.sh
```
Script ini otomatis membuat `.venv`, memasang dependensi dengan `python3`, membuat file `.pkl` jika belum ada, lalu membuka dashboard Streamlit.

### Cara Manual di macOS (tanpa PDM)
```bash
cd streamlit_app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/train_and_save.py
streamlit run src/app.py
```

### Jika Ingin Menggunakan PDM di macOS
Pasang PDM dulu bila muncul `command not found: pdm`:
```bash
brew install pdm
# atau jika tidak memakai Homebrew:
python3 -m pip install --user pdm
```
Lalu jalankan:
```bash
cd streamlit_app
pdm install
pdm run train
pdm run app
```

> **Melatih dengan dataset Modul 5 asli (`citra.zip`, `teks.csv`, `tabular.csv`):**
> ```bash
> python3 src/train_and_save.py --citra-zip path/ke/citra.zip --text-csv path/ke/teks.csv --tabular-csv path/ke/tabular.csv
> ```
> *(Khusus Task 1 `.keras`, pasang dulu `pip install tensorflow` di Python 3.10–3.12, atau latih di Google Colab.)*

## 2. Deploy ke Streamlit Community Cloud
1. Upload isi folder `streamlit_app/` (termasuk file `.pkl` di `src/models/`, **jangan** upload `.venv/`) ke **GitHub**.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan GitHub.
3. Klik **New app**, pilih repo & branch, lalu isi **Main file path**: `src/app.py`.
4. Klik **Deploy**.
