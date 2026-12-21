#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 belum terpasang. Install dulu dari https://www.python.org/downloads/macos/ atau: brew install python"
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Membuat virtual environment .venv..."
  python3 -m venv .venv
fi

source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f "src/models/text_model.pkl" ] || [ ! -f "src/models/tabular_model.pkl" ] || [ ! -f "src/models/bonus_bundle.pkl" ]; then
  echo "Membuat file .pkl di src/models/..."
  python3 src/train_and_save.py
fi

echo "Menjalankan Streamlit..."
streamlit run src/app.py
