"""
Download Credit Card Fraud dataset from Kaggle.
Prerequisites:
  1. pip install kaggle
  2. Place kaggle.json in ~/.kaggle/kaggle.json
  3. Run: python data/download_data.py
"""

import os
import zipfile
from pathlib import Path


def download_dataset():
    data_dir = Path(__file__).parent
    csv_path = data_dir / "creditcard.csv"

    if csv_path.exists():
        print(f"✅ Dataset already exists at {csv_path}")
        return

    print("📥 Downloading dataset from Kaggle...")
    os.system(
        "kaggle datasets download -d mlg-ulb/creditcardfraud "
        f"--path {data_dir} --unzip"
    )

    if csv_path.exists():
        print(f"✅ Dataset downloaded successfully! ({csv_path.stat().st_size / 1e6:.1f} MB)")
    else:
        print("❌ Download failed. Check your Kaggle API credentials.")
        print("   Guide: https://github.com/Kaggle/kaggle-api#api-credentials")


if __name__ == "__main__":
    download_dataset()
