"""
Download Dataset A (Urdu Depression Severity Dataset 2024-2025)
Using kagglehub and copy the resulting files to data/raw/
"""

import os
import shutil
import kagglehub

TARGET_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
os.makedirs(TARGET_DIR, exist_ok=True)

print("Starting download via kagglehub...")
path = kagglehub.dataset_download("alitaqishah/urdu-depression-severity-dataset-2024-2025")
print(f"Downloaded by kagglehub to: {path}")

# List and copy files to data/raw
copied_files = []
for root, dirs, files in os.walk(path):
    for f in files:
        src_path = os.path.join(root, f)
        dest_path = os.path.join(TARGET_DIR, f)
        shutil.copy2(src_path, dest_path)
        copied_files.append(f)
        print(f"Copied {f} to {TARGET_DIR}")

print(f"Dataset A successfully placed in {TARGET_DIR}: {copied_files}")

