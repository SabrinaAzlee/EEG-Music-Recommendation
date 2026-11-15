# master_feature_extraction.py
import os
import glob
import pandas as pd
from feature_extraction.feature_extraction_basic import extract_basic_features
from feature_extraction.feature_extraction_derived import extract_derived_features

RAW_DIR = "processed"
FEATURE_DIR = "features"
FINAL_DIR = "features_final"
TARGET_COLS = ["Attention","Relaxation", "Mental Workload"]

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(FINAL_DIR, exist_ok=True)

pattern = os.path.join(RAW_DIR, "*_zscore.csv")
files = glob.glob(pattern)

for f in files:
    base = os.path.splitext(os.path.basename(f))[0].replace("_zscore", "")

    basic_out = os.path.join(FEATURE_DIR, f"{base}_basic.csv")
    derived_out = os.path.join(FEATURE_DIR, f"{base}_derived.csv")
    final_out = os.path.join(FINAL_DIR, f"{base}_features.csv")

    # Step 1: Extract
    extract_basic_features(f, basic_out, target_columns=TARGET_COLS)
    extract_derived_features(f, derived_out, target_columns=TARGET_COLS)

    # Step 2: Merge
    basic_df = pd.read_csv(basic_out)
    derived_df = pd.read_csv(derived_out)

    # Drop duplicate target column from derived
    derived_df = derived_df.drop(columns=TARGET_COLS, errors="ignore")

    final_df = pd.concat([basic_df, derived_df], axis=1)
    final_df.to_csv(final_out, index=False)

    print(f"[OK] Final merged feature file → {final_out}")
