# master_preprocess.py
import os
import glob

from preprocessing.file_converter import convert_to_clean_csv
from preprocessing.winsorization import apply_winsorization
from preprocessing.zscore_normalization import apply_zscore_normalization

# ==============================
# DIRECTORY SETTINGS
# ==============================
RAW_DIR = "raw"
PROC_DIR = "processed"

# ==============================
# OPTIONAL FILTER SETTINGS
# ==============================
ONLY_GENRE = None        # e.g. "Classical", "Quranic", "Silence"
ONLY_TRIALS = None       # e.g. ["trial1", "trial2", "trial3"]
# ==============================


def ensure_dirs():
    """
    Ensure required directories exist.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)


def is_raw_file(path):
    """
    Check whether a file is a raw EEG export
    (not already preprocessed).
    """
    filename = os.path.basename(path).lower()

    if not (filename.endswith(".csv") or filename.endswith(".xlsx")):
        return False

    # Avoid reprocessing already processed files
    bad_keywords = [
        "_clean", "_winsor", "_zscore"
    ]

    return not any(k in filename for k in bad_keywords)


def build_pipeline_names(raw_path):
    """
    Build filenames for each preprocessing stage.
    """
    base_name = os.path.splitext(os.path.basename(raw_path))[0]

    clean_csv = os.path.join(PROC_DIR, f"{base_name}_clean.csv")
    winsor_csv = os.path.join(PROC_DIR, f"{base_name}_winsor.csv")
    zscore_csv = os.path.join(PROC_DIR, f"{base_name}_zscore.csv")

    return clean_csv, winsor_csv, zscore_csv


def process_file(raw_path):
    """
    Run preprocessing pipeline for ONE EEG file.
    """
    print("\n" + "=" * 70)
    print(f"Processing raw EEG file: {raw_path}")
    print("=" * 70)

    clean_csv, winsor_csv, zscore_csv = build_pipeline_names(raw_path)

    # --------------------------------------------------
    # 1) File conversion
    # --------------------------------------------------
    print(f"[1/3] Converting raw file → clean CSV")
    convert_to_clean_csv(raw_path, clean_csv)

    # --------------------------------------------------
    # 2) Winsorization (outlier handling)
    # --------------------------------------------------
    print(f"[2/3] Applying winsorization")
    apply_winsorization(clean_csv, winsor_csv, mental_limits=(0.01,0.01), freq_limits=(0.01,0.01))

    # --------------------------------------------------
    # 3) Z-score normalization
    # --------------------------------------------------
    print(f"[3/3] Applying Z-score normalization")
    apply_zscore_normalization(winsor_csv, zscore_csv)

    print(f"[DONE] Final preprocessed file → {zscore_csv}")


def main():
    ensure_dirs()

    # Find all raw EEG files
    pattern_csv = os.path.join(RAW_DIR, "**", "*.csv")
    pattern_xls = os.path.join(RAW_DIR, "**", "*.xlsx")

    candidates = (
        glob.glob(pattern_csv, recursive=True) +
        glob.glob(pattern_xls, recursive=True)
    )

    raw_files = []

    for path in candidates:
        filename = os.path.basename(path).lower()

        if ONLY_GENRE is not None and ONLY_GENRE.lower() not in filename:
            continue

        if ONLY_TRIALS is not None:
            if not any(t.lower() in filename for t in ONLY_TRIALS):
                continue

        if is_raw_file(path):
            raw_files.append(path)

    if not raw_files:
        print(f"[INFO] No raw EEG files found in '{RAW_DIR}'.")
        return

    print("\nRaw EEG files detected for this run:")
    for f in raw_files:
        print("  -", f)

    for f in raw_files:
        process_file(f)


if __name__ == "__main__":
    main()
