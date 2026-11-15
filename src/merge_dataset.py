import os
import glob
import pandas as pd
import numpy as np
from IPython.display import display
import matplotlib.pyplot as plt
import seaborn as sns

FEATURE_DIR = "features_final"   # Output from master_feature_extraction
MERGED_DIR = "merged_dataset"
os.makedirs(MERGED_DIR, exist_ok=True)

# -----------------------------
# Step 0: Read all feature files (exclude EC / EO)
# -----------------------------
pattern = os.path.join(FEATURE_DIR, "*_features.csv")
files = glob.glob(pattern)

all_data = []

for f in files:
    base = os.path.splitext(os.path.basename(f))[0]
    
    # Skip EC / EO
    if "EC" in base or "EO" in base:
        continue
    
    # Example filename: # P10_Classical_Trial1_features.csv
    parts = base.split("_")
    participant = parts[0]
    genre = parts[1]
    trial_raw = parts[2]
    trial = trial_raw.split(".")[0]  # normalize Trial2.1 → Trial2

    df = pd.read_csv(f)

    # Add metadata columns
    df["Participant"] = participant
    df["Genre"] = genre
    df["Trial"] = trial

    # Move metadata to front
    meta_cols = ["Participant", "Genre", "Trial"]
    other_cols = [c for c in df.columns if c not in meta_cols]
    df = df[meta_cols + other_cols]

    all_data.append(df)

# -----------------------------
# Step 1: Merge all files
# -----------------------------
master_df = pd.concat(all_data, axis=0, ignore_index=True)

# -----------------------------
# Step 2: Sort by participant number, genre, trial
# -----------------------------
master_df["Participant_Num"] = master_df["Participant"].str.extract(r"(\d+)").astype(int)

# Sort properly
master_df = master_df.sort_values(by=["Participant_Num", "Genre", "Trial"]).reset_index(drop=True)
# Remove helper column
master_df = master_df.drop(columns=["Participant_Num"])

display(master_df.head())

# -----------------------------
# Step 3: Aggregate duplicated trials (mean)
# -----------------------------
group_cols = ["Participant", "Genre", "Trial"]
numeric_cols = master_df.select_dtypes(include=np.number).columns.tolist()

master_df = (
    master_df.groupby(group_cols, as_index=False)
    .mean(numeric_only=True)
)

display(master_df.head())

# -----------------------------
# Step 4: Skewness check & SAFE log transform
# -----------------------------
# Purpose:
# - EEG features (even after Z-score normalization) can still be highly skewed
# - Highly skewed features can negatively affect machine learning models
# - This step detects skewed features and applies a SAFE log transform only when needed

# Columns to exclude from transformation:
# - Metadata columns are not numerical features
# - Attention is kept in original scale for interpretability
exclude_cols = ["Participant", "Genre", "Trial", "Attention"]

# Select only numerical EEG-derived features
feature_cols = [c for c in master_df.columns if c not in exclude_cols]

# Compute absolute skewness for each feature
# Skewness > 1 indicates a highly asymmetric (non-normal) distribution
skewed = master_df[feature_cols].skew().abs()

# Identify features that are highly skewed
highly_skewed = skewed[skewed > 1].index.tolist()

print(f"Highly skewed features to log-transform: {len(highly_skewed)}")
display(highly_skewed)

# Apply SAFE log transform:
# - log1p(x) = log(1 + x)
# - If data contains values <= -1 (possible after Z-score normalization),
#   a shift is applied to ensure numerical stability
for col in highly_skewed:
    min_val = master_df[col].min()
    
    # If negative values exist that would break log1p
    if min_val <= -1:
        # Shift data so all values become > -1
        shift = abs(min_val) + 1.001
        master_df[col] = np.log1p(master_df[col] + shift)
    else:
        master_df[col] = np.log1p(master_df[col])

# Optional visualization:
# - Helps verify that distributions are more symmetric after transformation
# - Useful for thesis figures or exploratory analysis
for col in highly_skewed[:5]:
    sns.histplot(master_df[col], kde=True)
    plt.title(f"Safely Log-Transformed Distribution: {col}")
    plt.show()

# -----------------------------
# Step 5: Save final dataset
# -----------------------------
merged_out = os.path.join(MERGED_DIR, "all_features_clean.csv")
master_df.to_csv(merged_out, index=False)

print(f"[OK] Final dataset saved → {merged_out}")
