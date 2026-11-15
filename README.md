# Personalised Study Music from EEG Signals

*Personalized Music Genre Recommendation for Studying Using EEG Signal Analysis*

Final Year Project, BSc Computer Science, International Islamic University Malaysia (2025–2026).
**Most Promising Award**, KICT FYP 1 Showcase. Exhibited at INNOVATEX 2025/2026.

Many students study with music, but they usually pick it by taste rather than evidence. This project measures attention directly from brain activity (EEG) while students study under different music conditions, predicts attention with machine learning, and recommends the best study genre for each person.

![Methodology](images/eeg-method.jpg)

## Data collection

- 20 IIUM students (10 male, 10 female, aged 20–26) wore a **Neeuro SenzeBand 2** EEG headset in a quiet, controlled room. They slept well beforehand and avoided caffeine.
- After a one-minute eyes-closed and one-minute eyes-open baseline, each participant studied under four conditions: **R&B, Classical, Quranic recitation and silence**.
- Each condition had three 4-minute trials, and every trial combined a maths, a memorisation and a conceptual task (20 × 4 × 3 = 240 trials).
- The MindViewer software exported the power of each brainwave band (delta to gamma) and an attention score from 0 to 1. Band powers are the features; attention is the target.

> The EEG recordings are not included in this repository to protect participant privacy. Participants are identified only by codes (P1–P20).

## Pipeline

| Step | What it does | Code |
|---|---|---|
| 1. Preprocess | Converts MindViewer exports to clean CSV, applies winsorisation (1% each tail) and z-score normalisation | `src/master_preprocess.py` |
| 2. Extract features | Statistical summaries of power per frequency band and region, plus ratios such as theta/alpha, beta/alpha and delta/theta | `src/master_feature_extraction.py` |
| 3. Merge | Combines all trials into one dataset, averages repeated trials, log-transforms highly skewed features | `src/merge_dataset.py` |
| 4. Select features | Removes features correlated above 0.90, keeps the top 30 by Random Forest importance | `notebooks/01_feature_selection.ipynb` |
| 5. Predict attention | Compares Random Forest, Gradient Boosting and SVR on a held-out 20% test split | `notebooks/02_attention_prediction.ipynb` |
| 6. Recommend | Averages predicted attention per participant and genre, measures stability across trials, clusters responses with K-Means and ranks genres per person | `notebooks/03_personalised_recommendation.ipynb` |

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0.0335 | 0.0447 | 0.790 |
| **Gradient Boosting** | 0.0348 | **0.0437** | **0.800** |
| Support Vector Regressor | 0.0418 | 0.0516 | 0.720 |

<p>
  <img src="images/eeg-actual-vs-pred.jpg" width="45%" alt="Actual vs predicted attention">
  <img src="images/eeg-feature-importance.jpg" width="52%" alt="Top EEG features">
</p>

**Key findings**

- At group level no condition won. Mean predicted attention ranged only from 0.139 (Quranic) to 0.147 (R&B), and a Friedman test found no significant difference (χ²(3) = 0.60, p = 0.896).
- Individually, every condition was the best choice for someone. Silence was the top pick for 6 participants, Quranic recitation and Classical for 5 each, and R&B for 4. This supports personalised recommendations over generic study playlists.
- Gamma and beta activity in the centre-left region were the strongest predictors of attention.
- Stability matters as much as average attention: a genre that helps one day and distracts the next is a poor recommendation.

![Genre clusters](images/eeg-clusters.jpg)

## Limitations and next steps

- MindViewer exports processed band powers rather than raw signals, so the analysis stays at feature level.
- 20 participants in one session is too small to generalise; a larger, more varied group is the next step.
- Recommendations are made after the session. A real-time version would need live signal processing and a low-latency model.
- Future work could test more genres and features such as tempo and lyrics.

## Tech stack

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, seaborn, Jupyter

## How to run

```bash
pip install -r requirements.txt
python src/master_preprocess.py          # expects raw EEG exports in raw/
python src/master_feature_extraction.py
python src/merge_dataset.py
```

Then open the notebooks in `notebooks/` in order.

## My role

Team of two students with one supervisor. I wrote the project's code, from preprocessing and feature extraction to the machine learning models and the recommendation step.
