
# EEG-Based Personalised Music Recommendation System

### Personalised Music Genre Recommendation for Studying Using EEG Signal Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-FF6F00?style=flat)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![EEG](https://img.shields.io/badge/EEG-Signal%20Analysis-blue)
![Status](https://img.shields.io/badge/Status-Completed-success)

## Project Information

| Category | Details |
|---|---|
| Project Type | Final Year Project (FYP) |
| University | International Islamic University Malaysia (IIUM) |
| Programme | Bachelor of Computer Science |
| Academic Year | 2025–2026 |
| Research Area | Artificial Intelligence, Machine Learning and EEG Signal Analysis |
| Team Size | 2 students and 1 supervisor |

## Achievements

- **Most Promising Award** — KICT FYP 1 Showcase
- **Exhibited at INNOVATEX 2025/2026**

---

## 1. Project Overview

Music is commonly used by students to improve concentration during study sessions. However, music preferences are often based on personal taste rather than measurable cognitive responses.

This research explores how Electroencephalography (EEG) signals and machine learning can be used to predict attention levels and generate personalised music genre recommendations for studying.

By analysing brainwave activity under different music conditions, the system identifies individual attention patterns and recommends suitable study music based on predicted attention and consistency.

## 2. Project Objectives

- Analyse EEG brainwave patterns under different music conditions.
- Extract relevant statistical and frequency-band features from EEG data.
- Develop and evaluate machine learning models for attention prediction.
- Identify EEG features associated with attention.
- Generate personalised music genre recommendations based on individual cognitive responses.

## 3. Research Methodology

![Research Methodology](images/eeg-method.jpg)

### Experimental Design

| Parameter | Description |
|---|---|
| Participants | 20 IIUM students |
| Gender Distribution | 10 male and 10 female |
| Age Range | 20–26 years |
| EEG Device | Neeuro SenzeBand 2 |
| Data Collection Software | MindViewer |
| Music Conditions | R&B, Classical, Quranic recitation and silence |
| Trials per Condition | 3 |
| Trial Duration | 4 minutes |
| Total Experimental Trials | 240 |
| Target Variable | Attention score (0–1) |

Participants completed the experiments in a quiet and controlled environment. They were instructed to obtain sufficient sleep and avoid caffeine before the session.

Each participant completed a one-minute eyes-closed baseline and a one-minute eyes-open baseline before undertaking the experimental tasks.

Each trial consisted of:

- Mathematical tasks
- Memorisation tasks
- Conceptual tasks

MindViewer exported processed brainwave band powers and attention scores for subsequent analysis.

### EEG Frequency Bands

The analysis utilised features derived from five EEG frequency bands:

- Delta
- Theta
- Alpha
- Beta
- Gamma

Brainwave band powers were used as input features, while the MindViewer attention score served as the prediction target.

> **Data Privacy:** EEG recordings are excluded from this repository to protect participant privacy. Participants are identified using anonymous codes (P1–P20).

## 4. End-to-End Machine Learning Pipeline

```mermaid
flowchart TD
    A[EEG Data Collection] --> B[Data Preprocessing]
    B --> C[Feature Extraction]
    C --> D[Dataset Integration]
    D --> E[Feature Selection]
    E --> F[Machine Learning Models]
    F --> G[Model Evaluation]
    G --> H[Attention Prediction]
    H --> I[Clustering and Genre Ranking]
    I --> J[Personalised Music Recommendation]
```

### Technical Implementation

| Stage | Methodology | Implementation |
|---|---|---|
| Data Preprocessing | CSV conversion, 1% winsorisation on each tail and z-score normalisation | `src/master_preprocess.py` |
| Feature Extraction | Statistical summaries of EEG band powers and regions, including theta/alpha, beta/alpha and delta/theta ratios | `src/master_feature_extraction.py` |
| Dataset Integration | Trial aggregation, averaging repeated trials and log transformation of highly skewed features | `src/merge_dataset.py` |
| Feature Selection | Removal of features correlated above 0.90 and selection of the top 30 features using Random Forest importance | `notebooks/01_feature_selection.ipynb` |
| Attention Prediction | Random Forest, Gradient Boosting and Support Vector Regression with a held-out 20% test split | `notebooks/02_attention_prediction.ipynb` |
| Personalised Recommendation | Attention aggregation, stability analysis, K-Means clustering and individual genre ranking | `notebooks/03_personalised_recommendation.ipynb` |

## 5. Machine Learning Models

Three regression models were evaluated:

### Random Forest Regressor

An ensemble learning approach that combines multiple decision trees to predict attention scores.

### Gradient Boosting Regressor

An ensemble learning approach that sequentially improves predictions by learning from previous model errors.

### Support Vector Regression (SVR)

A regression technique that models relationships between EEG features and attention scores using support vector methods.

## 6. Results and Model Evaluation

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | **0.0335** | 0.0447 | 0.790 |
| **Gradient Boosting** | 0.0348 | **0.0437** | **0.800** |
| Support Vector Regression | 0.0418 | 0.0516 | 0.720 |

Gradient Boosting achieved the highest R² score and lowest RMSE, while Random Forest achieved the lowest MAE.

### Evaluation Metrics

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of Determination

### Model Performance Visualisation

<p align="center">
  <img src="images/eeg-actual-vs-pred.jpg" width="45%" alt="Actual vs Predicted Attention">
  <img src="images/eeg-feature-importance.jpg" width="52%" alt="EEG Feature Importance">
</p>

## 7. Key Research Findings

### No Universal Best Study Music

At the group level, no music condition consistently outperformed the others.

Mean predicted attention ranged from 0.139 for Quranic recitation to 0.147 for R&B.

The Friedman test indicated no statistically significant difference between the four conditions:

- Chi-square statistic: 0.60
- Degrees of freedom: 3
- p-value: 0.896

### Individual Music Recommendations

| Recommended Condition | Participants | Percentage |
|---|---:|---:|
| Silence | 6 | 30% |
| Quranic Recitation | 5 | 25% |
| Classical | 5 | 25% |
| R&B | 4 | 20% |
| **Total** | **20** | **100%** |

These findings support personalised recommendations rather than a universal study playlist.

### Important EEG Features

Gamma and beta activity in the centre-left region were identified as the strongest predictors of attention.

### Attention Stability

The recommendation approach considers both average predicted attention and consistency across repeated trials.

A condition that produces high attention in one trial but inconsistent performance in subsequent trials may be less suitable as a study recommendation.

### Participant Clustering

K-Means clustering was applied to explore similarities in participants' responses to different music conditions.

![Genre Clusters](images/eeg-clusters.jpg)

## 8. Potential Applications

The research demonstrates potential applications in:

- Personalised learning environments
- AI-powered educational technology
- Intelligent music recommendation systems
- Cognitive performance analysis
- Brain-computer interface research
- Human-centred artificial intelligence

These represent potential applications rather than validated commercial implementations.

## 9. Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | pandas, NumPy |
| Machine Learning | scikit-learn |
| Statistical Analysis | SciPy |
| Data Visualisation | Matplotlib, seaborn |
| Development Environment | Jupyter Notebook |
| EEG Hardware | Neeuro SenzeBand 2 |
| EEG Data Collection | MindViewer |

## 10. Repository Structure

```text
EEG-Music-Recommendation/
│
├── images/
│   ├── eeg-method.jpg
│   ├── eeg-actual-vs-pred.jpg
│   ├── eeg-feature-importance.jpg
│   └── eeg-clusters.jpg
│
├── notebooks/
│   ├── 01_feature_selection.ipynb
│   ├── 02_attention_prediction.ipynb
│   └── 03_personalised_recommendation.ipynb
│
├── src/
│   ├── master_preprocess.py
│   ├── master_feature_extraction.py
│   └── merge_dataset.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 11. Installation and Usage

Clone the repository:

```bash
git clone https://github.com/SabrinaAzlee/EEG-Music-Recommendation.git
cd EEG-Music-Recommendation
```

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

Run the preprocessing and feature extraction scripts:

```bash
python src/master_preprocess.py
python src/master_feature_extraction.py
python src/merge_dataset.py
```

Open and execute the Jupyter notebooks in the following order:

1. `01_feature_selection.ipynb`
2. `02_attention_prediction.ipynb`
3. `03_personalised_recommendation.ipynb`

> The preprocessing script expects EEG exports in the `raw/` directory. Original participant recordings are not publicly available due to privacy requirements. Full reproduction of the reported results requires access to the appropriate research data.

## 12. Limitations and Future Improvements

### Current Limitations

- The study involved only 20 participants.
- Data was collected during a single experimental session per participant.
- MindViewer provides processed EEG band powers rather than raw EEG signals.
- Recommendations are generated after the experimental session rather than in real time.
- The prediction target is a MindViewer-generated attention score rather than an independently validated measure of cognitive attention.


### Future Improvements

- Expand the participant sample size and diversity.
- Investigate additional music genres.
- Explore music characteristics such as tempo and lyrics.
- Evaluate attention across multiple study sessions.
- Develop real-time EEG processing and recommendation capabilities.
- Investigate model generalisation to previously unseen participants.


## 13. My Individual Contributions

This project was completed collaboratively by two undergraduate Computer Science students at International Islamic University Malaysia (IIUM).

My individual contributions spanned multiple stages of the research and machine learning lifecycle.

### Research and Experimental Design
- Conducted literature reviews on EEG signal analysis, cognitive attention, music preferences and machine learning applications.
- Contributed to the development of the research methodology and experimental design.
- Collaborated in establishing experimental procedures and data collection protocols.

### EEG Data Collection
- Participated in participant recruitment and experimental coordination.
- Conducted EEG data collection using the Neeuro SenzeBand 2 headset and MindViewer software.
- Assisted in EEG device setup, baseline measurements and monitoring experimental sessions.
- Organised EEG recordings for subsequent data processing and analysis.

### Data Cleaning and Preprocessing
- Developed Python code for cleaning and preparing EEG datasets.
- Contributed to the data preprocessing stage of the machine learning pipeline.
- Prepared EEG data for subsequent feature extraction and predictive modelling.

### Machine Learning Training and Evaluation
- Collaborated in training machine learning models for attention prediction.
- Participated in the implementation and evaluation of Random Forest, Gradient Boosting and Support Vector Regression (SVR).
- Evaluated model performance using MAE, RMSE and R² metrics.
- Contributed to model performance comparison and interpretation of predictive results.

### Data Analysis and Research Interpretation
- Analysed and interpreted experimental results and machine learning findings.
- Examined individual attention patterns across different music conditions.
- Contributed to interpreting the effectiveness of personalised music recommendations.
- Translated technical findings into meaningful research insights.

### Research Documentation and Presentation
- Contributed to writing and preparing the final research report.
- Documented research methodology, technical implementation, experimental results and findings.
- Developed research poster and presentation materials.
- Communicated technical concepts and research findings through academic presentations.

### Skills Developed

- Python Programming
- Data Cleaning and Preprocessing
- EEG Data Acquisition
- Experimental Research Design
- Machine Learning Model Training
- Model Evaluation and Performance Analysis
- Data Analysis and Interpretation
- Technical Documentation
- Research Communication
- Team Collaboration
- Analytical Problem-Solving


## 14. Acknowledgements

This research was conducted as a collaborative Final Year Project at the Kulliyyah of Information and Communication Technology (KICT), International Islamic University Malaysia.

Special thanks to our project supervisor, research participants and everyone who supported the completion of this project.

The original project implementation and documentation are available at:

[Original Project Repository](https://github.com/puteriadlin/eeg-music-recommendation)

This repository is a fork maintained as part of my personal academic and professional portfolio, with attribution to the original contributors.

---

**Puteri Nur Sabrina | Data Science & Artificial Intelligence Portfolio**
