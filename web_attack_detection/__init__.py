"""
Web Attack Detection — CSIC 2010 HTTP Dataset
Course: Machine Learning Fundamentals (Section BCS-6B)

Modules:
- data_loading_and_cleaning.py: Dataset loading, missing-value audit, and duplicate removal
- feature_engineering.py: URL decoding, feature extraction, target formulas, leakage control & scaling
- attack_classification.py: Binary HTTP attack classifiers (LR, DT, RF, KNN, Isolation Forest)
- severity_and_token_regression.py: Attack severity & suspicious token count regressors
- dashboard_charts.py: Dark-mode Matplotlib/Seaborn figures for the Streamlit dashboard
"""

RANDOM_STATE = 42
