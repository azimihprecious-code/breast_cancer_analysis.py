# breast_cancer_analysis.py
Clinical breast cancer data cleaning, statistical group comparison, and predictive modeling with Python, pandas, SciPy, and scikit-learn
# Breast Cancer Patient Analysis

- Modeling & Evaluation: Trained stratified Logistic Regression and Random Forest classifiers with 5-fold cross-validation and an 80/20 holdout split:
  - Logistic Regression: 0.9958 CV ROC-AUC, 0.9960 test ROC-AUC, and 0.965 test accuracy.
  - Random Forest: 0.9880 CV ROC-AUC, 0.9944 test ROC-AUC, and 0.974 test accuracy, led by `perimeter_worst` (0.1431) and `area_worst` (0.1424).
- Outputs: Exports cleaned data, group comparison summaries, feature importances, and visualizations (`top_feature_importances.png`, `malignant_vs_benign_comparison.png`, and `pct_diff_log_scale.png`).

## Visualizations

![Top Predictive Features](IMG_8210.jpeg)
![Malignant vs. Benign Comparison](IMG_8212.jpeg)
