# breast_cancer_analysis.py
Clinical breast cancer data cleaning, statistical group comparison, and predictive modeling with Python, pandas, SciPy, and scikit-learn
# Breast Cancer Patient Analysis

End-to-end clinical data cleaning, non-parametric group comparison, and binary classification pipeline built in Python to distinguish malignant from benign breast mass profiles[span_7](start_span)[span_7](end_span)[span_8](start_span)[span_8](end_span)[span_9](start_span)[span_9](end_span)[span_10](start_span)[span_10](end_span).

## Overview
- Dataset: 569 clinical records and 30 numeric features (357 benign, 212 malignant)[span_11](start_span)[span_11](end_span)[span_12](start_span)[span_12](end_span)[span_13](start_span)[span_13](end_span).
- Preprocessing: Standardized column names, dropped non-feature identifiers, handled missing values and categorical encoding, and encoded target diagnoses (`0` = benign, `1` = malignant)[span_14](start_span)[span_14](end_span).
- Statistical Analysis: Ran two-sided Mann-Whitney U tests to rank features separating malignant and benign groups, identifying `perimeter_worst`, `radius_worst`, `area_worst`, `concave_points_worst`, and `concave_points_mean` among the strongest differentiators[span_15](start_span)[span_15](end_span).
- Modeling & Evaluation: Trained stratified Logistic Regression and Random Forest classifiers with 5-fold cross-validation and an 80/20 holdout split:
  - Logistic Regression: 0.9958 CV ROC-AUC, 0.9960 test ROC-AUC, and 0.965 test accuracy[span_16](start_span)[span_16](end_span)[span_17](start_span)[span_17](end_span).
  - Random Forest: 0.9880 CV ROC-AUC, 0.9944 test ROC-AUC, and 0.974 test accuracy, led by `perimeter_worst` (0.1431) and `area_worst` (0.1424)[span_18](start_span)[span_18](end_span)[span_19](start_span)[span_19](end_span).
- Outputs: Exports cleaned data, group comparison summaries, feature importances, and visualizations (`top_feature_importances.png`, `malignant_vs_benign_comparison.png`, and `pct_diff_log_scale.png`)[span_20](start_span)[span_20](end_span)[span_21](start_span)[span_21](end_span).

## Visualizations

![Top Predictive Features](IMG_8210.jpeg)
![Malignant vs. Benign Comparison](IMG_8212.jpeg)
