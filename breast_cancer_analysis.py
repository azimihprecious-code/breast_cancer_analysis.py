from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def clean_dataset(
    df: pd.DataFrame,
    target_col: str,
    positive_labels: tuple[str, ...] = ("m", "malignant", "1", "yes", "true", "positive"),
    negative_labels: tuple[str, ...] = ("b", "benign", "0", "no", "false", "negative"),
    drop_cols: tuple[str, ...] = ("id", "unnamed:_32"),
) -> pd.DataFrame:
    out = df.copy()
    out.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in out.columns
    ]
    target = target_col.strip().lower().replace(" ", "_").replace("-", "_")
    cols_to_drop = [c for c in drop_cols if c in out.columns and c != target]
    out = out.drop(columns=cols_to_drop).drop_duplicates()

    if out[target].dtype == object or str(out[target].dtype) == "string":
        pos_set = {x.lower() for x in positive_labels}
        neg_set = {x.lower() for x in negative_labels}
        cleaned_target = out[target].astype(str).str.strip().str.lower()
        mapped = np.where(
            cleaned_target.isin(pos_set),
            1,
            np.where(cleaned_target.isin(neg_set), 0, np.nan),
        )
        out[target] = pd.to_numeric(mapped, errors="coerce")
    else:
        out[target] = pd.to_numeric(out[target], errors="coerce")

    out = out.dropna(subset=[target]).copy()
    out[target] = out[target].astype(int)

    feature_cols = [c for c in out.columns if c != target]
    numeric_cols: list[str] = []
    cat_cols: list[str] = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(out[col]):
            if out[col].isna().any():
                out[col] = out[col].fillna(out[col].median())
            numeric_cols.append(col)
        else:
            mode_vals = out[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "missing"
            out[col] = out[col].fillna(fill_val).astype(str)
            cat_cols.append(col)

    parts: list[pd.DataFrame] = [out[[target]]]
    if numeric_cols:
        parts.append(out[numeric_cols].astype(float))
    if cat_cols:
        encoded = pd.get_dummies(out[cat_cols], drop_first=True, dtype=float)
        parts.append(encoded)

    return pd.concat(parts, axis=1)


def compare_groups(
    df: pd.DataFrame,
    target_col: str,
    top_n: int = 10,
) -> pd.DataFrame:
    target = target_col.strip().lower().replace(" ", "_").replace("-", "_")
    features = [c for c in df.columns if c != target]
    g1 = df[df[target] == 1]
    g0 = df[df[target] == 0]
    records = []

    for col in features:
        s1 = g1[col].dropna()
        s0 = g0[col].dropna()
        if len(s1) == 0 or len(s0) == 0:
            continue
        _, p_val = stats.mannwhitneyu(s1, s0, alternative="two-sided")
        records.append({
            "feature": col,
            "group_1_mean": float(s1.mean()),
            "group_0_mean": float(s0.mean()),
            "mean_diff": float(s1.mean() - s0.mean()),
            "p_value": float(p_val),
        })

    if not records:
        return pd.DataFrame(columns=["feature", "group_1_mean", "group_0_mean", "mean_diff", "p_value"])

    return pd.DataFrame(records).sort_values("p_value").head(top_n).reset_index(drop=True)


def evaluate_models(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, pd.Series]:
    target = target_col.strip().lower().replace(" ", "_").replace("-", "_")
    X = df.drop(columns=[target])
    y = df[target]

    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        return {}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
        ),
    }

    min_train_class = int(y_train.value_counts().min())
    n_splits = min(5, min_train_class)
    importances_map: dict[str, pd.Series] = {}

    for name, model in models.items():
        if n_splits >= 2 and len(np.unique(y_test)) == 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
            print(f"--- {name} ---")
            print(f"CV ROC-AUC: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
        else:
            print(f"--- {name} ---")

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, preds))
        print("Classification Report:")
        print(classification_report(y_test, preds, digits=3, zero_division=0))

        if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)[:, 1]
            test_auc = roc_auc_score(y_test, probs)
            print(f"Test ROC-AUC: {test_auc:.4f}")

    rf_model = models["random_forest"]
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    importances_map["random_forest_top_10"] = importances.head(10)
    print("--- Top 10 Feature Importances (Random Forest) ---")
    print(importances.head(10).round(4))

    return importances_map


def run_pipeline(
    data_path: str | Path,
    target_col: str = "diagnosis",
    top_n: int = 10,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    raw_df = pd.read_csv(data_path)
    cleaned_df = clean_dataset(raw_df, target_col=target_col)
    target = target_col.strip().lower().replace(" ", "_").replace("-", "_")

    print(f"Cleaned Shape: {cleaned_df.shape}")
    print("Class Distribution:")
    print(cleaned_df[target].value_counts())

    group_summary = compare_groups(cleaned_df, target_col=target, top_n=top_n)
    print("\nTop Differentiating Features:")
    print(group_summary.to_string(index=False))

    importances = evaluate_models(cleaned_df, target_col=target)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(out_path / "cleaned_clinical_data.csv", index=False)
        group_summary.to_csv(out_path / "group_comparison_summary.csv", index=False)
        if "random_forest_top_10" in importances:
            importances["random_forest_top_10"].to_csv(
                out_path / "top_feature_importances.csv", header=["importance"]
            )

    return cleaned_df


if __name__ == "__main__":
    run_pipeline(
        data_path="breast_cancer_wisconsin.csv",
        target_col="diagnosis",
        top_n=10,
        output_dir="outputs",
    )
