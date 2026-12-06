"""Student Performance Analysis and Prediction System.

Run with ``python Backup.py``. Charts and machine-readable reports are written
to ``outputs/``. The bundled CSV is illustrative demo data, not real student data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import make_pipeline

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "student_data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "visualizations"
REPORT_DIR = OUTPUT_DIR / "evaluation_results"
FEATURES = ["attendance", "study_hours", "previous_marks"]
TARGET = "final_marks"
REQUIRED = {"student_name", *FEATURES, TARGET}
PASS_MARK = 50  # Demonstration threshold; change this to match local policy.


def performance_category(mark: float) -> str:
    if mark >= 80:
        return "Excellent"
    if mark >= 65:
        return "Good"
    if mark >= PASS_MARK:
        return "Average"
    return "Needs Improvement"


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing_columns = REQUIRED - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Required CSV columns missing: {sorted(missing_columns)}")
    before = len(frame)
    duplicate_count = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()
    for col in FEATURES + [TARGET]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    # Rows without a target cannot train/evaluate a supervised model.
    missing_target = int(frame[TARGET].isna().sum())
    frame = frame.dropna(subset=[TARGET]).copy()
    frame["student_name"] = frame["student_name"].fillna("Unknown")
    # Feature medians are used for EDA summaries only. The model's imputer is
    # inside a Pipeline, so it is fitted on training folds and never leaks test data.
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    if len(frame) < 10:
        raise ValueError("At least 10 usable rows are needed for this demonstration.")
    stats = {
        "rows_before_cleaning": before,
        "duplicate_rows_removed": duplicate_count,
        "rows_removed_for_missing_target": missing_target,
        "rows_after_cleaning": len(frame),
        "feature_cells_missing": int(frame[FEATURES].isna().sum().sum()),
    }
    return frame, stats


def save_eda(frame: pd.DataFrame) -> pd.DataFrame:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    numeric = frame[FEATURES + [TARGET]]
    numeric.describe().T.to_csv(REPORT_DIR / "descriptive_statistics.csv")
    frame[FEATURES + [TARGET]].corr(numeric_only=True).to_csv(REPORT_DIR / "correlation_matrix.csv")
    plot_data = frame.copy()
    plot_data[FEATURES] = plot_data[FEATURES].fillna(plot_data[FEATURES].median())
    plot_data["performance"] = plot_data[TARGET].map(performance_category)

    # Bar chart: average outcome by performance category.
    order = ["Needs Improvement", "Average", "Good", "Excellent"]
    plt.figure(figsize=(8, 5))
    sns.barplot(data=plot_data, x="performance", y=TARGET, order=order, hue="performance", legend=False, palette="crest")
    plt.title("Average Final Marks by Performance Category")
    plt.xlabel("Performance category")
    plt.ylabel("Final marks (0-100)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "bar_performance_category.png", dpi=160)
    plt.close()

    # Histogram: target distribution.
    plt.figure(figsize=(8, 5))
    sns.histplot(data=plot_data, x=TARGET, bins=10, kde=True, color="#457b9d")
    plt.title("Distribution of Final Marks")
    plt.xlabel("Final marks (0-100)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "histogram_final_marks.png", dpi=160)
    plt.close()

    # Scatter plots: selected academic features against the target.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = {"attendance": "Attendance (%)", "study_hours": "Daily study hours", "previous_marks": "Previous marks"}
    for ax, col in zip(axes, FEATURES):
        sns.regplot(data=plot_data, x=col, y=TARGET, ax=ax, scatter_kws={"alpha": 0.7}, line_kws={"color": "crimson"})
        ax.set_xlabel(labels[col])
        ax.set_ylabel("Final marks")
        ax.set_title(f"{labels[col]} vs final marks")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "scatter_feature_relationships.png", dpi=160)
    plt.close(fig)

    # Box plot: target spread across performance bands.
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_data, x="performance", y=TARGET, order=order, hue="performance", legend=False, palette="pastel")
    plt.title("Final Mark Spread by Performance Category")
    plt.xlabel("Performance category")
    plt.ylabel("Final marks")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "box_performance_category.png", dpi=160)
    plt.close()

    # Correlation heatmap for numeric inputs and outcome.
    plt.figure(figsize=(7, 5))
    sns.heatmap(numeric.corr(numeric_only=True), annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Academic Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()
    return plot_data


def fit_and_evaluate(frame: pd.DataFrame) -> tuple[object, pd.DataFrame, dict[str, float]]:
    X = frame[FEATURES]
    y = frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # Imputation is learned only from each training fold / the training split.
    model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    cv = cross_validate(
        model, X_train, y_train, cv=5,
        scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
        return_train_score=False,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    pred_frame = pd.DataFrame({
        "student_name": frame.loc[X_test.index, "student_name"].values,
        "actual_final_marks": y_test.values,
        "predicted_final_marks": predictions,
        "absolute_error": np.abs(y_test.values - predictions),
    })
    metrics = {
        "test_MAE": float(mean_absolute_error(y_test, predictions)),
        "test_RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "test_R2": float(r2_score(y_test, predictions)),
        "CV_MAE_mean": float(-cv["test_mae"].mean()),
        "CV_MAE_std": float(cv["test_mae"].std()),
        "CV_RMSE_mean": float(-cv["test_rmse"].mean()),
        "CV_R2_mean": float(cv["test_r2"].mean()),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pred_frame.to_csv(REPORT_DIR / "actual_vs_predicted.csv", index=False)
    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    plt.figure(figsize=(6, 6))
    sns.scatterplot(data=pred_frame, x="actual_final_marks", y="predicted_final_marks", s=70)
    low = min(pred_frame["actual_final_marks"].min(), pred_frame["predicted_final_marks"].min())
    high = max(pred_frame["actual_final_marks"].max(), pred_frame["predicted_final_marks"].max())
    plt.plot([low, high], [low, high], "r--", label="Perfect prediction")
    plt.xlabel("Actual final marks")
    plt.ylabel("Predicted final marks")
    plt.title("Actual vs Predicted Marks (Test Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()
    return model, pred_frame, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze student performance and estimate final marks.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to a compatible CSV dataset")
    args = parser.parse_args()
    try:
        data, clean_report = load_and_clean(args.data)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(clean_report, name="count").to_csv(REPORT_DIR / "data_cleaning_summary.csv", header=True)
    plot_data = save_eda(data)
    model, predictions, metrics = fit_and_evaluate(data)
    print("STUDENT PERFORMANCE ANALYSIS AND PREDICTION")
    print(f"\nRows after cleaning: {len(data)}")
    print("Cleaning summary:")
    for key, value in clean_report.items():
        print(f"  {key.replace('_', ' ')}: {value}")
    print("\nDescriptive statistics:")
    print(data[FEATURES + [TARGET]].describe().round(2).to_string())
    print("\nTest and 5-fold training cross-validation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}")
    corr = plot_data[FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(ascending=False)
    print("\nFeature correlations with final marks (association, not causation):")
    print(corr.round(3).to_string())
    print("\nActual vs predicted test-set sample:")
    print(predictions.head(10).round(2).to_string(index=False))
    print(f"\nCharts: {PLOT_DIR}")
    print(f"Evaluation files: {REPORT_DIR}")
    print("\nNew student estimate (illustrative only):")
    try:
        attendance = float(input("Attendance percentage (0-100): "))
        study_hours = float(input("Daily study hours (0 or more): "))
        previous = float(input("Previous marks (0-100): "))
        if not (0 <= attendance <= 100 and study_hours >= 0 and 0 <= previous <= 100):
            raise ValueError("Inputs are outside the allowed range.")
        estimate = float(model.predict(pd.DataFrame([[attendance, study_hours, previous]], columns=FEATURES))[0])
        estimate = float(np.clip(estimate, 0, 100))
        print(f"Estimated final marks: {estimate:.2f}/100 ({performance_category(estimate)})")
    except ValueError as exc:
        print(f"Prediction skipped: {exc}")
    print("\nNote: results describe this dataset and do not prove that any factor causes marks to change.")


if __name__ == "__main__":
    main()
