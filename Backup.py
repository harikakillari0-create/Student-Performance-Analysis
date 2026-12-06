"""Student Performance Analysis and Prediction using the UCI math dataset."""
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
DEFAULT_DATA = BASE_DIR / "data" / "student-mat.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "visualizations"
REPORT_DIR = OUTPUT_DIR / "evaluation_results"
FEATURES = ["absences", "studytime", "previous_marks"]
TARGET = "final_marks"
REQUIRED = {"student_id", *FEATURES, TARGET}
PASS_MARK = 10  # UCI grade scale is 0-20; confirm any local grading rule separately.
STUDYTIME_LABELS = {1: "<2 hours/week", 2: "2-5 hours/week", 3: "5-10 hours/week", 4: ">10 hours/week"}


def performance_category(mark: float) -> str:
    if mark >= 16:
        return "Excellent"
    if mark >= 14:
        return "Good"
    if mark >= PASS_MARK:
        return "Pass"
    return "Below Pass"


def load_and_clean(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    raw = pd.read_csv(path, sep=None, engine="python")
    before = len(raw)
    duplicate_count = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().copy()

    # Map UCI Mathematics records to the small set of academic fields in this project.
    if {"absences", "studytime", "G2", "G3"}.issubset(raw.columns):
        frame = pd.DataFrame({
            "student_id": [f"MATH-{i:04d}" for i in range(1, len(raw) + 1)],
            "absences": raw["absences"],
            "studytime": raw["studytime"],
            "previous_marks": raw["G2"],
            "final_marks": raw["G3"],
        })
    else:
        frame = raw
    missing_columns = REQUIRED - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Required columns missing: {sorted(missing_columns)}")
    for col in FEATURES + [TARGET]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    missing_target = int(frame[TARGET].isna().sum())
    frame = frame.dropna(subset=[TARGET]).copy()
    frame["student_id"] = frame["student_id"].fillna("Unknown")
    frame[FEATURES] = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    for col in ("previous_marks", TARGET):
        if not frame[col].dropna().between(0, 20).all():
            raise ValueError(f"{col} values must be on the UCI 0-20 grade scale.")
    if (frame["absences"].dropna() < 0).any():
        raise ValueError("Absence counts cannot be negative.")
    if not frame["studytime"].dropna().isin([1, 2, 3, 4]).all():
        raise ValueError("studytime must be category 1, 2, 3, or 4.")
    if len(frame) < 10:
        raise ValueError("At least 10 usable records are needed.")
    cleaning = {
        "rows_before_cleaning": before,
        "duplicate_rows_removed": duplicate_count,
        "rows_removed_for_missing_target": missing_target,
        "rows_after_cleaning": len(frame),
        "feature_cells_missing": int(frame[FEATURES].isna().sum().sum()),
    }
    return frame.reset_index(drop=True), cleaning


def save_eda(frame: pd.DataFrame) -> pd.DataFrame:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    numeric = frame[FEATURES + [TARGET]]
    numeric.describe().T.to_csv(REPORT_DIR / "descriptive_statistics.csv")
    numeric.corr().to_csv(REPORT_DIR / "correlation_matrix.csv")
    plot_data = frame.copy()
    plot_data[FEATURES] = plot_data[FEATURES].fillna(plot_data[FEATURES].median())
    plot_data["performance"] = plot_data[TARGET].map(performance_category)
    # Transparent screening rule for human review only: previous grade below
    # the assumed 10/20 pass mark and absences at/above the sample 75th percentile.
    absence_review_cutoff = float(plot_data["absences"].quantile(0.75))
    review = plot_data[(plot_data["previous_marks"] < PASS_MARK) & (plot_data["absences"] >= absence_review_cutoff)][
        ["student_id", "absences", "studytime", "previous_marks", TARGET]
    ].copy()
    review["review_reason"] = "G2 below 10/20 and absences at/above 75th percentile"
    review.to_csv(REPORT_DIR / "support_review_candidates.csv", index=False)
    order = ["Below Pass", "Pass", "Good", "Excellent"]

    plt.figure(figsize=(8, 5))
    sns.countplot(data=plot_data, x="performance", order=order, hue="performance", legend=False, palette="crest")
    plt.title("Student Count by Final-Grade Category")
    plt.xlabel("Final-grade category (G3)")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "bar_performance_category.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=plot_data, x=TARGET, bins=11, kde=True, color="#457b9d")
    plt.title("Distribution of Mathematics Final Grades (G3)")
    plt.xlabel("Final grade (0-20)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "histogram_final_marks.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    labels = {"absences": "School absences (count)", "studytime": "Weekly study-time category (1-4)", "previous_marks": "Previous-period grade G2 (0-20)"}
    for ax, col in zip(axes, FEATURES):
        sns.regplot(data=plot_data, x=col, y=TARGET, ax=ax, scatter_kws={"alpha": 0.55}, line_kws={"color": "crimson"})
        ax.set_xlabel(labels[col])
        ax.set_ylabel("Final grade G3 (0-20)")
        ax.set_title(f"{labels[col]} vs G3")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "scatter_feature_relationships.png", dpi=160)
    plt.close(fig)

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_data, x="performance", y=TARGET, order=order, hue="performance", legend=False, palette="pastel")
    plt.title("Final-Grade Distribution by Category")
    plt.xlabel("Final-grade category")
    plt.ylabel("Final grade G3 (0-20)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "box_performance_category.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Correlation Heatmap: Academic Features")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()
    return plot_data


def fit_and_evaluate(frame: pd.DataFrame) -> tuple[object, pd.DataFrame, dict[str, float]]:
    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    cv = cross_validate(model, X_train, y_train, cv=5, scoring={
        "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"
    })
    model.fit(X_train, y_train)
    # Keep reported mark predictions within the source grade scale (0-20).
    predicted = np.clip(model.predict(X_test), 0, 20)
    pred_frame = pd.DataFrame({
        "student_id": frame.loc[X_test.index, "student_id"].values,
        "actual_final_grade_G3": y_test.values,
        "predicted_final_grade_G3": predicted,
        "absolute_error": np.abs(y_test.values - predicted),
    })
    metrics = {
        "test_MAE": float(mean_absolute_error(y_test, predicted)),
        "test_RMSE": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "test_R2": float(r2_score(y_test, predicted)),
        "CV_MAE_mean": float(-cv["test_mae"].mean()),
        "CV_MAE_std": float(cv["test_mae"].std()),
        "CV_RMSE_mean": float(-cv["test_rmse"].mean()),
        "CV_R2_mean": float(cv["test_r2"].mean()),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pred_frame.to_csv(REPORT_DIR / "actual_vs_predicted.csv", index=False)
    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    plt.figure(figsize=(6, 6))
    sns.scatterplot(data=pred_frame, x="actual_final_grade_G3", y="predicted_final_grade_G3", s=55)
    lo = min(pred_frame.iloc[:, 1].min(), pred_frame.iloc[:, 2].min())
    hi = max(pred_frame.iloc[:, 1].max(), pred_frame.iloc[:, 2].max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    plt.xlabel("Actual final grade G3")
    plt.ylabel("Predicted final grade G3")
    plt.title("Actual vs Predicted Final Grades (Test Set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()
    return model, pred_frame, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore UCI student performance and estimate final grades.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to UCI student-mat.csv")
    args = parser.parse_args()
    try:
        data, clean = load_and_clean(args.data)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(clean, name="count").to_csv(REPORT_DIR / "data_cleaning_summary.csv", header=True)
    plot_data = save_eda(data)
    review = pd.read_csv(REPORT_DIR / "support_review_candidates.csv")
    model, predictions, metrics = fit_and_evaluate(data)
    print("STUDENT PERFORMANCE ANALYSIS AND PREDICTION")
    print(f"\nCleaned rows: {len(data)} (UCI Mathematics subset)")
    print("Cleaning summary:")
    for key, value in clean.items():
        print(f"  {key.replace('_', ' ')}: {value}")
    print("\nDescriptive statistics:")
    print(data[FEATURES + [TARGET]].describe().round(2).to_string())
    print("\nTest and five-fold training cross-validation metrics (grade scale 0-20):")
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}")
    corr = plot_data[FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(ascending=False)
    print("\nFeature correlations with G3 (association, not causation):")
    print(corr.round(3).to_string())
    print("Absences are an inverse attendance indicator; the dataset has no attendance percentage.")
    print("Studytime is an ordinal weekly category, not a measured number of hours.")
    print(f"Records flagged for educator review by the documented screening rule: {len(review)} (see support_review_candidates.csv).")
    print("\nActual vs predicted test-set sample:")
    print(predictions.head(10).round(2).to_string(index=False))
    print(f"\nCharts: {PLOT_DIR}\nEvaluation files: {REPORT_DIR}")
    print("\nExample prediction using the same UCI feature definitions:")
    try:
        absences = float(input("School absences (0 or more): "))
        studytime = int(input("Weekly study-time category (1=<2h, 2=2-5h, 3=5-10h, 4=>10h): "))
        previous = float(input("Previous-period grade G2 (0-20): "))
        if absences < 0 or studytime not in (1, 2, 3, 4) or not 0 <= previous <= 20:
            raise ValueError("Inputs are outside the allowed range.")
        estimate = float(np.clip(model.predict(pd.DataFrame([[absences, studytime, previous]], columns=FEATURES))[0], 0, 20))
        print(f"Estimated final grade G3: {estimate:.2f}/20 ({performance_category(estimate)})")
    except ValueError as exc:
        print(f"Prediction skipped: {exc}")
    print("\nFindings are associations in this source dataset, not evidence of causation or individual outcomes.")


if __name__ == "__main__":
    main()
