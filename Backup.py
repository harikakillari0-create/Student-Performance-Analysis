import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts without requiring a desktop window.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


DATA_FILE = Path(__file__).with_name("student_data.csv")
OUTPUT_DIR = Path(__file__).with_name("outputs")
FEATURES = ["attendance", "study_hours", "previous_marks"]
REQUIRED_COLUMNS = {"student_name", "attendance", "study_hours", "previous_marks", "final_marks"}


def performance_category(marks: float) -> str:
    """Convert a mark from 0–100 into a simple performance category."""
    if marks >= 80:
        return "Excellent"
    if marks >= 65:
        return "Good"
    if marks >= 50:
        return "Average"
    return "Needs Improvement"


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\nKeep student_data.csv beside this script."
        )
    data = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("The dataset has no student records.")
    for column in FEATURES + ["final_marks"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[list(REQUIRED_COLUMNS - {"student_name"})].isna().any().any():
        raise ValueError("Numeric columns contain blank or non-numeric values.")
    for column in ("attendance", "previous_marks", "final_marks"):
        if not data[column].between(0, 100).all():
            raise ValueError(f"{column} values must be between 0 and 100.")
    if (data["study_hours"] < 0).any():
        raise ValueError("study_hours values cannot be negative.")
    if len(data) < 5:
        raise ValueError("At least 5 student records are needed to train and evaluate the model.")
    return data


def make_charts(data: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.figure(figsize=(9, 5))
    plt.bar(data["student_name"], data["final_marks"], color="steelblue")
    plt.title("Student Final Marks")
    plt.xlabel("Student")
    plt.ylabel("Final marks")
    plt.ylim(0, 100)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "marks_by_student.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(data["attendance"], data["final_marks"], color="darkorange")
    plt.title("Attendance vs Final Marks")
    plt.xlabel("Attendance (%)")
    plt.ylabel("Final marks")
    plt.xlim(0, 100)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "attendance_vs_marks.png", dpi=150)
    plt.close()


def get_number(prompt: str, low: float, high: float | None = None) -> float:
    while True:
        raw = input(prompt).strip()
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if value < low or (high is not None and value > high):
            limit = f"between {low:g} and {high:g}" if high is not None else f"at least {low:g}"
            print(f"Please enter a value {limit}.")
            continue
        return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze student results and estimate final marks.")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="CSV dataset (default: student_data.csv beside this script)")
    args = parser.parse_args()

    try:
        data = load_data(args.data)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    print("\nSTUDENT PERFORMANCE ANALYSIS AND PREDICTION")
    print("\nStudent records:")
    print(data.head().to_string(index=False))
    print(f"\nTotal students: {len(data)}")
    print(f"Average final marks: {data['final_marks'].mean():.2f}")
    print(f"Average attendance: {data['attendance'].mean():.2f}%")
    print(f"Average study hours: {data['study_hours'].mean():.2f} per day")

    data["performance"] = data["final_marks"].apply(performance_category)
    print("\nPerformance by student:")
    print(data[["student_name", "final_marks", "performance"]].to_string(index=False))
    print("\nStudents in each category:")
    print(data["performance"].value_counts().to_string())

    make_charts(data)
    print(f"\nCharts saved in: {OUTPUT_DIR}")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["final_marks"], test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    error = mean_absolute_error(y_test, model.predict(X_test))
    print(f"\nLinear regression test-set mean absolute error: {error:.2f} marks")
    print("Note: this is a small sample dataset; predictions are estimates, not guarantees.")

    print("\nNEW STUDENT PREDICTION")
    attendance = get_number("Enter attendance percentage (0–100): ", 0, 100)
    study_hours = get_number("Enter daily study hours (0 or more): ", 0)
    previous_marks = get_number("Enter previous exam marks (0–100): ", 0, 100)
    new_student = pd.DataFrame([[attendance, study_hours, previous_marks]], columns=FEATURES)
    predicted_marks = float(model.predict(new_student)[0])
    bounded_marks = min(100.0, max(0.0, predicted_marks))
    print(f"\nEstimated final marks: {bounded_marks:.2f}/100")
    print(f"Estimated category: {performance_category(bounded_marks)}")
    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
