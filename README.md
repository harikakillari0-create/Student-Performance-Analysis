# Student Performance Analysis and Prediction System

An educational Python project that explores the relationship between attendance, study hours, previous marks, and final marks, then demonstrates a Linear Regression model.

> **Dataset warning:** `student_data.csv` contains 20 fictional demonstration records. It is not an original student dataset and the model scores are not meaningful evidence about real students. The assignment asks for an original, attributable dataset; replace the demo CSV with an approved dataset and record its source before final submission.

## Objectives

- Inspect and clean a student-performance CSV, including duplicate rows and missing values.
- Calculate descriptive statistics and explore academic-feature associations.
- Produce a bar chart, histogram, scatter plots, box plot, and correlation heatmap.
- Train and evaluate Linear Regression with a held-out test set and training-only five-fold cross-validation.
- Save actual-versus-predicted marks, metrics, and visual outputs for interpretation.

## Dataset

The demo file has columns `student_name`, `attendance`, `study_hours`, `previous_marks`, and `final_marks`. Attendance and marks are percentages/marks on a 0-100 scale; study hours are daily hours. Its values are fictional examples authored for this project, not observations collected from students. There is no external dataset source to cite for this demo file.

When replacing it, use an authorized dataset and cite its title, author/provider, URL, access date, and license or usage terms here. The CSV must contain the five columns above. Keep student data anonymized and do not upload identifiable or restricted student records to a public repository.

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, and Scikit-learn. A Jupyter notebook is included for a guided walkthrough.

## Setup

Use Python 3.10 or newer. In a terminal opened at the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install requirements:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the analysis

```bash
python Backup.py
```

The script prints cleaning counts, mean/median/standard deviation, feature correlations, test-set MAE/RMSE/R², five-fold training cross-validation, and actual-versus-predicted marks. It then asks for an example new-student prediction.

To analyze another compatible CSV:

```bash
python Backup.py --data path/to/student_data.csv
```

Run the notebook with Jupyter:

```bash
jupyter notebook notebooks/student_performance_analysis.ipynb
```

Rebuild the PDF report after running the analysis:

```bash
python src/build_report.py
```

## Outputs

- `outputs/visualizations/` — bar chart, histogram, feature scatter plots, box plot, correlation heatmap, and actual-vs-predicted chart.
- `outputs/evaluation_results/data_cleaning_summary.csv` — duplicate, missing-target, and row counts.
- `outputs/evaluation_results/descriptive_statistics.csv` and `correlation_matrix.csv` — summary tables.
- `outputs/evaluation_results/model_metrics.csv` — test and cross-validation metrics.
- `outputs/evaluation_results/actual_vs_predicted.csv` — test-set predictions and absolute errors.
- `Project_Report.pdf` — generated report; student details are left as fields to fill in.
- `screenshots/` — add your own screenshots of a notebook run and terminal results before submission; generated chart files are available under `outputs/visualizations/`.

## Model and evaluation

The target is `final_marks`; inputs are attendance, daily study hours, and previous marks. An 80/20 split with a fixed random seed is used. Median imputation is inside a Scikit-learn Pipeline so it is fitted on training folds only. Five-fold cross-validation is run on the training split. Test results use MAE, RMSE, and R². Hyperparameter tuning is omitted because ordinary Linear Regression has no relevant tuning parameter in this setup.

## Interpretation and limitations

Correlations show associations and do not establish cause and effect. Predictions are estimates, not grades or decisions. The bundled sample is very small and constructed, so its high evaluation scores are misleading for real-world use. Replace the data and rerun all outputs before presenting findings. The pass-mark threshold of 50 is only a demonstration assumption and should be changed to match the relevant grading policy.

### Demonstration run results

On the bundled 20-row fictional sample, the held-out test scores were MAE **0.306**, RMSE **0.341**, and R² **1.000**; five-fold training CV mean MAE was **0.623** (SD **0.243**), mean RMSE **0.741**, and mean R² **0.991**. The sample's feature correlations with final marks were attendance **0.999**, previous marks **0.999**, and study hours **0.985**. These near-perfect results reflect how the example rows were constructed and should not be used to claim real predictive performance.

The generated files under `outputs/` show the cleaning summary, descriptive statistics, correlation matrix, test predictions, and all charts. The PDF report summarizes the same demo run. Notebook output cells are blank until you run the notebook in Jupyter; capture the resulting notebook and terminal views in `screenshots/` for the evidence requirement.
