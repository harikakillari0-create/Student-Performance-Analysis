# Student Performance Analysis and Prediction System

A Python project that explores academic patterns in student grade data and demonstrates Linear Regression for predicting final Mathematics grades.

## Dataset and attribution

This project uses the **Mathematics subset** (`data/student-mat.csv`) of the UCI Student Performance dataset. The source dataset includes records from two Portuguese secondary schools and was collected from school reports and questionnaires. The Mathematics subset has 395 records. The source describes `studytime` as an ordinal weekly category (1: under 2 hours, 2: 2-5 hours, 3: 5-10 hours, 4: over 10 hours), `absences` as a count, `G2` as the second-period grade, and `G3` as the final-period grade on a 0-20 scale.

**Citation:** Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included data dictionary is `data/UCI_data_dictionary.txt`.

The UCI data does not contain an attendance percentage or an exact study-hours value. This project uses absences as an inverse attendance indicator and uses the original ordinal weekly studytime category; it does not invent percentages or exact hours. Generated IDs such as `MATH-0001` are row labels for reports, not source student identities.

## Objectives and workflow

- Inspect the dataset, remove exact duplicates, count missing values, remove records with missing target values, and impute missing inputs in the training pipeline.
- Calculate mean, median, and standard deviation; explore academic relationships with charts and a correlation heatmap.
- Train Linear Regression using absences, weekly studytime category, and G2 to predict G3.
- Evaluate using an 80/20 train/test split, MAE, RMSE, R-squared, and five-fold cross-validation on the training data.
- Save actual-vs-predicted results, charts, metrics, and a PDF report.

The model includes G2, which is known before the final-period grade and strongly associated with G3. This is a late-period grade estimate, not an early-term warning model. Correlation does not establish causation, and outputs should not be used to make individual student decisions.

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, and ReportLab.

## Setup

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the analysis

```powershell
python Backup.py
```

The script prints data-quality counts, descriptive statistics, feature correlations, test and cross-validation metrics, actual-versus-predicted rows, and an interactive example prediction. It saves visualizations and CSV reports under `outputs/`.

Run the notebook in Jupyter:

```powershell
jupyter notebook notebooks/student_performance_analysis.ipynb
```

Use **Run All**, then save the notebook to embed its executed outputs.

Build the PDF after running the analysis:

```powershell
python src/build_report.py
```

Fill in the cover fields in `src/build_report.py` and regenerate the PDF before submission. Take screenshots of the executed notebook and terminal results and add them to `screenshots/` if required by your instructor.

## Repository contents and outputs

- `Backup.py` — data cleaning, EDA, charts, regression, evaluation, and interactive prediction.
- `data/student-mat.csv` — original UCI Mathematics CSV.
- `data/UCI_data_dictionary.txt` — dataset documentation from UCI.
- `notebooks/student_performance_analysis.ipynb` — guided analysis notebook.
- `src/build_report.py` and `Project_Report.pdf` — report generator and current report (student cover fields need completion).
- `outputs/visualizations/` — bar chart, histogram, feature scatter plots, box plot, correlation heatmap, and test-set actual-vs-predicted plot.
- `outputs/evaluation_results/` — cleaning summary, descriptive statistics, correlation matrix, model metrics, and actual-vs-predicted CSV.
- `outputs/evaluation_results/support_review_candidates.csv` — anonymized generated row IDs meeting the documented human-review screen (G2 below 10/20 and absences at/above the sample 75th percentile). This is a discussion aid, not a label or decision.
- `screenshots/` — add execution screenshots here if your instructor requires them.

## Evaluation notes and limitations

The pipeline fits median imputation only on each training fold, avoiding leakage into the test data. Five-fold cross-validation is applied to the training portion, and the held-out test set is used for final MAE, RMSE, and R-squared. Basic parameter tuning is omitted because ordinary Linear Regression has no relevant hyperparameter in this setup.

Latest run on the 395-row Mathematics subset (random_state=42): test MAE **1.242**, RMSE **2.047**, R-squared **0.796**; training-only five-fold CV mean MAE **1.148** (SD **0.099**), mean RMSE **1.896**, mean R-squared **0.826**. G2 has the strongest correlation with G3 (**0.905**); studytime has a small positive correlation (**0.098**); absences has a very small positive correlation (**0.034**) in this subset. These are descriptive patterns for this dataset and do not establish causality.

The dataset comes from two schools in Portugal and may not represent other settings. Study-time categories are broad, absences are not attendance percentages, and G2 makes the model useful only after the second grading period. The 10/20 pass-category threshold is an analysis assumption; confirm it matches the grading context before interpreting pass categories.
