# Student Performance Analysis and Prediction

A small Python project that summarizes a student marks dataset, groups results into performance categories, creates charts, evaluates a linear regression model, and estimates marks for a new student.

## Files

- `Backup.py` — analysis, chart generation, model training, and interactive prediction.
- `student_data.csv` — sample dataset included so the project runs immediately. The names and scores are fictional and intended for demonstration.
- `requirements.txt` — Python packages used by the project.
- `outputs/` — generated charts (created when the program runs; not committed to GitHub).

## Setup

Use Python 3.10 or newer. From this folder, install the packages:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python Backup.py
```

The program prints a summary, evaluates a linear regression model using a held-out test split, and asks for attendance, study hours, and previous marks. It saves two charts under `outputs/`.

To use another CSV file:

```bash
python Backup.py --data path/to/your_student_data.csv
```

The CSV needs these columns: `student_name`, `attendance`, `study_hours`, `previous_marks`, and `final_marks`. Attendance and marks should be numbers from 0 to 100; study hours must be non-negative. At least five rows are required.

## Notes

This is an educational demonstration. Its small sample dataset is not suitable for real student assessment. Model accuracy can vary with the data, and a predicted mark is only an estimate.
