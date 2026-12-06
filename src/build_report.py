"""Build the project PDF report from the latest outputs/ artifacts."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORTS = OUT / "evaluation_results"
PLOTS = OUT / "visualizations"
PDF = ROOT / "Project_Report.pdf"


def build() -> None:
    metrics = pd.read_csv(REPORTS / "model_metrics.csv").iloc[0]
    stats = pd.read_csv(REPORTS / "descriptive_statistics.csv", index_col=0)
    clean = pd.read_csv(REPORTS / "data_cleaning_summary.csv", index_col=0).iloc[:, 0]
    corr = pd.read_csv(REPORTS / "correlation_matrix.csv", index_col=0)["final_marks"].drop("final_marks").sort_values(ascending=False)
    predictions = pd.read_csv(REPORTS / "actual_vs_predicted.csv")

    doc = SimpleDocTemplate(
        str(PDF), pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title="Student Performance Analysis and Prediction System",
        author="Student name to be completed",
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#17324d"), spaceAfter=12))
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8.5, leading=11, textColor=colors.HexColor("#4c5965")))
    story = []
    story += [Spacer(1, 22 * mm), Paragraph("Student Performance Analysis and Prediction System", styles["CoverTitle"])]
    story += [Paragraph("MINOR PROJECT REPORT - DEMONSTRATION DATA", ParagraphStyle(name="Subtitle", parent=styles["Heading2"], alignment=TA_CENTER, textColor=colors.HexColor("#d97706")))]
    story += [Spacer(1, 18 * mm)]
    cover = [
        ["Student name", "[Fill in]"],
        ["Student ID / roll number", "[Fill in]"],
        ["Institution / department", "[Fill in]"],
        ["Course / guide", "[Fill in]"],
        ["Date", "[Fill in]"],
    ]
    table = Table(cover, colWidths=[55 * mm, 95 * mm], rowHeights=12 * mm)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eaf0f6")), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#c4ced8")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    story += [table, Spacer(1, 16 * mm), Paragraph("Important: this draft uses a small, fictional demonstration CSV. Replace it with an authorized, documented dataset and rerun the analysis before treating results as findings about students.", styles["SmallNote"]), PageBreak()]

    story += [Paragraph("1. Introduction and objectives", styles["Heading1"]), Paragraph("This project demonstrates a Python workflow for summarizing student data, exploring associations among attendance, study hours, previous marks, and final marks, and estimating final marks with Linear Regression. The goal is to show an analysis workflow and identify records that merit human review, not to make decisions about students.", styles["BodyText"]), Spacer(1, 4 * mm)]
    story += [Paragraph("2. Dataset and source", styles["Heading1"]), Paragraph("The bundled student_data.csv contains 20 fictional, hand-authored example rows with student_name, attendance, study_hours, previous_marks, and final_marks. It is not an original observational dataset and has no external source attribution. The current submission therefore still needs an approved, attributable dataset to meet the assignment's original-dataset requirement.", styles["BodyText"]), Paragraph("Dataset fields use attendance and marks on a 0-100 scale; study_hours is daily hours. The pass threshold of 50 is a configurable demonstration assumption, not a universal academic rule.", styles["BodyText"]), Spacer(1, 4 * mm)]
    story += [Paragraph("3. Data preparation", styles["Heading1"])]
    clean_data = [["Data quality item", "Count"]] + [[str(k).replace("_", " "), str(int(v))] for k, v in clean.items()]
    table = Table(clean_data, colWidths=[105 * mm, 35 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .35, colors.grey), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")])]))
    story += [table, Spacer(1, 3 * mm), Paragraph("Duplicate rows are removed. Rows without a target are excluded. Missing feature values are imputed with a median inside the scikit-learn Pipeline, so each training fold learns its own imputer and test data does not leak into preprocessing.", styles["BodyText"]), PageBreak()]

    story += [Paragraph("4. Exploratory data analysis", styles["Heading1"])]
    desc = [["Measure", "Mean", "Median", "Std. dev."]]
    for col in ["attendance", "study_hours", "previous_marks", "final_marks"]:
        desc.append([col.replace("_", " "), f"{stats.loc[col, 'mean']:.2f}", f"{stats.loc[col, '50%']:.2f}", f"{stats.loc[col, 'std']:.2f}"])
    table = Table(desc, colWidths=[55 * mm, 28 * mm, 28 * mm, 30 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .35, colors.grey), ("ALIGN", (1, 1), (-1, -1), "RIGHT")]))
    story += [table, Spacer(1, 4 * mm), Paragraph("Pearson correlations with final marks (associations only): " + "; ".join(f"{k.replace('_', ' ')} = {v:.3f}" for k, v in corr.items()) + ". In this constructed sample, variables are strongly aligned by design; this should not be generalized to real students.", styles["BodyText"]), Spacer(1, 4 * mm)]
    for name in ["bar_performance_category.png", "histogram_final_marks.png", "scatter_feature_relationships.png", "box_performance_category.png", "correlation_heatmap.png"]:
        path = PLOTS / name
        if path.exists():
            img = Image(str(path), width=160 * mm, height=78 * mm if "scatter" not in name else 52 * mm, kind="proportional")
            story += [img, Spacer(1, 3 * mm)]
    story += [PageBreak(), Paragraph("5. Model development and evaluation", styles["Heading1"]), Paragraph("The target is final_marks. Inputs are attendance, study_hours, and previous_marks. The data is divided into 80% training and 20% test rows with random_state=42. A median imputer and LinearRegression estimator are placed in a Pipeline. Five-fold cross-validation is applied to the training split; the held-out test set is used once for final metrics.", styles["BodyText"]), Spacer(1, 4 * mm)]
    metric_table = [["Metric", "Result"], ["Test MAE", f"{metrics['test_MAE']:.3f}"], ["Test RMSE", f"{metrics['test_RMSE']:.3f}"], ["Test R²", f"{metrics['test_R2']:.3f}"], ["5-fold CV MAE (mean ± SD)", f"{metrics['CV_MAE_mean']:.3f} ± {metrics['CV_MAE_std']:.3f}"], ["5-fold CV RMSE (mean)", f"{metrics['CV_RMSE_mean']:.3f}"], ["5-fold CV R² (mean)", f"{metrics['CV_R2_mean']:.3f}"]]
    table = Table(metric_table, colWidths=[75 * mm, 55 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .35, colors.grey), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")])]))
    story += [table, Spacer(1, 3 * mm)]
    chart = PLOTS / "actual_vs_predicted.png"
    if chart.exists():
        story += [Image(str(chart), width=115 * mm, height=105 * mm, kind="proportional"), Spacer(1, 3 * mm)]
    rows = [["Student", "Actual", "Predicted", "Abs. error"]]
    for _, row in predictions.iterrows():
        rows.append([str(row.student_name), f"{row.actual_final_marks:.1f}", f"{row.predicted_final_marks:.1f}", f"{row.absolute_error:.2f}"])
    table = Table(rows, colWidths=[50 * mm, 28 * mm, 32 * mm, 32 * mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324d")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .35, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    story += [Paragraph("Held-out test predictions", styles["Heading2"]), table, PageBreak()]

    story += [Paragraph("6. Interpretation, support, and limitations", styles["Heading1"]), Paragraph("In this sample the features have strong positive correlations with final marks. This is a property of the constructed rows and is not causal evidence. The output can help demonstrate how a flag for human review might be produced, but the sample is too small and artificial to identify real students needing support. Any real intervention should use current, authorized data and educator review.", styles["BodyText"]), Paragraph("Limitations: only 20 fictional rows; no independent real-world validation; the pass mark is assumed; only a simple linear model is used; metrics are unstable on a small holdout; no classification model or hyperparameter search is included. Future work: replace demo data with a cited, permission-cleared dataset, investigate fairness and privacy, collect a larger representative sample, compare models using training-only cross-validation, and validate with educators.", styles["BodyText"]), Paragraph("7. Conclusion", styles["Heading1"]), Paragraph("The project demonstrates data cleaning, descriptive analysis, five required chart types, a leakage-aware Linear Regression workflow, test-set metrics, cross-validation, and predictions. Its current numerical results are educational examples only. Replace the fictional CSV and rerun the notebook and report before submitting as evidence about student outcomes.", styles["BodyText"]), Paragraph("8. References and reproducibility", styles["Heading1"]), Paragraph("Project source code and requirements are included in this repository. The bundled sample data was created for demonstration and has no external citation. Run `python Backup.py` to regenerate the charts and CSV reports, then run `python src/build_report.py` to rebuild this PDF. Student details on the cover are intentionally left for completion.", styles["BodyText"])]

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#617181"))
        canvas.drawString(18 * mm, 10 * mm, "Student Performance Analysis - Demo Data Draft")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Created {PDF}")


if __name__ == "__main__":
    build()
