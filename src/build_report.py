"""Build Project_Report.pdf from the latest analysis artifacts."""
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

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
    support = pd.read_csv(REPORTS / "support_review_candidates.csv")
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=17*mm, bottomMargin=17*mm, title="Student Performance Analysis and Prediction System")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#17324d"), spaceAfter=12))
    styles.add(ParagraphStyle(name="SmallNote", parent=styles["BodyText"], fontSize=8.5, leading=11, textColor=colors.HexColor("#4c5965")))
    story = [Spacer(1, 18*mm), Paragraph("Student Performance Analysis and Prediction System", styles["CoverTitle"]), Paragraph("MINOR PROJECT REPORT", ParagraphStyle(name="Subtitle", parent=styles["Heading2"], alignment=TA_CENTER, textColor=colors.HexColor("#d97706"))), Spacer(1, 18*mm)]
    cover = [["Student name", "[Fill in]"], ["Student ID / roll number", "[Fill in]"], ["Institution / department", "[Fill in]"], ["Course / guide", "[Fill in]"], ["Date", "[Fill in]"]]
    t = Table(cover, colWidths=[55*mm, 95*mm], rowHeights=12*mm)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#eaf0f6")),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#c4ced8")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8)]))
    story += [t, Spacer(1, 12*mm), Paragraph("Dataset: UCI Student Performance, Mathematics subset. It is public research data, not data from the student's own school; results may not generalize to another school or grading system.", styles["SmallNote"]), PageBreak()]

    story += [Paragraph("1. Introduction and objectives", styles["Heading1"]), Paragraph("This project explores academic patterns and estimates final Mathematics grades with Linear Regression. It examines school absences, weekly study-time category, and the previous-period grade. The goal is to demonstrate analysis and identify patterns for discussion, not to make decisions about individual students.", styles["BodyText"]), Paragraph("2. Dataset and source", styles["Heading1"]), Paragraph("The Mathematics CSV has 395 records from the UCI Student Performance dataset. The source data was collected from two Portuguese secondary schools using school reports and questionnaires. The original G1 and G2 fields are first- and second-period grades; G3 is the final-period target on a 0-20 scale. Studytime is an ordinal weekly category: 1=<2 hours, 2=2-5 hours, 3=5-10 hours, 4=>10 hours. Absences are counts, not attendance percentages. Synthetic row labels in outputs are created only to identify records; they are not student names.", styles["BodyText"]), Paragraph("Source: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. License: Creative Commons Attribution 4.0 International (CC BY 4.0). See the dataset page for full documentation.", styles["SmallNote"]), Paragraph("3. Data cleaning and feature engineering", styles["Heading1"])]
    clean_rows = [["Data-quality item", "Count"]] + [[str(k).replace("_", " "), str(int(v))] for k,v in clean.items()]
    t = Table(clean_rows, colWidths=[105*mm,35*mm]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.35,colors.grey),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f6f8")])]))
    story += [t, Spacer(1,3*mm), Paragraph("Exact duplicate rows are removed; rows without G3 are dropped; missing input values are median-imputed inside a Scikit-learn Pipeline fitted on training folds only. Feature engineering maps G2 to previous_marks and G3 to final_marks. Absences are interpreted as an inverse attendance indicator, without converting them to a percentage because a term-day denominator is unavailable. The model keeps studytime as an ordinal category, not a numeric count of hours.", styles["BodyText"]), PageBreak()]

    story += [Paragraph("4. Exploratory data analysis", styles["Heading1"])]
    desc = [["Measure", "Mean", "Median", "Std. dev."]]
    for col in ["absences","studytime","previous_marks","final_marks"]:
        desc.append([col.replace("_"," "),f"{stats.loc[col,'mean']:.2f}",f"{stats.loc[col,'50%']:.2f}",f"{stats.loc[col,'std']:.2f}"])
    t = Table(desc,colWidths=[55*mm,28*mm,28*mm,30*mm]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.35,colors.grey),("ALIGN",(1,1),(-1,-1),"RIGHT")]))
    story += [t, Spacer(1,4*mm), Paragraph("Pearson correlations with G3 (associations, not causes): " + "; ".join(f"{k.replace('_',' ')} = {v:.3f}" for k,v in corr.items()) + ". The G2 grade is available before G3 and is a strong predictor; this is an end-of-period estimate, not an early-term warning model.", styles["BodyText"]), Spacer(1,4*mm)]
    for name in ["bar_performance_category.png","histogram_final_marks.png","scatter_feature_relationships.png","box_performance_category.png","correlation_heatmap.png"]:
        p=PLOTS/name
        if p.exists(): story += [Image(str(p),width=160*mm,height=78*mm if "scatter" not in name else 52*mm,kind="proportional"),Spacer(1,3*mm)]
    story += [PageBreak(), Paragraph("5. Machine-learning method and evaluation",styles["Heading1"]), Paragraph("Inputs are absences, weekly studytime category, and G2; target is G3. An 80/20 train/test split uses random_state=42. Median imputation and Linear Regression are in a Pipeline. Five-fold cross-validation is applied to the training split, then the held-out test split is used for the final MAE, RMSE, and R-squared metrics. Hyperparameter tuning is omitted because ordinary Linear Regression has no tuned parameter in this configuration.",styles["BodyText"]),Spacer(1,4*mm)]
    rows=[["Metric","Result"],["Test MAE",f"{metrics['test_MAE']:.3f}"],["Test RMSE",f"{metrics['test_RMSE']:.3f}"],["Test R-squared",f"{metrics['test_R2']:.3f}"],["5-fold CV MAE (mean +/- SD)",f"{metrics['CV_MAE_mean']:.3f} +/- {metrics['CV_MAE_std']:.3f}"],["5-fold CV RMSE (mean)",f"{metrics['CV_RMSE_mean']:.3f}"],["5-fold CV R-squared (mean)",f"{metrics['CV_R2_mean']:.3f}"]]
    t=Table(rows,colWidths=[75*mm,55*mm]); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.35,colors.grey),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f6f8")])]))
    story += [t,Spacer(1,3*mm)]
    chart=PLOTS/"actual_vs_predicted.png"
    if chart.exists(): story += [Image(str(chart),width=110*mm,height=95*mm,kind="proportional"),Spacer(1,3*mm)]
    pred_rows=[["Record ID","Actual G3","Predicted G3","Abs. error"]]
    for _,r in predictions.iterrows(): pred_rows.append([str(r.student_id),f"{r.actual_final_grade_G3:.1f}",f"{r.predicted_final_grade_G3:.1f}",f"{r.absolute_error:.2f}"])
    t=Table(pred_rows,colWidths=[45*mm,30*mm,35*mm,32*mm],repeatRows=1); t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324d")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.35,colors.grey),("FONTSIZE",(0,0),(-1,-1),8)]))
    story += [Paragraph("Held-out test predictions",styles["Heading2"]),t,PageBreak()]

    story += [Paragraph("6. Interpretation, support, and limitations",styles["Heading1"]),Paragraph("A screening list flags records only when G2 is below 10/20 and absences are at/above the dataset's 75th percentile. It identifies " + str(len(support)) + " records for educator review only; this is not a diagnosis, support decision, or prediction of a student's needs. IDs are generated row labels. Full details are in outputs/evaluation_results/support_review_candidates.csv. UCI reports strong association between G1/G2 and G3; because G2 is included, this model estimates final marks after the second period. It does not establish that study time or attendance causes a change in grades.",styles["BodyText"]),Paragraph("Limitations: the data comes from two Portuguese schools and may not represent other students, schools, or grading systems; absence count is not an attendance percentage; studytime is a broad ordinal category; the target is the source's 0-20 grade; individual row IDs are generated labels; and the model is a basic linear baseline. The pass threshold of 10 is used as an analysis assumption and should be checked against the course context. Future work could compare early-term models without G2, validate on a separate cohort, study fairness and privacy, and compare models using training-only cross-validation.",styles["BodyText"]),Paragraph("7. Conclusion",styles["Heading1"]),Paragraph("The workflow includes cleaning, descriptive statistics, the required visualizations, a leakage-aware Linear Regression pipeline, test metrics, cross-validation, and held-out predictions. Findings describe this dataset only and should not be used to assess individual students.",styles["BodyText"]),Paragraph("8. Reproducibility and references",styles["Heading1"]),Paragraph("Run `python Backup.py` to regenerate charts and CSV evaluation files; run `python src/build_report.py` to regenerate this PDF. Source code, the original Mathematics CSV, and the included data dictionary are in the repository. Reference: Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T. CC BY 4.0.",styles["BodyText"])]

    def footer(canvas, document):
        canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#617181")); canvas.drawString(18*mm,10*mm,"Student Performance Analysis - UCI Mathematics Data"); canvas.drawRightString(A4[0]-18*mm,10*mm,f"Page {document.page}"); canvas.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(f"Created {PDF}")


if __name__ == "__main__":
    build()
