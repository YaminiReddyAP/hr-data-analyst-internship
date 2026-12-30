# HR Data Analyst Internship

Weekly project work for the **HR Data Analyst Internship** (Delhi, 01-Dec-2026 to 29-Dec-2026) completed by **Aekola Puchakayala Yamini**.

Over four weeks I took an HR dataset through the full analytics cycle: cleaning, statistical analysis, dashboard reporting and predictive modelling.

**Tools:** Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Chart.js, Excel

> **Note on data:** The dataset is **simulated** (315 raw employee records with deliberate quality problems), because real employee data is confidential. Findings describe this dataset only and are not claims about any real company.

---

## Progress

| Week | Task | Status |
|------|------|--------|
| 1 | Data Collection & Preparation | Completed |
| 2 | Statistical Analysis & Trend Identification | Completed |
| 3 | Data Visualization & Reporting | Completed |
| 4 | HR Metrics & Predictive Analytics | Completed |

---

## Repository Structure

```
hr-data-analyst-internship/
├── README.md
├── week1-data-collection-preparation/
│   ├── hr_data_cleaning.py
│   ├── hr_raw_data.csv
│   ├── hr_cleaned_data.csv
│   ├── hr_cleaned_data.xlsx
│   └── Week1_HR_Data_Cleaning_Report.docx
├── week2-statistical-analysis/
│   ├── hr_statistical_analysis.py
│   ├── hr_analysis_output.xlsx
│   ├── charts (fig1 to fig8 .png)
│   └── Week2_HR_Statistical_Analysis_Report.docx
├── week3-dashboard-reporting/
│   ├── HR_Dashboard.html
│   ├── hr_dashboard_build.py
│   ├── dashboard_template.html
│   ├── images (dashboard and chart .png)
│   └── Week3_HR_Dashboard_Report.docx
└── week4-predictive-analytics/
    ├── hr_attrition_model.py
    ├── hr_attrition_model.joblib
    ├── predict_attrition.py
    ├── model_results.xlsx
    ├── charts (w4_fig1 to w4_fig7 .png)
    └── Week4_HR_Predictive_Analytics_Report.docx
```

---

## Week 1: Data Collection & Preparation

Simulated a realistic HR dataset and cleaned it with Python.

- Created 315 employee records with 14 columns and common data problems: duplicates, mixed date formats, salaries stored as text ("Rs. 650,000"), inconsistent department and gender labels, impossible values and missing data.
- Removed 15 duplicates, standardised categories, fixed data types, treated invalid values and imputed missing values (department medians).
- Result: **295 clean records, 0 missing values, 10/10 validation checks passed.**

## Week 2: Statistical Analysis & Trend Identification

Descriptive and inferential statistics on the cleaned data.

- Mean, median, mode, spread, skewness, normality tests and outlier detection.
- Correlation (Pearson and Spearman), ANOVA, Kruskal-Wallis, Welch t-tests, chi-square tests and confidence intervals.
- **16 hypothesis tests, none significant:** no link between performance and salary, attendance, training, tenure or age, and no gender or department pay gap.
- Descriptive signal: highest attrition in Engineering (24.3% vs 14.9% overall).

## Week 3: Data Visualization & Reporting

Built an **interactive HR dashboard** and an explanatory report.

- 7 KPI cards and 6 charts (headcount, attrition, ratings, salary, hiring trend, tenure).
- Filters for department, location and status.
- Colour-blind safe design with labels, reference lines and annotations.
- To view it: **download `HR_Dashboard.html` and open it in a browser** (it works offline).

## Week 4: HR Metrics & Predictive Analytics

Predicted employee attrition with machine learning.

- Compared a baseline, logistic regression, decision tree and random forest using stratified train/test split, grid-search tuning and 5x5 repeated cross-validation.
- Evaluated with ROC curves, confusion matrix, precision, recall, F1 and permutation importance.
- **Result:** best cross-validated ROC-AUC = 0.543 (permutation test p = 0.39), meaning no better than chance on this dataset, as expected from Week 2.
- Sanity check on synthetic data with built-in patterns reached AUC 0.74, confirming the pipeline works when real signal exists.
- Recommendation: do not deploy; collect richer data (exit dates, engagement scores, promotion history).

---

## How to Run

```bash
pip install pandas numpy scipy scikit-learn matplotlib openpyxl joblib

# Week 1
cd week1-data-collection-preparation
python hr_data_cleaning.py

# Week 2 (needs hr_cleaned_data.csv in the same folder)
cd ../week2-statistical-analysis
python hr_statistical_analysis.py

# Week 3 (needs hr_cleaned_data.csv and Chart.js: npm install chart.js@4.4.1)
cd ../week3-dashboard-reporting
python hr_dashboard_build.py

# Week 4 (needs hr_cleaned_data.csv)
cd ../week4-predictive-analytics
python hr_attrition_model.py
python predict_attrition.py hr_cleaned_data.csv
```

Each week's `.docx` report explains the methods, decisions, results and limitations in detail.

---

## Author

**Aekola Puchakayala Yamini**
B.Tech Computer Science and Engineering (2026) | Aspiring Data Analyst
GitHub: [YaminiReddyAP](https://github.com/YaminiReddyAP)
