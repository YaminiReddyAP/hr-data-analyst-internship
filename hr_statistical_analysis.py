"""
HR Statistical Analysis & Trend Identification  -  Week 2 Task
---------------------------------------------------------------
Input : hr_cleaned_data.csv  (output of Week 1)
Output: charts (PNG), hr_analysis_output.xlsx, analysis_results.json

Run:  python hr_statistical_analysis.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold"})
BLUE, LBLUE, ORANGE = "#1F4E79", "#9DC3E6", "#ED7D31"
R = {}                                   # results for the report

df = pd.read_csv("hr_cleaned_data.csv", parse_dates=["Date_of_Joining"])
df["Join_Year"] = df["Date_of_Joining"].dt.year
num = ["Age", "Annual_Salary_INR", "Performance_Rating", "Attendance_Percent",
       "Training_Hours", "Tenure_Years"]
R["n"] = len(df)

# ======================================================================
# 1. DESCRIPTIVE STATISTICS
# ======================================================================
rows = []
for c in num:
    s = df[c]
    rows.append({
        "Variable": c, "Mean": s.mean(), "Median": s.median(),
        "Mode": s.mode().iloc[0], "Std Dev": s.std(), "Variance": s.var(),
        "Min": s.min(), "Q1": s.quantile(.25), "Q3": s.quantile(.75), "Max": s.max(),
        "Range": s.max() - s.min(), "IQR": s.quantile(.75) - s.quantile(.25),
        "CV %": s.std() / s.mean() * 100, "Skewness": s.skew(), "Kurtosis": s.kurt(),
    })
desc = pd.DataFrame(rows).round(2)
R["desc"] = desc.to_dict(orient="records")

# normality (Shapiro-Wilk)
norm = []
for c in num:
    w, p = stats.shapiro(df[c])
    norm.append({"Variable": c, "Shapiro_W": round(w, 4), "p_value": round(p, 4),
                 "Normal (p>0.05)": "Yes" if p > 0.05 else "No"})
norm = pd.DataFrame(norm)
R["normality"] = norm.to_dict(orient="records")

# categorical frequencies
cat_tables = {}
for c in ["Department", "Gender", "Location", "Employment_Status", "Performance_Rating"]:
    t = df[c].value_counts().rename("Count").to_frame()
    t["Percent"] = (t["Count"] / len(df) * 100).round(1)
    cat_tables[c] = t
R["status_counts"] = cat_tables["Employment_Status"]["Count"].to_dict()
R["rating_counts"] = {int(k): int(v) for k, v in cat_tables["Performance_Rating"]["Count"].items()}

# group summaries
dept = df.groupby("Department").agg(
    Employees=("Employee_ID", "count"), Avg_Salary=("Annual_Salary_INR", "mean"),
    Median_Salary=("Annual_Salary_INR", "median"), Avg_Rating=("Performance_Rating", "mean"),
    Avg_Attendance=("Attendance_Percent", "mean"), Avg_Training=("Training_Hours", "mean"),
    Avg_Tenure=("Tenure_Years", "mean"),
    Attrition_Pct=("Employment_Status", lambda s: (s == "Resigned").mean() * 100)).round(2)
R["dept"] = dept.reset_index().to_dict(orient="records")

# ======================================================================
# 2. OUTLIER DETECTION (IQR rule and z-score)
# ======================================================================
out_rows = []
for c in num:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    lo, hi = q1 - 1.5 * i, q3 + 1.5 * i
    n_iqr = int(((df[c] < lo) | (df[c] > hi)).sum())
    n_z = int((np.abs(stats.zscore(df[c])) > 3).sum())
    out_rows.append({"Variable": c, "Lower fence": round(lo, 2), "Upper fence": round(hi, 2),
                     "Outliers (IQR)": n_iqr, "Outliers (|z|>3)": n_z})
outliers = pd.DataFrame(out_rows)
R["outliers"] = outliers.to_dict(orient="records")

# ======================================================================
# 3. VISUALISATIONS
# ======================================================================
# Fig 1 histograms
fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
for a, c in zip(ax.ravel(), num):
    a.hist(df[c], bins=15, color=BLUE, edgecolor="white")
    a.axvline(df[c].mean(), color=ORANGE, ls="--", label=f"Mean {df[c].mean():,.1f}")
    a.axvline(df[c].median(), color="green", ls=":", label=f"Median {df[c].median():,.1f}")
    a.set_title(c.replace("_", " ")); a.legend(fontsize=7)
fig.suptitle("Figure 1: Distribution of Key HR Variables", fontweight="bold")
fig.tight_layout(); fig.savefig("fig1_histograms.png", dpi=150); plt.close()

# Fig 2 salary box plot by department
order = dept.sort_values("Median_Salary").index
fig, a = plt.subplots(figsize=(9, 4.5))
a.boxplot([df[df.Department == d]["Annual_Salary_INR"] / 1e5 for d in order],
          tick_labels=order, patch_artist=True, boxprops=dict(facecolor=LBLUE),
          medianprops=dict(color=ORANGE, lw=2))
a.set_ylabel("Annual salary (Rs lakh)"); a.set_title("Figure 2: Salary Distribution by Department")
plt.xticks(rotation=20); fig.tight_layout(); fig.savefig("fig2_salary_box.png", dpi=150); plt.close()

# Fig 3 rating distribution
fig, a = plt.subplots(figsize=(6.5, 4))
rc = df["Performance_Rating"].value_counts().sort_index()
a.bar(rc.index.astype(str), rc.values, color=BLUE)
for x, v in zip(rc.index.astype(str), rc.values):
    a.text(x, v + 1, f"{v} ({v / len(df) * 100:.0f}%)", ha="center", fontsize=8)
a.set_xlabel("Performance rating"); a.set_ylabel("Employees")
a.set_title("Figure 3: Performance Rating Distribution")
fig.tight_layout(); fig.savefig("fig3_rating.png", dpi=150); plt.close()

# Fig 4 correlation heatmap (Pearson)
corr = df[num].corr(method="pearson")
fig, a = plt.subplots(figsize=(7, 5.5))
im = a.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
a.set_xticks(range(len(num))); a.set_yticks(range(len(num)))
a.set_xticklabels([n.replace("_", "\n") for n in num], fontsize=8)
a.set_yticklabels([n.replace("_", " ") for n in num], fontsize=8)
for i in range(len(num)):
    for j in range(len(num)):
        a.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, shrink=.8); a.set_title("Figure 4: Correlation Matrix (Pearson r)")
fig.tight_layout(); fig.savefig("fig4_corr.png", dpi=150); plt.close()

# Fig 5 scatter plots with trend line
pairs = [("Tenure_Years", "Annual_Salary_INR"), ("Attendance_Percent", "Performance_Rating"),
         ("Training_Hours", "Performance_Rating"), ("Age", "Annual_Salary_INR")]
fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for a, (x, y) in zip(ax.ravel(), pairs):
    a.scatter(df[x], df[y], s=14, alpha=.55, color=BLUE)
    m, b, r, p, _ = stats.linregress(df[x], df[y])
    xs = np.linspace(df[x].min(), df[x].max(), 50)
    a.plot(xs, m * xs + b, color=ORANGE, lw=2)
    a.set_xlabel(x.replace("_", " ")); a.set_ylabel(y.replace("_", " "))
    a.set_title(f"r = {r:.2f}, p = {p:.3f}", fontsize=10)
fig.suptitle("Figure 5: Relationships Between HR Metrics", fontweight="bold")
fig.tight_layout(); fig.savefig("fig5_scatter.png", dpi=150); plt.close()

# Fig 6 hiring trend + salary trend by joining year
yr = df.groupby("Join_Year").agg(Hires=("Employee_ID", "count"),
                                  Avg_Salary=("Annual_Salary_INR", "mean")).round(0)
R["yearly"] = yr.reset_index().to_dict(orient="records")
sl, ic, rv, pv, _ = stats.linregress(yr.index, yr["Hires"])
R["hire_trend"] = {"slope": round(sl, 3), "r": round(rv, 3), "p": round(pv, 4)}
fig, a = plt.subplots(figsize=(9, 4.2))
a.bar(yr.index, yr["Hires"], color=LBLUE, label="Employees joined")
a.set_ylabel("Employees joined"); a.set_xlabel("Year of joining")
b2 = a.twinx(); b2.plot(yr.index, yr["Avg_Salary"] / 1e5, color=ORANGE, marker="o", label="Avg salary")
b2.set_ylim(0, 8); b2.set_ylabel("Average salary (Rs lakh)"); b2.spines["right"].set_visible(True)
a.set_title("Figure 6: Hiring Trend and Average Salary by Joining Year")
fig.tight_layout(); fig.savefig("fig6_trend.png", dpi=150); plt.close()

# Fig 7 attrition by department
fig, a = plt.subplots(figsize=(8, 4))
d2 = dept["Attrition_Pct"].sort_values()
a.barh(d2.index, d2.values, color=BLUE)
a.axvline((df.Employment_Status == "Resigned").mean() * 100, color=ORANGE, ls="--", label="Company average")
for y, v in enumerate(d2.values):
    a.text(v + .3, y, f"{v:.1f}%", va="center", fontsize=8)
a.set_xlabel("Resigned employees (%)"); a.legend()
a.set_title("Figure 7: Attrition Rate by Department")
fig.tight_layout(); fig.savefig("fig7_attrition.png", dpi=150); plt.close()

# ======================================================================
# 4. INFERENTIAL STATISTICS
# ======================================================================
tests = []
def add(name, h0, test, stat, p, note):
    tests.append({"Test": name, "Null hypothesis (H0)": h0, "Method": test,
                  "Statistic": round(float(stat), 3), "p-value": round(float(p), 4),
                  "Result (alpha=0.05)": "Reject H0" if p < 0.05 else "Fail to reject H0",
                  "Note": note})

# 4.1 correlations with performance (Pearson + Spearman)
corr_rows = []
for c in ["Annual_Salary_INR", "Attendance_Percent", "Training_Hours", "Tenure_Years", "Age"]:
    rp, pp = stats.pearsonr(df[c], df["Performance_Rating"])
    rs, ps = stats.spearmanr(df[c], df["Performance_Rating"])
    corr_rows.append({"Variable vs Performance_Rating": c, "Pearson r": round(rp, 3), "Pearson p": round(pp, 4),
                      "Spearman rho": round(rs, 3), "Spearman p": round(ps, 4),
                      "Significant (p<0.05)": "Yes" if min(pp, ps) < .05 else "No"})
    add(f"Correlation: {c} vs Performance", "No linear relationship", "Pearson", rp, pp,
        "Spearman used as robustness check")
corr_perf = pd.DataFrame(corr_rows)
R["corr_perf"] = corr_perf.to_dict(orient="records")

# other correlations
for x, y in [("Tenure_Years", "Annual_Salary_INR"), ("Age", "Annual_Salary_INR")]:
    r, p = stats.pearsonr(df[x], df[y])
    add(f"Correlation: {x} vs {y}", "No linear relationship", "Pearson", r, p, "")

# 4.2 ANOVA: salary across departments (+ Kruskal-Wallis because salary is not perfectly normal)
groups = [g["Annual_Salary_INR"].values for _, g in df.groupby("Department")]
F, p = stats.f_oneway(*groups)
add("Salary differs by department", "Mean salary equal in all departments", "One-way ANOVA", F, p, "")
H, p2 = stats.kruskal(*groups)
add("Salary differs by department", "Median salary equal in all departments", "Kruskal-Wallis", H, p2,
    "Non-parametric check")
groups = [g["Performance_Rating"].values for _, g in df.groupby("Department")]
F, p = stats.f_oneway(*groups)
add("Rating differs by department", "Mean rating equal in all departments", "One-way ANOVA", F, p, "")

# 4.3 t-test: salary by gender (Male vs Female)
mf = df[df.Gender.isin(["Male", "Female"])]
m, f = mf[mf.Gender == "Male"]["Annual_Salary_INR"], mf[mf.Gender == "Female"]["Annual_Salary_INR"]
t, p = stats.ttest_ind(m, f, equal_var=False)
add("Salary differs by gender", "Mean salary Male = Female", "Welch t-test", t, p,
    f"Mean Male {m.mean():,.0f} vs Female {f.mean():,.0f}")
R["gender_salary"] = {"male": round(m.mean()), "female": round(f.mean()), "n_m": len(m), "n_f": len(f)}
# effect size (Cohen's d)
sp = np.sqrt(((len(m) - 1) * m.var() + (len(f) - 1) * f.var()) / (len(m) + len(f) - 2))
R["cohens_d_gender"] = round((m.mean() - f.mean()) / sp, 3)

# 4.4 t-test: attendance & rating for Resigned vs Active
for c in ["Attendance_Percent", "Performance_Rating", "Annual_Salary_INR"]:
    a_ = df[df.Employment_Status == "Active"][c]; r_ = df[df.Employment_Status == "Resigned"][c]
    t, p = stats.ttest_ind(a_, r_, equal_var=False)
    add(f"{c} differs: Active vs Resigned", "Means are equal", "Welch t-test", t, p,
        f"Active {a_.mean():,.2f} vs Resigned {r_.mean():,.2f}")

# 4.5 chi-square: attrition vs department; rating vs status
ct = pd.crosstab(df["Department"], df["Employment_Status"])
chi, p, dof, _ = stats.chi2_contingency(ct)
add("Attrition depends on department", "Resignation independent of department", "Chi-square", chi, p, f"dof={dof}")
ct2 = pd.crosstab(df["Performance_Rating"], df["Employment_Status"])
chi, p, dof, _ = stats.chi2_contingency(ct2)
add("Attrition depends on rating", "Resignation independent of rating", "Chi-square", chi, p, f"dof={dof}")

tests = pd.DataFrame(tests)
R["tests"] = tests.to_dict(orient="records")
R["n_significant"] = int((tests["p-value"] < 0.05).sum())
R["n_tests"] = len(tests)

# 95% confidence intervals for key means
ci_rows = []
for c in ["Annual_Salary_INR", "Performance_Rating", "Attendance_Percent", "Training_Hours"]:
    s = df[c]; lo, hi = stats.t.interval(.95, len(s) - 1, loc=s.mean(), scale=stats.sem(s))
    ci_rows.append({"Variable": c, "Mean": round(s.mean(), 2), "95% CI lower": round(lo, 2), "95% CI upper": round(hi, 2)})
ci = pd.DataFrame(ci_rows)
R["ci"] = ci.to_dict(orient="records")

# Fig 8 attendance by performance rating
fig, a = plt.subplots(figsize=(7, 4))
a.boxplot([df[df.Performance_Rating == r]["Attendance_Percent"] for r in sorted(df.Performance_Rating.unique())],
          tick_labels=sorted(df.Performance_Rating.unique()), patch_artist=True,
          boxprops=dict(facecolor=LBLUE), medianprops=dict(color=ORANGE, lw=2))
a.set_xlabel("Performance rating"); a.set_ylabel("Attendance %")
a.set_title("Figure 8: Attendance by Performance Rating")
fig.tight_layout(); fig.savefig("fig8_att_rating.png", dpi=150); plt.close()

# ======================================================================
# 5. EXPORT
# ======================================================================
with pd.ExcelWriter("hr_analysis_output.xlsx", engine="openpyxl") as xw:
    df.drop(columns=["Join_Year"]).to_excel(xw, sheet_name="Analysed_Data", index=False)
    desc.to_excel(xw, sheet_name="Descriptive_Stats", index=False)
    norm.to_excel(xw, sheet_name="Normality_Tests", index=False)
    outliers.to_excel(xw, sheet_name="Outliers", index=False)
    corr.round(3).to_excel(xw, sheet_name="Correlation_Matrix")
    corr_perf.to_excel(xw, sheet_name="Performance_Correlations", index=False)
    tests.to_excel(xw, sheet_name="Hypothesis_Tests", index=False)
    ci.to_excel(xw, sheet_name="Confidence_Intervals", index=False)
    dept.to_excel(xw, sheet_name="Department_Summary")
    yr.to_excel(xw, sheet_name="Yearly_Trend")
    for k, t in cat_tables.items():
        t.to_excel(xw, sheet_name=f"Freq_{k}"[:31])
    for ws in xw.book.worksheets:
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(
                max(len(str(c.value)) if c.value is not None else 0 for c in col) + 3, 45)

with open("analysis_results.json", "w") as fh:
    json.dump(R, fh, indent=2, default=str)
print(corr_perf.to_string()); print(tests[["Test", "Method", "Statistic", "p-value", "Result (alpha=0.05)"]].to_string())
print("significant:", R["n_significant"], "of", R["n_tests"])
