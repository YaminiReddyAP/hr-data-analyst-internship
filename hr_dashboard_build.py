"""
HR Data Visualization & Reporting - Week 3
Builds (1) an interactive HTML dashboard, (2) static chart images for the report.
Input : hr_cleaned_data.csv (Week 1)    Run: python hr_dashboard_build.py
Needs : pandas, numpy, matplotlib, scipy ; chart.js file for the dashboard (see CHARTJS path)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BLUE, ORANGE, LBLUE, GREY = "#1F4E79", "#E69F00", "#9DC3E6", "#5b6675"   # colour-blind safe pair
CHARTJS = "node_modules/chart.js/dist/chart.umd.js"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold"})

df = pd.read_csv("hr_cleaned_data.csv", parse_dates=["Date_of_Joining"])
df["Join_Year"] = df["Date_of_Joining"].dt.year
df["Resigned"] = (df["Employment_Status"] == "Resigned").astype(int)
bands = ["Under 5 yrs", "5-8 yrs", "8-11 yrs", "11+ yrs"]
df["Tenure_Band"] = pd.cut(df["Tenure_Years"], [0, 5, 8, 11, 100], labels=bands, right=False)
N = len(df)
dept_order = sorted(df["Department"].unique())
S = {"n": N}

# ---------------- KPIs and summaries (also used in the report) ----------------
S["kpi"] = {"headcount": N, "active": int((df.Resigned == 0).sum()), "resigned": int(df.Resigned.sum()),
            "attrition": round(df.Resigned.mean() * 100, 1), "avg_salary": round(df.Annual_Salary_INR.mean()),
            "avg_rating": round(df.Performance_Rating.mean(), 2), "avg_att": round(df.Attendance_Percent.mean(), 1),
            "high_perf": round((df.Performance_Rating >= 4).mean() * 100, 1),
            "avg_tenure": round(df.Tenure_Years.mean(), 1)}
dept = df.groupby("Department").agg(Staff=("Employee_ID", "count"), Attr=("Resigned", "mean"),
        Sal=("Annual_Salary_INR", "mean"), Rate=("Performance_Rating", "mean"),
        Att=("Attendance_Percent", "mean")).round(3)
dept["Attr"] = (dept["Attr"] * 100).round(1)
S["dept"] = dept.reset_index().to_dict(orient="records")
loc = df.groupby("Location").agg(Staff=("Employee_ID", "count"), Attr=("Resigned", "mean")).round(3)
loc["Attr"] = (loc["Attr"] * 100).round(1)
S["loc"] = loc.reset_index().to_dict(orient="records")
tb = df.groupby("Tenure_Band", observed=True)["Resigned"].agg(["count", "mean"])
tb["mean"] = (tb["mean"] * 100).round(1)
S["tenure_band"] = [{"band": str(i), "staff": int(r["count"]), "attr": float(r["mean"])} for i, r in tb.iterrows()]
chi, p, dof, _ = stats.chi2_contingency(pd.crosstab(df["Tenure_Band"], df["Resigned"]))
S["chi_tenure"] = {"chi": round(chi, 2), "p": round(p, 3), "dof": int(dof)}
chi, p, dof, _ = stats.chi2_contingency(pd.crosstab(df["Location"], df["Resigned"]))
S["chi_loc"] = {"chi": round(chi, 2), "p": round(p, 3), "dof": int(dof)}
yr = df.groupby("Join_Year").size()
S["hires"] = {int(k): int(v) for k, v in yr.items()}
S["rating"] = {int(k): int(v) for k, v in df.Performance_Rating.value_counts().sort_index().items()}

# ---------------- 1. Interactive dashboard (HTML) ----------------
recs = [{"d": r.Department, "l": r.Location, "s": r.Employment_Status, "r": int(r.Performance_Rating),
         "sal": int(r.Annual_Salary_INR), "att": float(r.Attendance_Percent), "ten": float(r.Tenure_Years),
         "y": int(r.Join_Year)} for r in df.itertuples()]
html = open("dashboard_template.html", encoding="utf-8").read()
html = html.replace("__DATA__", json.dumps(recs, separators=(",", ":")))
html = html.replace("__CHARTJS__", open(CHARTJS, encoding="utf-8").read())
open("HR_Dashboard.html", "w", encoding="utf-8").write(html)

# ---------------- 2. Static chart functions ----------------
avg_attr = df.Resigned.mean() * 100
def c_headcount(a):
    s = dept["Staff"].sort_values()
    a.barh(s.index, s.values, color=BLUE)
    for y, v in enumerate(s.values): a.text(v + .8, y, v, va="center", fontsize=9)
    a.set_xlabel("Employees"); a.set_title("Headcount by Department")
def c_attr(a):
    s = dept["Attr"].sort_values()
    cols = [ORANGE if v == s.max() else BLUE for v in s.values]
    a.barh(s.index, s.values, color=cols)
    a.axvline(avg_attr, color=GREY, ls="--", lw=1.5)
    a.text(avg_attr + .3, -0.45, f"Company avg {avg_attr:.1f}%", fontsize=8, color=GREY)
    for y, v in enumerate(s.values): a.text(v + .3, y, f"{v:.1f}%", va="center", fontsize=9)
    a.set_xlabel("Employees resigned (%)"); a.set_title("Attrition Rate by Department")

def c_rating(a):
    r = df.Performance_Rating.value_counts().sort_index()
    cols = [ORANGE if i == 3 else BLUE for i in r.index]
    a.bar(r.index.astype(str), r.values, color=cols)
    for x, v in zip(r.index.astype(str), r.values): a.text(x, v + 2, f"{v} ({v / N * 100:.0f}%)", ha="center", fontsize=8)
    a.set_xlabel("Performance rating (1 = low, 5 = high)"); a.set_ylabel("Employees")
    a.set_title("Performance Rating Distribution")
def c_salary(a):
    s = (dept["Sal"] / 1e5).sort_values()
    a.barh(s.index, s.values, color=BLUE)
    a.axvline(df.Annual_Salary_INR.mean() / 1e5, color=ORANGE, ls="--", lw=1.5, label="Company avg")
    for y, v in enumerate(s.values): a.text(v + .05, y, f"{v:.2f}", va="center", fontsize=9)
    a.set_xlim(0, 9); a.set_xlabel("Average annual salary (Rs lakh)"); a.legend(fontsize=8, loc="upper right")
    a.set_title("Average Salary by Department")
def c_hires(a):
    a.plot(yr.index, yr.values, marker="o", color=BLUE, lw=2)
    a.axhline(yr.mean(), color=ORANGE, ls="--", label=f"Average {yr.mean():.1f} per year")
    a.annotate(f"Peak: {yr.max()} in {yr.idxmax()}", xy=(yr.idxmax(), yr.max()), xytext=(yr.idxmax() + 1, yr.max() - 1), fontsize=8,
               arrowprops=dict(arrowstyle="->", color=GREY))
    a.set_ylim(0, yr.max() + 6); a.set_xlabel("Year of joining"); a.set_ylabel("Employees joined")
    a.legend(fontsize=8, loc="lower left"); a.set_title("Hiring Trend by Joining Year")
def c_tenure(a):
    v = [d["attr"] for d in S["tenure_band"]]
    a.bar(bands, v, color=BLUE)
    a.axhline(avg_attr, color=ORANGE, ls="--", label=f"Company avg {avg_attr:.1f}%")
    for x, y in zip(bands, v): a.text(x, y + .4, f"{y:.1f}%", ha="center", fontsize=9)
    a.set_ylabel("Employees resigned (%)"); a.set_xlabel("Tenure band"); a.legend(fontsize=8)
    a.set_title("Attrition by Years of Service")

funcs = {"w3_fig2_headcount": c_headcount, "w3_fig3_attrition": c_attr, "w3_fig4_rating": c_rating,
         "w3_fig5_salary": c_salary, "w3_fig6_hiring": c_hires, "w3_fig7_tenure": c_tenure}
for name, f in funcs.items():
    fig, a = plt.subplots(figsize=(6.5, 3.8)); f(a); fig.tight_layout(); fig.savefig(name + ".png", dpi=150); plt.close()

# composite dashboard image (static dashboard)
fig = plt.figure(figsize=(15, 9.5)); fig.patch.set_facecolor("#f4f6f9")
fig.text(.03, .965, "HR Analytics Dashboard", fontsize=22, fontweight="bold", color=BLUE, va="top")
fig.text(.03, .925, f"Static view of all {N} employees (simulated dataset)", fontsize=11, color=GREY, va="top")
k = S["kpi"]
cards = [("Headcount", f"{k['headcount']}"), ("Attrition rate", f"{k['attrition']}%"),
         ("Avg salary", f"Rs {k['avg_salary'] / 1e5:.2f} L"), ("Avg rating", f"{k['avg_rating']} / 5"),
         ("Avg attendance", f"{k['avg_att']}%"), ("High performers", f"{k['high_perf']}%"), ("Avg tenure", f"{k['avg_tenure']} yrs")]
for i, (t, v) in enumerate(cards):
    x = .03 + i * .136
    fig.patches.append(plt.Rectangle((x, .80), .126, .085, transform=fig.transFigure, facecolor="white", edgecolor=BLUE, lw=1.5))
    fig.text(x + .063, .858, v, ha="center", fontsize=16, fontweight="bold", color=BLUE)
    fig.text(x + .063, .815, t, ha="center", fontsize=9, color=GREY)
gs = fig.add_gridspec(2, 3, left=.11, right=.98, top=.75, bottom=.07, hspace=.45, wspace=.35)
for i, f in enumerate([c_headcount, c_attr, c_rating, c_salary, c_hires, c_tenure]):
    a = fig.add_subplot(gs[i // 3, i % 3]); a.set_facecolor("white"); f(a)
fig.savefig("w3_fig1_dashboard_overview.png", dpi=130, facecolor=fig.get_facecolor()); plt.close()

json.dump(S, open("w3_summary.json", "w"), indent=1)
print(S["kpi"]); print(S["tenure_band"], S["chi_tenure"], S["chi_loc"]); print(S["loc"])
