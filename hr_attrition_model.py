"""
HR Metrics & Predictive Analytics - Week 4
Question : Can we predict which employees will resign (attrition) from HR metrics?
Input    : hr_cleaned_data.csv  (Week 1 output)
Outputs  : hr_attrition_model.joblib, model_results.xlsx, w4_*.png, w4_results.json
Run      : python hr_attrition_model.py
"""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold,
                                     RepeatedStratifiedKFold, cross_val_score, permutation_test_score)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_fscore_support, confusion_matrix,
                             accuracy_score, average_precision_score)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
SEED = 42
BLUE, ORANGE, GREY = "#1F4E79", "#E69F00", "#5b6675"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.titleweight": "bold"})
R = {}

# ======================================================================
# 1. PROBLEM DEFINITION AND DATA PREPARATION
# ======================================================================
df = pd.read_csv("hr_cleaned_data.csv")
df["Resigned"] = (df["Employment_Status"] == "Resigned").astype(int)       # target: 1 = resigned
NUM = ["Age", "Annual_Salary_INR", "Performance_Rating", "Attendance_Percent", "Training_Hours", "Tenure_Years"]
CAT = ["Department", "Gender", "Location"]
# Dropped on purpose: IDs, names, email, phone (no predictive meaning / privacy), Employment_Status (the target itself),
# Date_of_Joining (already captured by Tenure_Years)
X, y = df[NUM + CAT], df["Resigned"]
R["n"], R["n_resigned"], R["rate"] = len(df), int(y.sum()), round(y.mean() * 100, 1)
R["features_num"], R["features_cat"] = NUM, CAT

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
R["train_n"], R["test_n"] = len(X_tr), len(X_te)
R["train_pos"], R["test_pos"] = int(y_tr.sum()), int(y_te.sum())

def prep():
    # scaling / encoding is done INSIDE the pipeline, so it is learned only from training folds (no data leakage)
    return ColumnTransformer([("num", StandardScaler(), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

# ======================================================================
# 2. MODELS AND HYPER-PARAMETER TUNING (grid search, 5-fold CV on training data, scoring = ROC-AUC)
# ======================================================================
specs = {
    "Baseline (always predicts prior)": (DummyClassifier(strategy="prior"), {}),
    "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED),
                            {"m__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                      {"m__max_depth": [2, 3, 4, 5], "m__min_samples_leaf": [5, 10, 20]}),
    "Random Forest": (RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"m__max_depth": [3, 5], "m__min_samples_leaf": [5, 10]}),
}
inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
tuned, rows_test, rows_cv, rocs, tune_info = {}, [], [], {}, []
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)       # 25 folds for a stable estimate

for name, (est, grid) in specs.items():
    pipe = Pipeline([("prep", prep()), ("m", est)])
    if grid:
        gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
        best, bp, bs = gs.best_estimator_, gs.best_params_, gs.best_score_
    else:
        best, bp, bs = pipe.fit(X_tr, y_tr), {}, 0.5
    tuned[name] = best
    tune_info.append({"Model": name, "Best parameters": str({k.replace("m__", ""): v for k, v in bp.items()}) or "-",
                      "Tuning CV AUC (train)": round(bs, 3)})
    # honest generalisation estimate: repeated stratified CV on all data using the tuned settings
    cv = cross_val_score(best, X, y, cv=outer, scoring="roc_auc", n_jobs=-1)
    rows_cv.append({"Model": name, "CV AUC mean": round(cv.mean(), 3), "CV AUC std": round(cv.std(), 3)})
    # hold-out test set
    prob = best.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int) if name != "Baseline (always predicts prior)" else np.zeros(len(y_te), int)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="binary", zero_division=0)
    rows_test.append({"Model": name, "Accuracy": round(accuracy_score(y_te, pred), 3), "Precision": round(p, 3),
                      "Recall": round(r, 3), "F1": round(f, 3), "ROC-AUC": round(roc_auc_score(y_te, prob), 3),
                      "Avg precision": round(average_precision_score(y_te, prob), 3)})
    rocs[name] = roc_curve(y_te, prob)

cvdf, testdf, tunedf = pd.DataFrame(rows_cv), pd.DataFrame(rows_test), pd.DataFrame(tune_info)
R["cv"], R["test"], R["tune"] = cvdf.to_dict("records"), testdf.to_dict("records"), tunedf.to_dict("records")

# choose the final model = highest repeated-CV AUC among the three real models
real = cvdf[cvdf.Model != "Baseline (always predicts prior)"].sort_values("CV AUC mean", ascending=False)
best_name = real.iloc[0]["Model"]
best = tuned[best_name]
R["best_name"] = best_name

# ======================================================================
# 3. EVALUATION OF THE FINAL MODEL
# ======================================================================
prob = best.predict_proba(X_te)[:, 1]
pred = (prob >= 0.5).astype(int)
cm = confusion_matrix(y_te, pred)
tn, fp, fn, tp = cm.ravel()
R["cm"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
R["majority_acc"] = round(1 - y_te.mean(), 3)

# permutation test: is the model's CV AUC better than what we would get with shuffled (meaningless) labels?
score, perm_scores, pval = permutation_test_score(best, X, y, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                                  n_permutations=100, random_state=SEED, n_jobs=-1)
R["perm"] = {"score": round(score, 3), "p": round(pval, 3), "null_mean": round(perm_scores.mean(), 3),
             "null_std": round(perm_scores.std(), 3)}

# which features matter most (permutation importance on the test set, drop in AUC)
pi = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=50, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"Feature": NUM + CAT, "Mean AUC drop": pi.importances_mean.round(4), "Std": pi.importances_std.round(4)}) \
        .sort_values("Mean AUC drop", ascending=False)
R["imp"] = imp.to_dict("records")

# interpretable view: logistic regression odds ratios (fit on all data)
lr = Pipeline([("prep", prep()), ("m", LogisticRegression(class_weight="balanced", max_iter=2000, C=1, random_state=SEED))]).fit(X, y)
names = lr.named_steps["prep"].get_feature_names_out()
odds = pd.DataFrame({"Feature": [n.split("__")[1] for n in names], "Coefficient": lr.named_steps["m"].coef_[0].round(3),
                     "Odds ratio": np.exp(lr.named_steps["m"].coef_[0]).round(3)}).sort_values("Odds ratio", ascending=False)

# ======================================================================
# 4. SANITY CHECK: does the SAME pipeline find a pattern when one really exists?
#    (synthetic data with relationships built in; only to validate the code, not real findings)
# ======================================================================
rng = np.random.default_rng(SEED)
m = 1000
syn = pd.DataFrame({
    "Age": rng.integers(22, 58, m), "Annual_Salary_INR": rng.normal(650000, 180000, m).clip(250000, 1400000),
    "Performance_Rating": rng.choice([1, 2, 3, 4, 5], m, p=[.05, .12, .38, .30, .15]),
    "Attendance_Percent": rng.normal(93, 4, m).clip(70, 100), "Training_Hours": rng.integers(0, 60, m),
    "Tenure_Years": rng.uniform(2, 15, m), "Department": rng.choice(sorted(df.Department.unique()), m),
    "Gender": rng.choice(["Male", "Female"], m), "Location": rng.choice(sorted(df.Location.unique()), m)})
z = lambda s: (s - s.mean()) / s.std()
logit = (-1.9 - 0.7 * z(syn.Performance_Rating) - 0.8 * z(syn.Attendance_Percent) - 0.5 * z(syn.Tenure_Years)
         - 0.3 * z(syn.Annual_Salary_INR) + 0.6 * (syn.Department == "Engineering"))
syn["Resigned"] = (rng.random(m) < 1 / (1 + np.exp(-logit))).astype(int)
Xs, ys = syn[NUM + CAT], syn["Resigned"]
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.25, stratify=ys, random_state=SEED)
syn_model = Pipeline([("prep", prep()), ("m", LogisticRegression(class_weight="balanced", max_iter=2000, C=1, random_state=SEED))]).fit(Xs_tr, ys_tr)
syn_prob = syn_model.predict_proba(Xs_te)[:, 1]
syn_cv = cross_val_score(syn_model, Xs, ys, cv=outer, scoring="roc_auc", n_jobs=-1)
R["syn"] = {"n": m, "rate": round(ys.mean() * 100, 1), "test_auc": round(roc_auc_score(ys_te, syn_prob), 3),
            "cv_auc": round(syn_cv.mean(), 3), "cv_std": round(syn_cv.std(), 3)}
syn_roc = roc_curve(ys_te, syn_prob)

# ======================================================================
# 5. CHARTS
# ======================================================================
# Fig 1 class balance + attrition by department
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
c = y.value_counts().sort_index()
ax[0].bar(["Active", "Resigned"], c.values, color=[BLUE, ORANGE])
for i, v in enumerate(c.values): ax[0].text(i, v + 3, f"{v} ({v / len(y) * 100:.1f}%)", ha="center")
ax[0].set_ylabel("Employees"); ax[0].set_title("Target Variable: Employment Status")
d = df.groupby("Department")["Resigned"].mean().mul(100).sort_values()
ax[1].barh(d.index, d.values, color=[ORANGE if v == d.max() else BLUE for v in d.values])
ax[1].axvline(y.mean() * 100, color=GREY, ls="--"); ax[1].set_xlabel("Resigned (%)"); ax[1].set_title("Attrition by Department")
fig.tight_layout(); fig.savefig("w4_fig1_target.png", dpi=150); plt.close()

# Fig 2 model comparison (repeated CV AUC)
fig, a = plt.subplots(figsize=(7.5, 4))
short = [n.replace(" (always predicts prior)", "") for n in cvdf.Model]
a.bar(short, cvdf["CV AUC mean"], yerr=cvdf["CV AUC std"], color=[GREY, BLUE, BLUE, BLUE], capsize=5)
a.axhline(0.5, color=ORANGE, ls="--", label="Random guessing (AUC 0.5)")
for i, (mu, sd) in enumerate(zip(cvdf["CV AUC mean"], cvdf["CV AUC std"])): a.text(i, mu + sd + .01, f"{mu:.3f}", ha="center", fontsize=9)
a.set_ylim(0.3, 0.8); a.set_ylabel("ROC-AUC (5x5 repeated CV)"); a.legend(loc="upper right", fontsize=8)
a.set_title("Model Comparison (higher is better)"); fig.tight_layout(); fig.savefig("w4_fig2_model_cv.png", dpi=150); plt.close()

# Fig 3 ROC curves on test set
fig, a = plt.subplots(figsize=(5.8, 5))
cols = {"Baseline (always predicts prior)": GREY, "Logistic Regression": BLUE, "Decision Tree": ORANGE, "Random Forest": "#009E73"}
for n_, (fpr, tpr, _) in rocs.items():
    a.plot(fpr, tpr, color=cols[n_], lw=2, label=f"{n_.split(' (')[0]} (AUC {testdf.set_index('Model').loc[n_, 'ROC-AUC']:.2f})")
a.plot([0, 1], [0, 1], ls=":", color="black", label="Random guessing")
a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate (recall)"); a.legend(fontsize=8, loc="lower right")
a.set_title(f"ROC Curves on Hold-out Test Set (n = {len(y_te)})"); fig.tight_layout(); fig.savefig("w4_fig3_roc.png", dpi=150); plt.close()

# Fig 4 confusion matrix
fig, a = plt.subplots(figsize=(5, 4.3))
a.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center", fontsize=18, color="white" if v > cm.max() / 2 else "black")
a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_xticklabels(["Predicted\nActive", "Predicted\nResigned"]); a.set_yticklabels(["Actual\nActive", "Actual\nResigned"])
a.set_title(f"Confusion Matrix: {best_name}\n(test set, threshold 0.5)", fontsize=11); fig.tight_layout(); fig.savefig("w4_fig4_confusion.png", dpi=150); plt.close()

# Fig 5 feature importance
fig, a = plt.subplots(figsize=(7, 4))
i2 = imp.iloc[::-1]
a.barh(i2["Feature"].str.replace("_", " "), i2["Mean AUC drop"], xerr=i2["Std"], color=BLUE, capsize=3)
a.axvline(0, color="black", lw=.8); a.set_xlabel("Drop in test AUC when the feature is shuffled")
a.set_title("Permutation Feature Importance"); fig.tight_layout(); fig.savefig("w4_fig5_importance.png", dpi=150); plt.close()

# Fig 6 permutation test
fig, a = plt.subplots(figsize=(6.8, 3.8))
a.hist(perm_scores, bins=18, color="#9DC3E6", edgecolor="white", label="AUC with shuffled labels (100 runs)")
a.axvline(score, color=ORANGE, lw=2.5, label=f"Real model AUC = {score:.3f} (p = {pval:.2f})")
a.set_xlabel("Cross-validated ROC-AUC"); a.set_ylabel("Count"); a.legend(fontsize=8); a.set_title("Permutation Test: Is the Model Better Than Chance?")
fig.tight_layout(); fig.savefig("w4_fig6_permtest.png", dpi=150); plt.close()

# Fig 7 sanity check
fig, a = plt.subplots(figsize=(5.8, 5))
a.plot(rocs[best_name][0], rocs[best_name][1], color=ORANGE, lw=2.5, label=f"Real HR data, {best_name} (AUC {roc_auc_score(y_te, prob):.2f})")
a.plot(syn_roc[0], syn_roc[1], color=BLUE, lw=2.5, label=f"Synthetic data with built-in patterns (AUC {R['syn']['test_auc']:.2f})")
a.plot([0, 1], [0, 1], ls=":", color="black", label="Random guessing")
a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.legend(fontsize=8, loc="lower right")
a.set_title("Pipeline Sanity Check"); fig.tight_layout(); fig.savefig("w4_fig7_sanity.png", dpi=150); plt.close()

# ======================================================================
# 6. SAVE MODEL AND RESULTS
# ======================================================================
final = Pipeline.__new__(Pipeline)
from sklearn.base import clone
final = clone(best).fit(X, y)                          # refit on all 295 employees for the saved model
joblib.dump({"model": final, "features": NUM + CAT, "name": best_name}, "hr_attrition_model.joblib")

preds = X_te.copy(); preds["Actual_Resigned"] = y_te.values; preds["Predicted_Probability"] = prob.round(3); preds["Predicted_Resigned"] = pred
with pd.ExcelWriter("model_results.xlsx", engine="openpyxl") as xw:
    tunedf.to_excel(xw, sheet_name="Tuning", index=False)
    cvdf.to_excel(xw, sheet_name="CV_Comparison", index=False)
    testdf.to_excel(xw, sheet_name="Test_Metrics", index=False)
    pd.DataFrame(cm, index=["Actual Active", "Actual Resigned"], columns=["Pred Active", "Pred Resigned"]).to_excel(xw, sheet_name="Confusion_Matrix")
    imp.to_excel(xw, sheet_name="Feature_Importance", index=False)
    odds.to_excel(xw, sheet_name="LogReg_Odds_Ratios", index=False)
    preds.to_excel(xw, sheet_name="Test_Predictions", index=False)
    pd.DataFrame([R["perm"]]).to_excel(xw, sheet_name="Permutation_Test", index=False)
    pd.DataFrame([R["syn"]]).to_excel(xw, sheet_name="Sanity_Check_Synthetic", index=False)
    for ws in xw.book.worksheets:
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(max(len(str(c.value)) if c.value is not None else 0 for c in col) + 3, 45)
R["odds"] = odds.head(4).to_dict("records") + odds.tail(4).to_dict("records")
json.dump(R, open("w4_results.json", "w"), indent=1, default=str)
print(tunedf.to_string()); print(cvdf.to_string()); print(testdf.to_string())
print("best:", best_name, R["cm"], R["perm"], R["syn"]); print(imp.to_string())
