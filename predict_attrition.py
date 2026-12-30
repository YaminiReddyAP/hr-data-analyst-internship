"""
Score employees with the saved attrition model.
Usage:  python predict_attrition.py new_employees.csv
The CSV needs these columns: Age, Annual_Salary_INR, Performance_Rating, Attendance_Percent,
Training_Hours, Tenure_Years, Department, Gender, Location
Output: attrition_predictions.csv with a risk probability (0-1) for each employee.

NOTE: on the simulated Week 1 data the model is NOT better than chance (see Week 4 report),
so this script is a demonstration of how a trained model would be used, not a decision tool.
"""
import sys
import joblib
import pandas as pd

bundle = joblib.load("hr_attrition_model.joblib")
model, features = bundle["model"], bundle["features"]

data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "hr_cleaned_data.csv")
missing = [c for c in features if c not in data.columns]
if missing:
    sys.exit(f"Missing columns: {missing}")

data["Attrition_Risk"] = model.predict_proba(data[features])[:, 1].round(3)
data["Risk_Flag"] = pd.cut(data["Attrition_Risk"], [0, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"], include_lowest=True)
data.to_csv("attrition_predictions.csv", index=False)
print(data["Risk_Flag"].value_counts())
print("Saved attrition_predictions.csv using model:", bundle["name"])
