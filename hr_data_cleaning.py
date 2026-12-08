"""
HR Data Collection & Preparation  -  Week 1 Task
-------------------------------------------------
Step 1: Simulate a realistic (messy) HR dataset  -> hr_raw_data.csv
Step 2: Clean the dataset (missing values, duplicates, data types, formats)
Step 3: Validate the cleaned data (statistics + consistency checks)
Step 4: Export cleaned data -> hr_cleaned_data.csv / hr_cleaned_data.xlsx

Run:  python hr_data_cleaning.py
"""
import json
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed => reproducible results
N = 300
log = {}                                  # collects numbers for the report

# ----------------------------------------------------------------------
# STEP 1 : SIMULATE A REALISTIC HR DATASET (with deliberate errors)
# ----------------------------------------------------------------------
first = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Karthik", "Divya",
         "Rohit", "Meena", "Suresh", "Lakshmi", "Arjun", "Pooja", "Manoj", "Kavya",
         "Harish", "Swathi", "Naveen", "Ritu"]
last = ["Sharma", "Reddy", "Kumar", "Patel", "Singh", "Rao", "Nair", "Gupta",
        "Verma", "Iyer", "Naidu", "Joshi"]
dept_true = ["Human Resources", "Engineering", "Sales", "Finance", "Marketing", "Operations"]
city_true = ["Delhi", "Hyderabad", "Bengaluru", "Mumbai", "Chennai", "Kurnool"]

emp_id = [f"EMP{1000 + i}" for i in range(N)]
names = [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(N)]
dept = rng.choice(dept_true, N)
city = rng.choice(city_true, N)
gender = rng.choice(["Male", "Female"], N)
age = rng.integers(22, 58, N)
join_dates = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 4700, N), unit="D")
salary = (rng.normal(650000, 180000, N).clip(250000, 1400000) // 1000 * 1000).astype(int)
rating = np.round(rng.choice([1, 2, 3, 4, 5], N, p=[.05, .12, .38, .30, .15]), 0)
attendance = np.round(rng.normal(93, 4, N).clip(70, 100), 1)
training_hrs = rng.integers(0, 60, N)
status = rng.choice(["Active", "Resigned"], N, p=[.85, .15])

df = pd.DataFrame({
    "Employee_ID": emp_id, "Employee_Name": names, "Department": dept, "Gender": gender,
    "Age": age, "Date_of_Joining": join_dates, "Location": city,
    "Annual_Salary_INR": salary, "Performance_Rating": rating,
    "Attendance_Percent": attendance, "Training_Hours": training_hrs,
    "Employment_Status": status,
})
df["Email"] = (df["Employee_Name"].str.lower().str.replace(" ", ".") + "@company.com")
df["Phone"] = ["9" + str(rng.integers(100000000, 999999999)) for _ in range(N)]

# ---- inject realistic data-quality problems --------------------------
raw = df.copy()
raw["Date_of_Joining"] = raw["Date_of_Joining"].dt.strftime("%Y-%m-%d")
raw["Annual_Salary_INR"] = raw["Annual_Salary_INR"].astype(object)
raw["Age"] = raw["Age"].astype(object)

def pick(k):
    return rng.choice(N, k, replace=False)

# 1. inconsistent department spellings / case / spaces
for i in pick(45):
    raw.loc[i, "Department"] = rng.choice(
        [raw.loc[i, "Department"].upper(), raw.loc[i, "Department"].lower(),
         " " + raw.loc[i, "Department"] + " "])
for i in pick(12):
    raw.loc[i, "Department"] = rng.choice(["HR", "Hr", "Engg", "Eng", "Mktg"])
# 2. inconsistent gender coding
for i in pick(40):
    raw.loc[i, "Gender"] = rng.choice(["M", "F", "male", "female", "MALE", "FEMALE"])
# 3. mixed date formats
for i in pick(60):
    d = join_dates[i]
    raw.loc[i, "Date_of_Joining"] = rng.choice([d.strftime("%d/%m/%Y"), d.strftime("%d-%b-%Y"),
                                                d.strftime("%m-%d-%Y") if d.day > 12 else d.strftime("%d.%m.%Y")])
# 4. salary stored as text with symbols
for i in pick(50):
    raw.loc[i, "Annual_Salary_INR"] = rng.choice([f"Rs. {salary[i]:,}", f"₹{salary[i]:,}", f"{salary[i]:,}"])
# 5. age stored as text / impossible values
for i in pick(15):
    raw.loc[i, "Age"] = f"{age[i]} yrs"
for i in pick(5):
    raw.loc[i, "Age"] = rng.choice([-1, 0, 150, 999])
# 6. out-of-range performance rating
for i in pick(6):
    raw.loc[i, "Performance_Rating"] = rng.choice([0, 7, 10, -2])
# 7. attendance above 100 / negative salary outliers
for i in pick(4):
    raw.loc[i, "Attendance_Percent"] = rng.choice([105, 120, 250])
for i in pick(3):
    raw.loc[i, "Annual_Salary_INR"] = -abs(salary[i])
for i in pick(2):
    raw.loc[i, "Annual_Salary_INR"] = salary[i] * 100       # extra zeros
# 8. missing values
for col, k in [("Age", 14), ("Annual_Salary_INR", 18), ("Performance_Rating", 22),
               ("Attendance_Percent", 16), ("Location", 10), ("Gender", 6),
               ("Email", 12), ("Phone", 9), ("Training_Hours", 11), ("Date_of_Joining", 5)]:
    raw.loc[pick(k), col] = np.nan
# 9. whitespace / casing in names & email
for i in pick(30):
    raw.loc[i, "Employee_Name"] = "  " + raw.loc[i, "Employee_Name"].upper() + " "
for i in pick(20):
    raw.loc[i, "Email"] = str(raw.loc[i, "Email"]).upper() if pd.notna(raw.loc[i, "Email"]) else np.nan
# 10. phone number formats
for i in pick(40):
    if pd.notna(raw.loc[i, "Phone"]):
        p = raw.loc[i, "Phone"]
        raw.loc[i, "Phone"] = rng.choice([f"+91 {p}", f"+91-{p[:5]}-{p[5:]}", f"{p[:5]} {p[5:]}"])
# 11. exact duplicate rows + duplicate IDs with different casing
dups = raw.sample(15, random_state=1)
raw = pd.concat([raw, dups], ignore_index=True)
raw = raw.sample(frac=1, random_state=7).reset_index(drop=True)

raw.to_csv("hr_raw_data.csv", index=False)

# ----------------------------------------------------------------------
# STEP 2 : DATA CLEANING
# ----------------------------------------------------------------------
df = pd.read_csv("hr_raw_data.csv", dtype=str)       # read everything as text first
log["raw_rows"], log["raw_cols"] = df.shape
log["missing_before"] = df.isna().sum().to_dict()

# 2.1 Remove exact duplicates --------------------------------------------
log["duplicates_removed"] = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

# 2.2 Trim whitespace + standardise text ----------------------------------
for c in df.columns:
    df[c] = df[c].str.strip()
df["Employee_Name"] = df["Employee_Name"].str.title()
df["Email"] = df["Email"].str.lower()

# 2.3 Standardise categorical values --------------------------------------
dept_map = {"hr": "Human Resources", "human resources": "Human Resources",
            "engg": "Engineering", "eng": "Engineering", "engineering": "Engineering",
            "mktg": "Marketing", "marketing": "Marketing", "sales": "Sales",
            "finance": "Finance", "operations": "Operations"}
log["dept_unique_before"] = int(df["Department"].nunique())
df["Department"] = df["Department"].str.lower().map(dept_map)
log["dept_unique_after"] = int(df["Department"].nunique())

gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}
log["gender_unique_before"] = int(df["Gender"].nunique())
df["Gender"] = df["Gender"].str.lower().map(gender_map)
log["gender_unique_after"] = int(df["Gender"].nunique())

# 2.4 Correct data types --------------------------------------------------
# dates: try several formats, count how many parsed
def parse_date(s):
    if pd.isna(s):
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%m-%d-%Y", "%d.%m.%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return pd.NaT
df["Date_of_Joining"] = df["Date_of_Joining"].apply(parse_date)

df["Annual_Salary_INR"] = pd.to_numeric(
    df["Annual_Salary_INR"].str.replace(r"[^\d\-]", "", regex=True), errors="coerce")
df["Age"] = pd.to_numeric(df["Age"].str.extract(r"(-?\d+)")[0], errors="coerce")
for c in ["Performance_Rating", "Attendance_Percent", "Training_Hours"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 2.5 Standardise phone numbers (keep last 10 digits) ----------------------
df["Phone"] = df["Phone"].str.replace(r"\D", "", regex=True).str[-10:]

# 2.6 Handle incorrect / impossible values  -> convert to NaN, then impute --
bad = {}
bad["Age outside 18-65"] = int(((df["Age"] < 18) | (df["Age"] > 65)).sum())
df.loc[(df["Age"] < 18) | (df["Age"] > 65), "Age"] = np.nan
bad["Rating outside 1-5"] = int(((df["Performance_Rating"] < 1) | (df["Performance_Rating"] > 5)).sum())
df.loc[(df["Performance_Rating"] < 1) | (df["Performance_Rating"] > 5), "Performance_Rating"] = np.nan
bad["Attendance outside 0-100"] = int(((df["Attendance_Percent"] < 0) | (df["Attendance_Percent"] > 100)).sum())
df.loc[(df["Attendance_Percent"] < 0) | (df["Attendance_Percent"] > 100), "Attendance_Percent"] = np.nan
bad["Negative salary"] = int((df["Annual_Salary_INR"] < 0).sum())
df.loc[df["Annual_Salary_INR"] < 0, "Annual_Salary_INR"] = np.nan
bad["Salary > Rs 5,000,000 (extra zeros)"] = int((df["Annual_Salary_INR"] > 5_000_000).sum())
df.loc[df["Annual_Salary_INR"] > 5_000_000, "Annual_Salary_INR"] = np.nan
log["invalid_values"] = bad

# 2.7 Handle missing values ------------------------------------------------
log["missing_after_typing"] = df.isna().sum().to_dict()
# rows with no Employee_ID or no joining date cannot be fixed -> drop
before = len(df)
df = df.dropna(subset=["Employee_ID", "Date_of_Joining"]).reset_index(drop=True)
log["rows_dropped_critical_missing"] = before - len(df)

# numeric columns: median within department (robust to outliers)
for c in ["Age", "Annual_Salary_INR", "Performance_Rating", "Attendance_Percent", "Training_Hours"]:
    df[c] = df[c].fillna(df.groupby("Department")[c].transform("median"))
    df[c] = df[c].fillna(df[c].median())
df["Age"] = df["Age"].round().astype(int)
df["Annual_Salary_INR"] = df["Annual_Salary_INR"].round().astype(int)
df["Performance_Rating"] = df["Performance_Rating"].round().astype(int)
df["Training_Hours"] = df["Training_Hours"].round().astype(int)
df["Attendance_Percent"] = df["Attendance_Percent"].round(1)

# categorical columns: mode / label
df["Gender"] = df["Gender"].fillna("Not Specified")
df["Location"] = df["Location"].fillna("Unknown")
# email can be rebuilt from the name
rebuilt = df["Employee_Name"].str.lower().str.replace(" ", ".") + "@company.com"
df["Email"] = df["Email"].fillna(rebuilt)
df["Phone"] = df["Phone"].fillna("Not Available")

# 2.8 Remove duplicate Employee IDs after cleaning -------------------------
log["dup_ids_after"] = int(df["Employee_ID"].duplicated().sum())
df = df.drop_duplicates(subset="Employee_ID").reset_index(drop=True)

# 2.9 Feature engineering (useful for later weeks) -------------------------
today = pd.Timestamp("2026-12-08")
df["Tenure_Years"] = ((today - df["Date_of_Joining"]).dt.days / 365.25).round(1)
df["Date_of_Joining"] = df["Date_of_Joining"].dt.strftime("%Y-%m-%d")
df = df.sort_values("Employee_ID").reset_index(drop=True)

# ----------------------------------------------------------------------
# STEP 3 : VALIDATION
# ----------------------------------------------------------------------
checks = {
    "No missing values": bool(df.isna().sum().sum() == 0),
    "No duplicate Employee_ID": bool(not df["Employee_ID"].duplicated().any()),
    "Age between 18 and 65": bool(df["Age"].between(18, 65).all()),
    "Rating between 1 and 5": bool(df["Performance_Rating"].between(1, 5).all()),
    "Attendance between 0 and 100": bool(df["Attendance_Percent"].between(0, 100).all()),
    "Salary > 0": bool((df["Annual_Salary_INR"] > 0).all()),
    "Only 6 valid departments": bool(df["Department"].nunique() == 6),
    "Gender in Male/Female/Not Specified": bool(df["Gender"].isin(["Male", "Female", "Not Specified"]).all()),
    "Tenure not negative": bool((df["Tenure_Years"] >= 0).all()),
    "Phone is 10 digits or 'Not Available'": bool(df["Phone"].str.fullmatch(r"\d{10}|Not Available").all()),
}
log["validation_checks"] = checks
log["clean_rows"], log["clean_cols"] = df.shape
log["missing_after"] = int(df.isna().sum().sum())
desc = df[["Age", "Annual_Salary_INR", "Performance_Rating", "Attendance_Percent",
           "Training_Hours", "Tenure_Years"]].describe().round(2)
log["describe"] = desc.reset_index().to_dict(orient="records")
log["dept_counts"] = df["Department"].value_counts().to_dict()
log["avg_salary_by_dept"] = df.groupby("Department")["Annual_Salary_INR"].mean().round(0).astype(int).to_dict()
log["avg_rating_by_dept"] = df.groupby("Department")["Performance_Rating"].mean().round(2).to_dict()
log["gender_counts"] = df["Gender"].value_counts().to_dict()
log["dtypes"] = {k: str(v) for k, v in df.dtypes.items()}

# ----------------------------------------------------------------------
# STEP 4 : EXPORT
# ----------------------------------------------------------------------
df.to_csv("hr_cleaned_data.csv", index=False)
with pd.ExcelWriter("hr_cleaned_data.xlsx") as xw:
    df.to_excel(xw, sheet_name="Cleaned_Data", index=False)
    desc.to_excel(xw, sheet_name="Summary_Statistics")
    pd.DataFrame({"Validation Check": list(checks), "Passed": list(checks.values())}).to_excel(
        xw, sheet_name="Validation", index=False)

with open("cleaning_log.json", "w") as f:
    json.dump(log, f, indent=2, default=str)

print("Raw shape  :", log["raw_rows"], "x", log["raw_cols"])
print("Clean shape:", log["clean_rows"], "x", log["clean_cols"])
print("Checks     :", checks)
