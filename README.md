# hr-data-analyst-internship
HR Data Analyst Internship (Dec 2026) - weekly tasks on HR data cleaning, analysis and reporting using Python, pandas and Excel
# HR Data Cleaning (Week 1) - HR Data Analyst Internship

Simulates a messy HR dataset (315 records) and cleans it with Python/pandas.

## Files
- hr_data_cleaning.py - script: simulate, clean, validate, export
- hr_raw_data.csv - raw data with deliberate errors
- hr_cleaned_data.csv / .xlsx - cleaned dataset (295 records)
- Week1_HR_Data_Cleaning_Report.docx - methodology report

## Steps performed
Removed duplicates, standardised departments/gender, fixed dates and
numeric types, handled invalid values, imputed missing values, validated
with 10 automated checks.

## Run
pip install pandas numpy openpyxl
python hr_data_cleaning.py
