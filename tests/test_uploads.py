import sys, os
sys.path.insert(0, os.getcwd())
from admission_dashboard_module import load_admission_data
from enquiry_dashboard_module import load_enquiry_data
from applicant_dashboard_module import load_applicant_data

print('Testing admission loader...')
# Single file tests
print('Single admission rows:', None if (df := load_admission_data(['sample dataset/admission data/2025 admissions  - primary only (1).csv'])) is None else len(df))
print('Single enquiry rows:', len(load_enquiry_data(['sample dataset/enquiry/all enquiry - Sheet1.csv'])))
print('Single applicant rows:', len(load_applicant_data(['sample dataset/applicant/tableReport.csv'])))

# Multiple files test (repeat same file twice to simulate multiple uploads)
adm_multi = load_admission_data(['sample dataset/admission data/2025 admissions  - primary only (1).csv','sample dataset/admission data/adm_25-26.csv'])
print('Multiple admission rows:', None if adm_multi is None else len(adm_multi))
enq_multi = load_enquiry_data(['sample dataset/enquiry/all enquiry - Sheet1.csv','sample dataset/enquiry/all enquiry - Sheet1.csv'])
print('Multiple enquiry rows:', len(enq_multi))
app_multi = load_applicant_data(['sample dataset/applicant/tableReport.csv','sample dataset/applicant/tableReport.csv'])
print('Multiple applicant rows:', len(app_multi))
