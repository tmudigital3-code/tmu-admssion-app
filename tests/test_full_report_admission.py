import sys, os
sys.path.insert(0, os.getcwd())
from admission_dashboard_module import load_admission_data
from report_generator import generate_professional_html_report, generate_word_report, generate_ppt_report
import plotly.express as px
import zipfile, io

# Load sample admission data
df = load_admission_data(['sample dataset/admission data/2025 admissions  - primary only (1).csv'])
print('Loaded rows', None if df is None else len(df))

# Prepare metrics
metrics = {
    "Total Admissions": f"{len(df):,}",
    "Avg. Family Income": f"{df['Family Annual Income'].mean():.0f}" if 'Family Annual Income' in df.columns else 'N/A'
}

# Prepare charts similar to UI
charts_data = []
if 'Date of Admission' in df.columns:
    temp_df = df.copy()
    temp_df['Admission_Month'] = temp_df['Date of Admission'].dt.to_period('M').astype(str)
    monthly_counts = temp_df['Admission_Month'].value_counts().sort_index()
    fig1 = px.line(x=monthly_counts.index, y=monthly_counts.values, title='Monthly Admission Trends', markers=True)
    charts_data.append({'title':'Monthly Admission Trends','fig':fig1})

if 'erp20may_State' in df.columns:
    state_counts = df['erp20may_State'].value_counts().head(10)
    fig2 = px.bar(x=state_counts.index, y=state_counts.values, title='Top 10 States')
    charts_data.append({'title':'Top 10 States','fig':fig2})

# Generate reports
html = generate_professional_html_report('Admission', metrics, charts_data, ['insight'], ['rec'])
print('HTML contains images:', 'data:image/png;base64,' in html)

wbuf = generate_word_report('Admission', metrics, charts_data, ['insight'], ['rec'], 'Me')
wb = wbuf.getvalue()
with io.BytesIO(wb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('word/media')]
        print('Word media files:', media)

pbuf = generate_ppt_report('Admission', metrics, charts_data, ['insight'], ['rec'], 'Me')
pb = pbuf.getvalue()
with io.BytesIO(pb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('ppt/media')]
        print('PPT media files:', media)
