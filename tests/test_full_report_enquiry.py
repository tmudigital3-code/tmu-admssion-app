import sys, os
sys.path.insert(0, os.getcwd())
from enquiry_dashboard_module import load_enquiry_data
from report_generator import generate_professional_html_report, generate_word_report, generate_ppt_report
import plotly.express as px
import zipfile, io

# Load sample enquiry data
df = load_enquiry_data(['sample dataset/enquiry/all enquiry - Sheet1.csv'])
print('Loaded rows', None if df is None else len(df))

# Prepare metrics
metrics = {
    "Total Enquiries": f"{len(df):,}"
}

# Prepare charts
charts_data = []
if 'Enquiry Type' in df.columns:
    top = df['Enquiry Type'].value_counts().head(10)
    fig = px.bar(x=top.index, y=top.values, title='Top Enquiry Types')
    charts_data.append({'title':'Top Enquiry Types','fig':fig})

html = generate_professional_html_report('Enquiry', metrics, charts_data, ['insight'], ['rec'])
print('HTML contains images:', 'data:image/png;base64,' in html)

wbuf = generate_word_report('Enquiry', metrics, charts_data, ['insight'], ['rec'], 'Me')
wb = wbuf.getvalue()
with io.BytesIO(wb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('word/media')]
        print('Word media files:', media)

pbuf = generate_ppt_report('Enquiry', metrics, charts_data, ['insight'], ['rec'], 'Me')
pb = pbuf.getvalue()
with io.BytesIO(pb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('ppt/media')]
        print('PPT media files:', media)
