import sys, os
sys.path.insert(0, os.getcwd())
from report_generator import generate_professional_html_report, generate_word_report, generate_ppt_report
import plotly.graph_objs as go

fig = go.Figure(data=go.Bar(y=[1,2,3]))
charts = [{'title':'Test Chart','fig':fig}]
metrics = {'Total':123}
insights = ['Insight A']
recs = ['Rec A']

html = generate_professional_html_report('Test', metrics, charts, insights, recs)
print('HTML contains image base64:', 'data:image/png;base64,' in html)

# Direct Plotly image conversion check
import plotly.io as pio
try:
    img_bytes = pio.to_image(fig, format='png', width=800, height=500)
    print('pio.to_image returned bytes length:', len(img_bytes), 'type:', type(img_bytes))
except Exception as e:
    print('pio.to_image error:', e)

# Try adding image to a docx Document directly to surface errors
from docx import Document
import io
try:
    d = Document()
    image_stream = io.BytesIO(img_bytes)
    d.add_picture(image_stream, width=6)
    print('docx add_picture succeeded')
except Exception as e:
    print('docx add_picture error:', e)

import zipfile, io
wbuf = generate_word_report('Test', metrics, charts, insights, recs, 'Me')
wb = wbuf.getvalue()
print('Word bytes', len(wb))

with io.BytesIO(wb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('word/media')]
        print('Word media files:', media)
        if media:
            with z.open(media[0]) as m:
                data = m.read(8)
                print('Word media signature:', data)

pbuf = generate_ppt_report('Test', metrics, charts, insights, recs, 'Me')
pb = pbuf.getvalue()
print('PPT bytes', len(pb))
with io.BytesIO(pb) as zf_bytes:
    with zipfile.ZipFile(zf_bytes) as z:
        media = [n for n in z.namelist() if n.startswith('ppt/media')]
        print('PPT media files:', media)
        if media:
            with z.open(media[0]) as m:
                data = m.read(8)
                print('PPT media signature:', data)

print('HTML len', len(html))
