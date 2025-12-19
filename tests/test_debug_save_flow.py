import os, sys
sys.path.insert(0, os.getcwd())
from report_generator import generate_professional_html_report, generate_word_report, generate_ppt_report
import plotly.graph_objs as go
import debug_utils

# Clean debug dir
if os.path.exists('debug_reports'):
    for f in os.listdir('debug_reports'):
        path = os.path.join('debug_reports', f)
        try:
            os.remove(path)
        except: pass

fig = go.Figure(data=go.Bar(y=[1,2,3]))
charts = [{'title':'Test Chart','fig':fig}]
metrics={'Total':3}
insights=['i']
recs=['r']

html = generate_professional_html_report('Test', metrics, charts, insights, recs)
word_buf = generate_word_report('Test', metrics, charts, insights, recs, 'Me')
ppt_buf = generate_ppt_report('Test', metrics, charts, insights, recs, 'Me')

p1 = debug_utils.save_buffer(html, 'debug_test.html')
p2 = debug_utils.save_buffer(word_buf, 'debug_test.docx')
p3 = debug_utils.save_buffer(ppt_buf, 'debug_test.pptx')

print('Saved', p1, p2, p3)
assert os.path.exists(p1) and os.path.exists(p2) and os.path.exists(p3)
print('Debug save flow OK')
