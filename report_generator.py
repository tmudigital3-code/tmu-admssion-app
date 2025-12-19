"""
Professional Multi-Format Report Generator
Generates reports in HTML, PDF, Word, and PPT formats with all charts
"""

import base64
from datetime import datetime
import plotly.io as pio
import io
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches as PptInches, Pt as PptPt
from pptx.dml.color import RGBColor as PptRGBColor

def generate_professional_html_report(dashboard_name, metrics, charts_data, insights, recommendations, recipient_name="Jessica Johnson"):
    """
    Generate a professional HTML report with modern design
    """
    
    # Convert Plotly charts to base64 images
    chart_images = []
    
    for chart in charts_data:
        try:
            # OPTIMIZATION: Check if image bytes already exist, otherwise generate and cache them
            if 'img_bytes' not in chart:
                 chart['img_bytes'] = pio.to_image(chart['fig'], format='png', width=800, height=500)
            
            img_bytes = chart['img_bytes']
            img_base64 = base64.b64encode(img_bytes).decode()
            
            chart_images.append({
                'title': chart['title'],
                'image': f"data:image/png;base64,{img_base64}"
            })
        except Exception as e:
            # print(f"Error converting chart: {e}") 
            pass
    
    # Generate HTML
    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{dashboard_name} Analytics Report - TMU</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 40px 20px;
            color: #1e293b;
            line-height: 1.6;
        }}
        
        .report-container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        
        /* Header Section */
        .report-header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 60px 50px;
            position: relative;
            overflow: hidden;
        }}
        
        .report-header::before {{
            content: '';
            position: absolute;
            top: -50%;
            right: -10%;
            width: 500px;
            height: 500px;
            background: rgba(255,255,255,0.1);
            border-radius: 50%;
        }}
        
        .header-content {{
            position: relative;
            z-index: 1;
        }}
        
        .report-title {{
            font-size: 48px;
            font-weight: 800;
            margin-bottom: 10px;
            letter-spacing: -1px;
        }}
        
        .report-subtitle {{
            font-size: 20px;
            opacity: 0.9;
            font-weight: 300;
        }}
        
        .report-meta {{
            margin-top: 30px;
            display: flex;
            gap: 30px;
            flex-wrap: wrap;
        }}
        
        .meta-item {{
            display: flex;
            align-items: center;
            gap: 10px;
            background: rgba(255,255,255,0.2);
            padding: 10px 20px;
            border-radius: 50px;
            font-size: 14px;
        }}
        
        /* Metrics Grid */
        .metrics-section {{
            padding: 50px;
            background: #f8fafc;
        }}
        
        .section-title {{
            font-size: 32px;
            font-weight: 700;
            margin-bottom: 30px;
            color: #1e293b;
            display: flex;
            align-items: center;
            gap: 15px;
        }}
        
        .section-title::before {{
            content: '';
            width: 5px;
            height: 40px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 25px;
            margin-bottom: 40px;
        }}
        
        .metric-card {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
            border-left: 5px solid #667eea;
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }}
        
        .metric-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        }}
        
        .metric-label {{
            font-size: 14px;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
            margin-bottom: 10px;
        }}
        
        .metric-value {{
            font-size: 36px;
            font-weight: 800;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        /* Charts Section */
        .charts-section {{
            padding: 50px;
        }}
        
        .chart-container {{
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
            margin-bottom: 30px;
            page-break-inside: avoid;
        }}
        
        .chart-title {{
            font-size: 20px;
            font-weight: 700;
            color: #1e293b;
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 2px solid #e2e8f0;
        }}
        
        .chart-image {{
            width: 100%;
            height: auto;
            border-radius: 10px;
        }}
        
        /* Insights Section */
        .insights-section {{
            padding: 50px;
            background: #f8fafc;
        }}
        
        .insight-card {{
            background: white;
            padding: 25px;
            border-radius: 15px;
            margin-bottom: 20px;
            border-left: 5px solid #10b981;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        }}
        
        .insight-icon {{
            display: inline-block;
            width: 40px;
            height: 40px;
            background: linear-gradient(135deg, #10b981 0%, #059669 100%);
            border-radius: 50%;
            text-align: center;
            line-height: 40px;
            color: white;
            font-size: 20px;
            margin-right: 15px;
            float: left;
        }}
        
        .insight-text {{
            font-size: 16px;
            color: #334155;
            line-height: 1.8;
        }}
        
        /* Recommendations Section */
        .recommendations-section {{
            padding: 50px;
        }}
        
        .recommendation-card {{
            background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
            padding: 25px;
            border-radius: 15px;
            margin-bottom: 20px;
            border-left: 5px solid #f59e0b;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        }}
        
        .recommendation-number {{
            display: inline-block;
            width: 35px;
            height: 35px;
            background: #f59e0b;
            border-radius: 50%;
            text-align: center;
            line-height: 35px;
            color: white;
            font-weight: 700;
            margin-right: 15px;
            float: left;
        }}
        
        .recommendation-text {{
            font-size: 16px;
            color: #78350f;
            line-height: 1.8;
            font-weight: 500;
        }}
        
        /* Footer */
        .report-footer {{
            background: #1e293b;
            color: white;
            padding: 40px 50px;
            text-align: center;
        }}
        
        .footer-logo {{
            font-size: 24px;
            font-weight: 800;
            margin-bottom: 10px;
        }}
        
        .footer-text {{
            font-size: 14px;
            opacity: 0.7;
        }}
        
        /* Print Styles */
        @media print {{
            body {{
                background: white;
                padding: 0;
            }}
            
            .report-container {{
                box-shadow: none;
            }}
            
            .metric-card, .chart-container, .insight-card, .recommendation-card {{
                page-break-inside: avoid;
            }}
            
            .download-section {{
                display: none;
            }}
        }}
        
        /* Download Buttons */
        .download-section {{
            padding: 30px 50px;
            background: #f8fafc;
            border-top: 2px solid #e2e8f0;
            text-align: center;
        }}
        
        .download-msg {{
            margin-bottom: 15px;
            color: #64748b;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="report-container">
        <!-- Header -->
        <div class="report-header">
            <div class="header-content">
                <div class="report-title">📊 {dashboard_name} Analytics Report</div>
                <div class="report-subtitle">TMU 360° Decision Intelligence Platform</div>
                <div class="report-meta">
                    <div class="meta-item">
                        <span>📅</span>
                        <span>Generated: {datetime.now().strftime('%B %d, %Y')}</span>
                    </div>
                    <div class="meta-item">
                        <span>👤</span>
                        <span>Prepared For: <strong>{recipient_name}</strong></span>
                    </div>
                    <div class="meta-item">
                        <span>🏢</span>
                        <span>Teerthanker Mahaveer University</span>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Key Metrics -->
        <div class="metrics-section">
            <h2 class="section-title">Key Performance Indicators</h2>
            <div class="metrics-grid">
    """
    
    # Add metrics
    for key, value in metrics.items():
        html += f"""
                <div class="metric-card">
                    <div class="metric-label">{key}</div>
                    <div class="metric-value">{value}</div>
                </div>
        """
    
    html += """
            </div>
        </div>
        
        <!-- Charts -->
        <div class="charts-section">
            <h2 class="section-title">Data Visualizations</h2>
    """
    
    # Add charts
    for chart in chart_images:
        html += f"""
            <div class="chart-container">
                <div class="chart-title">{chart['title']}</div>
                <img src="{chart['image']}" alt="{chart['title']}" class="chart-image">
            </div>
        """
    
    html += """
        </div>
        
        <!-- Insights -->
        <div class="insights-section">
            <h2 class="section-title">AI-Powered Insights</h2>
    """
    
    # Add insights
    for i, insight in enumerate(insights, 1):
        html += f"""
            <div class="insight-card">
                <div class="insight-icon">💡</div>
                <div class="insight-text">{insight}</div>
            </div>
        """
    
    html += """
        </div>
        
        <!-- Recommendations -->
        <div class="recommendations-section">
            <h2 class="section-title">Strategic Recommendations</h2>
    """
    
    # Add recommendations
    for i, rec in enumerate(recommendations, 1):
        html += f"""
            <div class="recommendation-card">
                <div class="recommendation-number">{i}</div>
                <div class="recommendation-text">{rec}</div>
            </div>
        """
    
    html += f"""
        </div>
        
        <!-- Footer -->
        <div class="report-footer">
            <div class="footer-logo">TMU 360° Analytics Hub</div>
            <div class="footer-text">
                Powered by Advanced AI & Machine Learning | © {datetime.now().year} Teerthanker Mahaveer University
            </div>
            <div class="footer-text" style="margin-top: 10px;">
                Confidential Report Prepared for {recipient_name}
            </div>
        </div>
    </div>
</body>
</html>
    """
    
    return html

def generate_word_report(dashboard_name, metrics, charts_data, insights, recommendations, recipient_name):
    """Generates a Word document report"""
    doc = Document()
    
    # Title
    doc.add_heading(f'{dashboard_name} Analytics Report', 0)
    
    # Meta Info
    p = doc.add_paragraph()
    p.add_run(f'Generated on: {datetime.now().strftime("%B %d, %Y")}\n').bold = True
    p.add_run(f'Prepared For: {recipient_name}\n').bold = True
    p.add_run('TMU 360° Decision Intelligence Platform')
    
    # Metrics
    doc.add_heading('Key Performance Indicators', level=1)
    table = doc.add_table(rows=len(metrics)+1, cols=2)
    table.style = 'Light Grid Accent 1'
    
    # Header
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Metric'
    hdr_cells[1].text = 'Value'
    
    # Rows
    for i, (key, value) in enumerate(metrics.items()):
        row_cells = table.rows[i+1].cells
        row_cells[0].text = str(key)
        row_cells[1].text = str(value)
        
    # Charts
    if charts_data:
        doc.add_heading('Data Visualizations', level=1)
        for chart in charts_data:
            doc.add_heading(chart['title'], level=2)
            try:
                if 'img_bytes' in chart:
                    img_bytes = chart['img_bytes']
                else:
                    img_bytes = pio.to_image(chart['fig'], format='png', width=800, height=500)
                    
                image_stream = io.BytesIO(img_bytes)
                doc.add_picture(image_stream, width=Inches(6))
            except:
                doc.add_paragraph("[Chart generation failed]")
    
    # Insights
    if insights:
        doc.add_heading('AI Insights', level=1)
        for insight in insights:
            # Strip HTML tags
            clean_insight = insight.replace('<strong>', '').replace('</strong>', '')
            doc.add_paragraph(clean_insight, style='List Bullet')
            
    # Recommendations
    if recommendations:
        doc.add_heading('Strategic Recommendations', level=1)
        for rec in recommendations:
            clean_rec = rec.replace('<strong>', '').replace('</strong>', '')
            doc.add_paragraph(clean_rec, style='List Number')
            
    # Save to buffer
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer

def generate_ppt_report(dashboard_name, metrics, charts_data, insights, recommendations, recipient_name):
    """Generates a PowerPoint presentation report"""
    prs = Presentation()
    
    # Slide 1: Title
    title_slide_layout = prs.slide_layouts[0]
    slide = prs.slides.add_slide(title_slide_layout)
    title = slide.shapes.title
    subtitle = slide.placeholders[1]
    
    title.text = f"{dashboard_name}\nAnalytics Report"
    subtitle.text = f"Prepared for: {recipient_name}\n{datetime.now().strftime('%B %d, %Y')}\nTMU 360° Platform"
    
    # Slide 2: Metrics
    bullet_slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(bullet_slide_layout)
    shapes = slide.shapes
    title_shape = shapes.title
    body_shape = shapes.placeholders[1]
    
    title_shape.text = "Key Performance Indicators"
    tf = body_shape.text_frame
    
    for key, value in metrics.items():
        p = tf.add_paragraph()
        p.text = f"{key}: {value}"
        p.level = 0
        
    # Slides for Charts
    blank_slide_layout = prs.slide_layouts[6]
    
    for chart in charts_data:
        slide = prs.slides.add_slide(blank_slide_layout)
        
        # Add title
        left = top = PptInches(0.5)
        width = PptInches(9)
        height = PptInches(0.5)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        p = tf.add_paragraph()
        p.text = chart['title']
        p.font.bold = True
        p.font.size = PptPt(24)
        
        # Add Image
        try:
            if 'img_bytes' in chart:
                 img_bytes = chart['img_bytes']
            else:
                 img_bytes = pio.to_image(chart['fig'], format='png', width=800, height=500)
                 
            image_stream = io.BytesIO(img_bytes)
            
            left = PptInches(1)
            top = PptInches(1.5)
            height = PptInches(5.5)
            slide.shapes.add_picture(image_stream, left, top, height=height)
        except:
            pass
            
    # Slide: Insights
    slide = prs.slides.add_slide(bullet_slide_layout)
    shapes = slide.shapes
    title_shape = shapes.title
    body_shape = shapes.placeholders[1]
    title_shape.text = "AI-Powered Insights"
    
    for insight in insights:
        p = body_shape.text_frame.add_paragraph()
        clean_insight = insight.replace('<strong>', '').replace('</strong>', '')
        p.text = clean_insight
        p.level = 0
        
    # Slide: Recommendations
    slide = prs.slides.add_slide(bullet_slide_layout)
    shapes = slide.shapes
    title_shape = shapes.title
    body_shape = shapes.placeholders[1]
    title_shape.text = "Strategic Recommendations"
    
    for rec in recommendations:
        p = body_shape.text_frame.add_paragraph()
        clean_rec = rec.replace('<strong>', '').replace('</strong>', '')
        p.text = clean_rec
        p.level = 0
        
    # Save to buffer
    buffer = io.BytesIO()
    prs.save(buffer)
    buffer.seek(0)
    return buffer
