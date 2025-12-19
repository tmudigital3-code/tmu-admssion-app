import streamlit as st
import streamlit.components.v1 as components
import sys
import os

# Add the dashboard directories to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "admission dashboard"))
sys.path.append(os.path.join(os.path.dirname(__file__), "applicant dashboard"))
sys.path.append(os.path.join(os.path.dirname(__file__), "enquiry dashboard"))

# Import the module functions
MODULES_AVAILABLE = True
# Define stub functions in case imports fail
def stub_dashboard():
    st.info("This dashboard module is not available.")
    st.markdown("""<div class="info-box"><h4>💡 Tips:</h4><ul><li>Ensure all required dependencies are installed</li><li>Check that the dashboard module files are accessible</li></ul></div>""", unsafe_allow_html=True)

def stub_admission_dashboard():
    st.info("The Admission Dashboard module is not available.")
    st.markdown("""<div class="info-box"><h4>💡 Tips:</h4><ul><li>The admission dashboard module needs to be properly configured</li><li>Ensure all required dependencies are installed</li><li>Check that the admission_dashboard_module.py file has the proper render function</li></ul></div>""", unsafe_allow_html=True)

def stub_applicant_dashboard():
    st.info("The Applicant Dashboard module is not available.")
    st.markdown("""<div class="info-box"><h4>💡 Tips:</h4><ul><li>The applicant dashboard module needs to be properly configured</li><li>Ensure all required dependencies are installed</li><li>Check that the applicant_dashboard_module.py file is accessible</li></ul></div>""", unsafe_allow_html=True)

def stub_enquiry_dashboard():
    st.info("The Enquiry Dashboard module is not available.")
    st.markdown("""<div class="info-box"><h4>💡 Tips:</h4><ul><li>The enquiry dashboard module needs to be properly configured</li><li>Ensure all required dependencies are installed</li><li>Check that the enquiry_dashboard_module.py file is accessible</li></ul></div>""", unsafe_allow_html=True)

# Try to import all dashboard modules, but handle gracefully if any fail
APPLICANT_MODULE_AVAILABLE = False
ENQUIRY_MODULE_AVAILABLE = False
ADMISSION_MODULE_AVAILABLE = False

try:
    from applicant_dashboard_module import render_applicant_dashboard
    APPLICANT_MODULE_AVAILABLE = True
except ImportError as e:
    st.error(f"Error importing applicant dashboard module: {str(e)}")
    render_applicant_dashboard = stub_applicant_dashboard

try:
    from enquiry_dashboard_module import render_enquiry_dashboard
    ENQUIRY_MODULE_AVAILABLE = True
except ImportError as e:
    st.error(f"Error importing enquiry dashboard module: {str(e)}")
    render_enquiry_dashboard = stub_enquiry_dashboard

try:
    from admission_dashboard_module import render_admission_dashboard
    ADMISSION_MODULE_AVAILABLE = True
except ImportError as e:
    st.warning(f"Warning: Admission dashboard module not available: {str(e)}")
    render_admission_dashboard = stub_admission_dashboard

# Set MODULES_AVAILABLE based on whether we have at least one working module
MODULES_AVAILABLE = APPLICANT_MODULE_AVAILABLE or ENQUIRY_MODULE_AVAILABLE or ADMISSION_MODULE_AVAILABLE

# Set page configuration
st.set_page_config(
    page_title="Admission Analytics Suite",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Fixed Theme palette definitions with professional Ocean colors
# Fixed Theme palette definitions with professional Executive colors
THEMES = {
    "Executive": {
        "bg": "#F3F4F6", # Light grey background
        "card_bg": "#FFFFFF", # White cards
        "accent_primary": "#605DEC",  # The Main Purple
        "accent_secondary": "#4C1D95",  # Darker Purple
        "accent_tertiary": "#10B981",  # Green
        "text_primary": "#1F2937",
        "text_secondary": "#6B7280",
    }
}

# Use fixed Executive theme
t = THEMES['Executive']
bg = t['bg']
card_bg = t['card_bg']
accent_primary = t['accent_primary']
accent_secondary = t['accent_secondary']
accent_tertiary = t['accent_tertiary']
text_primary = t['text_primary']
text_secondary = t['text_secondary']

# Modern Theme & Custom CSS
css_content = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    :root {{
        --bg: {bg};
        --card-bg: {card_bg};
        --accent-primary: {accent_primary};
        --accent-secondary: {accent_secondary};
        --accent-tertiary: {accent_tertiary};
        --text-primary: {text_primary};
        --text-secondary: {text_secondary};
        --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }}

    .stApp {{
        background-color: var(--bg);
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }}

    /* Global Card Styles */
    .metric-card, .info-box, .warning-box, .success-box, .stDataFrame, .stTable, [data-testid="metric-container"], .dashboard-intro, .metrics-container, .section-header {{
        background: var(--card-bg);
        border-radius: 16px;
        box-shadow: var(--shadow-md);
        border: 1px solid rgba(0,0,0,0.03);
    }}

    /* Modern Header */
    .modern-header {{
        background: linear-gradient(135deg, #605DEC 0%, #2A2775 100%);
        border-radius: 20px;
        padding: 40px;
        margin-bottom: 30px;
        box-shadow: var(--shadow-md);
        color: white;
        position: relative;
        overflow: hidden;
    }}
    
    .modern-header::before {{
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0) 70%);
        border-radius: 50%;
    }}

    .header-title {{
        font-size: 2.8rem;
        font-weight: 700;
        margin-bottom: 10px;
        letter-spacing: -0.5px;
    }}

    .header-subtitle {{
        font-size: 1.1rem;
        font-weight: 400;
        max-width: 800px;
        opacity: 0.9;
        line-height: 1.6;
    }}
    
    /* Navigation Tabs */
    .nav-tabs {{
        display: flex;
        background-color: transparent;
        margin-bottom: 20px;
    }}
    
    /* Shared Components */
    .metrics-container {{
        background-color: var(--card-bg);
        padding: 24px;
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: var(--shadow-md);
        border-left: 5px solid var(--accent-primary);
    }}
    
    .section-header {{
        background: var(--card-bg);
        padding: 20px;
        border-radius: 16px;
        text-align: center;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 32px 0 24px 0;
        color: var(--text-primary);
    }}
    
    .info-box {{
        background-color: rgba(96, 93, 236, 0.05);
        border-left: 4px solid var(--accent-primary);
        padding: 20px;
        margin: 20px 0;
        color: var(--text-primary);
    }}
    
    .warning-box {{
        background-color: rgba(245, 158, 11, 0.1);
        border-left: 4px solid #f59e0b;
        padding: 20px;
        margin: 20px 0;
        color: var(--text-primary);
    }}
    
    .success-box {{
        background-color: rgba(16, 185, 129, 0.1);
        border-left: 4px solid var(--accent-tertiary);
        padding: 20px;
        margin: 20px 0;
        color: var(--text-primary);
    }}
    </style>
"""

st.markdown(css_content, unsafe_allow_html=True)

# Modern Header
st.markdown("""
<div class="modern-header">
    <div class="header-title">Executive Dashboard</div>
    <div class="header-subtitle">High-level summary of performance with AI-generated insights and recommendations</div>
</div>
""", unsafe_allow_html=True)

# Check if modules are available
if not MODULES_AVAILABLE:
    st.error("Dashboard modules are not available. Please check your installation.")
    st.stop()

# ---------------------------------------------------------------------
# MODERN NAVIGATION
# ---------------------------------------------------------------------

# Initialize session state for page selection
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏫 Admission Dashboard"

# Navigation Tabs
st.markdown('<div class="nav-tabs">', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🏫 Admission Analytics", key="admission_tab"):
        st.session_state.current_page = "🏫 Admission Dashboard"

with col2:
    if st.button("🎓 Applicant Insights", key="applicant_tab"):
        st.session_state.current_page = "🎓 Applicant Dashboard"

with col3:
    if st.button("📞 Enquiry Tracking", key="enquiry_tab"):
        st.session_state.current_page = "📞 Enquiry Dashboard"
st.markdown('</div>', unsafe_allow_html=True)

# Apply active tab styling
st.markdown(f"""
<style>
    #admission_tab {{
        {'background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%); color: white; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);' if st.session_state.current_page == '🏫 Admission Dashboard' else ''}
    }}
    #applicant_tab {{
        {'background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%); color: white; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);' if st.session_state.current_page == '🎓 Applicant Dashboard' else ''}
    }}
    #enquiry_tab {{
        {'background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%); color: white; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);' if st.session_state.current_page == '📞 Enquiry Dashboard' else ''}
    }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# MAIN CONTENT RENDER
# ---------------------------------------------------------------------

page = st.session_state.current_page

if page == "🏫 Admission Dashboard":
    st.markdown("""<div class="dashboard-intro"><h2>🏫 Admission Analytics</h2><p>Analyze comprehensive admission data including Key Performance Indicators, enrollment trends, demographic distributions, and comparative analysis across different programs.</p></div>""", unsafe_allow_html=True)
    try:
        render_admission_dashboard()
    except Exception as e:
        st.error(f"Error rendering Admission dashboard: {str(e)}")

elif page == "🎓 Applicant Dashboard":
    st.markdown("""
    <div class="dashboard-intro">
        <h2>🎓 Applicant Insights</h2>
        <p>Explore applicant profiles and behavior with detailed demographic breakdowns, performance metrics, test scores, geographic distribution, and success/rejection analysis.</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        render_applicant_dashboard()
    except Exception as e:
        st.error(f"Error rendering Applicant dashboard: {str(e)}")

elif page == "📞 Enquiry Dashboard":
    st.markdown("""
    <div class="dashboard-intro">
        <h2>📞 Enquiry Tracking</h2>
        <p>Track and optimize pre-admission engagement with enquiry volume tracking, channel effectiveness analysis, conversion rates from enquiry to application, and response time metrics.</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        render_enquiry_dashboard()
    except Exception as e:
        st.error(f"Error rendering Enquiry dashboard: {str(e)}")

# Modern Footer
st.markdown("""
<div class="modern-footer">
    <p>📊 Admission Analytics Suite | Built with Streamlit</p>
    <p>Professional dashboard providing integrated analytics for admission, applicant, and enquiry data</p>
</div>
""", unsafe_allow_html=True)