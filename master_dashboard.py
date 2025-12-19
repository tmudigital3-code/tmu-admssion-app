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

# Sidebar Logo
st.sidebar.image("logo small black.png", width=150)

# Sidebar restored for navigation
# Set theme directly to Modern to match the executive aesthetic
theme_option = "Modern"
# Expose theme for other modules to consume
st.session_state['theme'] = theme_option

# Theme palette definitions
# Updated to match the Modern SaaS 'Executive' Aesthetic specification
THEMES = {
    "Light": {
        "bg": "#F3F4F6", 
        "card_bg": "#FFFFFF",
        "accent_primary": "#605DEC", 
        "accent_secondary": "#4C1D95", 
        "accent_tertiary": "#10B981", 
        "text_primary": "#1F2937", 
        "text_secondary": "#6B7280", 
    },
    "Modern": {
        "bg": "#F3F4F6", 
        "card_bg": "#FFFFFF",
        "accent_primary": "#605DEC", 
        "accent_secondary": "#8B5CF6", 
        "accent_tertiary": "#10B981", 
        "text_primary": "#111827",
        "text_secondary": "#4B5563", 
    },
    "Professional": {
        "bg": "#F8FAFC",
        "card_bg": "#FFFFFF",
        "accent_primary": "#4F46E5",
        "accent_secondary": "#7C3AED",
        "accent_tertiary": "#10B981",
        "text_primary": "#1F2937",
        "text_secondary": "#4B5563",
    },
    "Dark": {
        "bg": "#111827",
        "card_bg": "#1F2937",
        "accent_primary": "#605DEC",
        "accent_secondary": "#8B5CF6",
        "accent_tertiary": "#10B981",
        "text_primary": "#F9FAFB",
        "text_secondary": "#9CA3AF",
    },
}

t = THEMES.get(theme_option, THEMES['Light'])
bg = t['bg']
card_bg = t['card_bg']
accent_primary = t['accent_primary']
accent_secondary = t['accent_secondary']
accent_tertiary = t['accent_tertiary']
text_primary = t['text_primary']
text_secondary = t['text_secondary']

# Futuristic Theme & Custom CSS
# Updated to match the Modern SaaS 'Executive' Aesthetic specification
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
        --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }}
    
    .stApp {{
        background-color: var(--bg);
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }}
    
    /* Executive Header Banner */
    .logo-header {{
        background: linear-gradient(135deg, #605DEC 0%, #2A2775 100%);
        border-radius: 16px;
        padding: 40px;
        margin-bottom: 30px;
        box-shadow: var(--shadow-lg);
        color: white;
        position: relative;
        overflow: hidden;
    }}
    
    .logo-header::before {{
        content: '';
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0) 70%);
        border-radius: 50%;
    }}

    .logo-content {{
        display: flex;
        flex-direction: column;
        gap: 10px;
        position: relative;
        z-index: 1;
    }}
    
    .logo-title-wrapper {{
        display: flex;
        align-items: center;
        gap: 15px;
    }}

    .logo-icon {{
        font-size: 2rem;
        background: rgba(255,255,255,0.2);
        padding: 10px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    
    .logo-title {{
        font-size: 2.2rem;
        font-weight: 700;
        color: white;
        letter-spacing: -0.5px;
        margin: 0;
    }}
    
    .logo-subtitle {{
        font-size: 1rem;
        color: rgba(255, 255, 255, 0.9);
        font-weight: 400;
        max-width: 600px;
    }}
    
    /* Top Navigation Cards */
    .top-nav {{
        background-color: transparent;
        margin-bottom: 20px;
    }}
    
    /* Custom Button Styling to look like tabs/pills */
    .stButton > button {{
        width: 100%;
        border-radius: 12px;
        border: 1px solid rgba(0,0,0,0.05);
        padding: 15px 20px;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.2s ease;
        background-color: var(--card-bg);
        color: var(--text-secondary);
        box-shadow: var(--shadow-sm);
    }}
    
    .stButton > button:hover {{
        border-color: var(--accent-primary);
        color: var(--accent-primary);
        transform: translateY(-2px);
        box-shadow: var(--shadow-md);
    }}

    /* Global Card Styles */
    .metric-card, .info-box, .warning-box, .success-box, .stDataFrame, .stTable, [data-testid="metric-container"] {{
        background: var(--card-bg);
        border-radius: 16px;
        box-shadow: var(--shadow-md);
        border: 1px solid rgba(0,0,0,0.03);
    }}
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: transparent;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(0,0,0,0.05);
    }}
    
    .stTabs [data-baseweb="tab"] {{
        color: var(--text-secondary);
        border-radius: 8px;
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        padding: 8px 16px;
        background-color: transparent;
        border: none;
    }}
    
    .stTabs [aria-selected="true"] {{
        background-color: white;
        color: var(--accent-primary);
        box-shadow: var(--shadow-sm);
        font-weight: 600;
    }}
    
    /* Dashboard intro text */
    .dashboard-intro {{
        background: var(--card-bg);
        padding: 24px;
        border-radius: 16px;
        margin-bottom: 20px;
        box-shadow: var(--shadow-sm);
        border-left: 4px solid var(--accent-primary);
    }}
    
    .dashboard-intro h2 {{
        color: var(--text-primary);
        font-weight: 700;
        font-size: 1.5rem;
        margin-bottom: 8px;
    }}

    .dashboard-intro p {{
        color: var(--text-secondary);
        font-size: 1rem;
    }}
    
    /* Footer styling */
    .footer {{
        text-align: center;
        color: var(--text-secondary);
        padding: 40px;
        margin-top: 60px;
        font-size: 0.9em;
        opacity: 0.8;
    }}
    
    /* Streamlit specific overrides */
    div[data-testid="stMetricValue"] {{
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        color: var(--text-primary) !important;
    }}
    
    div[data-testid="stMetricLabel"] {{
        color: var(--text-secondary) !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }}
    
    </style>
"""
st.markdown(css_content, unsafe_allow_html=True)

# ----------------------------------------------------
# Custom JavaScript Component (Ticker)
# ----------------------------------------------------
js_ticker = """
<div class="ticker-wrap">
    <div class="ticker">
        <div class="ticker-item">✨ NEW: Executive Dashboard Live</div>
        <div class="ticker-item">📈 Real-time Analytics Enabled</div>
        <div class="ticker-item">🔒 Encrypted Connection</div>
        <div class="ticker-item">🚀 Performance Optimized</div>
    </div>
</div>
<style>
    .ticker-wrap {
        width: 100%;
        overflow: hidden;
        background: white;
        border-bottom: 1px solid #E5E7EB;
        height: 30px;
        display: flex;
        align-items: center;
        margin-bottom: 20px;
        font-family: 'Inter', sans-serif;
    }
    .ticker {
        display: flex;
        animation: ticker 30s linear infinite;
        white-space: nowrap;
    }
    .ticker-item {
        margin-right: 50px;
        color: #4B5563;
        font-weight: 500;
        font-size: 0.85rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    @keyframes ticker {
        0% { transform: translateX(100%); }
        100% { transform: translateX(-100%); }
    }
</style>
"""
components.html(js_ticker, height=50)

# Logo and Header
st.markdown("""
<div class="logo-header">
    <div class="logo-content">
        <div class="logo-title-wrapper">
             <div class="logo-icon">🧭</div>
             <h1 class="logo-title">Executive Dashboard</h1>
        </div>
        <div class="logo-subtitle">High-level summary of performance with AI-generated insights and recommendations</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Check if modules are available
if not MODULES_AVAILABLE:
    st.error("Dashboard modules are not available. Please check your installation.")
    st.stop()

# ---------------------------------------------------------------------
# TOP NAVIGATION
# ---------------------------------------------------------------------

# Initialize session state for page selection
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏫 Admission Dashboard"

# Navigation Buttons with enhanced panel design
nav_col1, nav_col2, nav_col3 = st.columns(3)

with nav_col1:
    if st.button("🏫 Admission Dashboard", 
                key="admission_btn",
                help="Analyze comprehensive admission data and trends"):
        st.session_state.current_page = "🏫 Admission Dashboard"

with nav_col2:
    if st.button("🎓 Applicant Dashboard", 
                key="applicant_btn",
                help="Explore applicant profiles, performance and demographics"):
        st.session_state.current_page = "🎓 Applicant Dashboard"

with nav_col3:
    if st.button("📞 Enquiry Dashboard", 
                key="enquiry_btn",
                help="Track enquiries, conversion rates and response analytics"):
        st.session_state.current_page = "📞 Enquiry Dashboard"

# Apply active button styling
st.markdown(f"""
<style>
    .stButton > button {{
        width: 100%;
        border-radius: 8px;
        border: 1px solid transparent;
        padding: 12px 20px;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        font-size: 1.1rem;
        margin: 5px 0;
    }}
    #admission_btn {{
        {'background-color: var(--accent-primary); color: white; border-color: var(--accent-primary);' if st.session_state.current_page == '🏫 Admission Dashboard' else 'background-color: transparent; color: var(--text-secondary);'}
    }}
    #applicant_btn {{
        {'background-color: var(--accent-primary); color: white; border-color: var(--accent-primary);' if st.session_state.current_page == '🎓 Applicant Dashboard' else 'background-color: transparent; color: var(--text-secondary);'}
    }}
    #enquiry_btn {{
        {'background-color: var(--accent-primary); color: white; border-color: var(--accent-primary);' if st.session_state.current_page == '📞 Enquiry Dashboard' else 'background-color: transparent; color: var(--text-secondary);'}
    }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# MAIN CONTENT RENDER
# ---------------------------------------------------------------------

page = st.session_state.current_page

if page == "🏫 Admission Dashboard":
    st.markdown("""<div class="dashboard-intro"><h2>🏫 Admission Intelligence Dashboard</h2><p>Comprehensive analysis of admission data including KPIs, enrollment trends, demographics, program performance, and advanced predictive analytics.</p></div>""", unsafe_allow_html=True)
    try:
        render_admission_dashboard()
    except Exception as e:
        st.error(f"Error rendering Admission dashboard: {str(e)}")

elif page == "🎓 Applicant Dashboard":
    st.markdown("""
    <div class="dashboard-intro">
        <h2>🎓 Applicant Analytics Dashboard</h2>
        <p>Detailed exploration of applicant profiles, academic performance, demographic insights, and success prediction models.</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        render_applicant_dashboard()
    except Exception as e:
        st.error(f"Error rendering Applicant dashboard: {str(e)}")

elif page == "📞 Enquiry Dashboard":
    st.markdown("""
    <div class="dashboard-intro">
        <h2>📞 Enquiry Tracking Dashboard</h2>
        <p>Advanced tracking of enquiry data, conversion funnel analysis, response time optimization, and channel effectiveness metrics.</p>
    </div>
    """, unsafe_allow_html=True)
    try:
        render_enquiry_dashboard()
    except Exception as e:
        st.error(f"Error rendering Enquiry dashboard: {str(e)}")

# Enhanced Footer with Modern Design
st.markdown("""
<div class="footer">
    <p>📊 TMU Admission Analytics Suite | Professional Dashboard Platform</p>
    <p>Unified interface for Admission, Applicant, and Enquiry data analytics with advanced insights</p>
</div>
""", unsafe_allow_html=True)
