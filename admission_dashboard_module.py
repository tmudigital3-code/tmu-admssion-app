"""
Admission Data Analysis Dashboard - Streamlit Version
Interactive dashboard for comprehensive admission data analysis
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, date
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
import base64
import sqlite3
import os
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
warnings.filterwarnings('ignore')

# Plotting style will be applied at render time to support theme switching
# (uses `st.session_state['theme']` set by master_dashboard)


# ---------------------------------------------------------------------
# DATA LOADING (Module Level)
# ---------------------------------------------------------------------
@st.cache_data
def load_admission_data(uploaded_files=None):
    """Load and preprocess data with caching. Supports multiple CSV/XLSX uploads."""
    df = None
    
    if uploaded_files is not None and uploaded_files != []:
        try:
            files = uploaded_files if isinstance(uploaded_files, (list, tuple)) else [uploaded_files]
            df_list = []
            for file in files:
                fname = getattr(file, "name", "")
                try:
                    if fname.lower().endswith((".xls", ".xlsx")):
                        df_list.append(pd.read_excel(file))
                    else:
                        df_list.append(pd.read_csv(file))
                except Exception:
                    try:
                        df_list.append(pd.read_csv(file))
                    except Exception:
                        df_list.append(pd.read_excel(file))
            df = pd.concat(df_list, ignore_index=True)
        except Exception:
            return None
    else:
        # Try loading from SQLite Database first
        try:
            db_path = 'tmu_analytics.db'
            if os.path.exists(db_path):
                conn = sqlite3.connect(db_path)
                query = "SELECT * FROM admissions"
                df = pd.read_sql(query, conn)
                conn.close()
            else:
                # Fallback to CSV - try multiple sample datasets
                sample_files = [
                    'sample dataset/admission data/2025 admissions  - primary only (1).csv',
                    'sample dataset/admission data/adm_25-26.csv',
                    'sample dataset/admission data/2025 admissions .xlsx'
                ]
                df = None
                for file_path in sample_files:
                    try:
                        if os.path.exists(file_path):
                            if file_path.endswith('.csv'):
                                df = pd.read_csv(file_path)
                                break
                            elif file_path.endswith('.xlsx'):
                                df = pd.read_excel(file_path)
                                break
                    except FileNotFoundError:
                        continue
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")
                        continue
                
                if df is None:
                    return None
        except Exception as e:
            # st.error(f"Database Error: {e}")
            # Try sample dataset as fallback
            sample_files = [
                'sample dataset/admission data/2025 admissions  - primary only (1).csv',
                'sample dataset/admission data/adm_25-26.csv',
                'sample dataset/admission data/2025 admissions .xlsx'
            ]
            df = None
            for file_path in sample_files:
                try:
                    if os.path.exists(file_path):
                        if file_path.endswith('.csv'):
                            df = pd.read_csv(file_path)
                            break
                        elif file_path.endswith('.xlsx'):
                            df = pd.read_excel(file_path)
                            break
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue
            
            if df is None:
                return None
    
    if df is None:
        return None

    # Data preprocessing
    if 'Date of Admission' in df.columns:
        df['Date of Admission'] = pd.to_datetime(df['Date of Admission'], errors='coerce')
        df['Month'] = df['Date of Admission'].dt.to_period('M').astype(str)
        df['Year'] = df['Date of Admission'].dt.year
        df['Quarter'] = df['Date of Admission'].dt.quarter
        
    if 'enquiry date' in df.columns:
        df['enquiry date'] = pd.to_datetime(df['enquiry date'], errors='coerce')
        
    if 'Date of Birth' in df.columns:
        df['Date of Birth'] = pd.to_datetime(df['Date of Birth'], errors='coerce')
        df['Age'] = 2025 - df['Date of Birth'].dt.year

    if 'Family Annual Income' in df.columns:
        df['Family Annual Income'] = pd.to_numeric(df['Family Annual Income'], errors='coerce')
        
    if 'Prequalification Percentage' in df.columns:
        df['Prequalification Percentage'] = pd.to_numeric(df['Prequalification Percentage'], errors='coerce')

    if 'Date of Admission' in df.columns and 'enquiry date' in df.columns:
        df['Days_to_Admission'] = (df['Date of Admission'] - df['enquiry date']).dt.days
        
    # Add derived features for analysis
    if 'Family Annual Income' in df.columns:
        # Income brackets
        df['Income_Bracket'] = pd.cut(df['Family Annual Income'], 
                                     bins=[0, 200000, 500000, 1000000, float('inf')],
                                     labels=['Low (<2L)', 'Medium (2-5L)', 'High (5-10L)', 'Very High (>10L)'])
    
    if 'Prequalification Percentage' in df.columns:
        # Academic performance brackets
        df['Academic_Bracket'] = pd.cut(df['Prequalification Percentage'],
                                       bins=[0, 40, 60, 80, 100],
                                       labels=['Below Average (<40%)', 'Average (40-60%)', 'Good (60-80%)', 'Excellent (>80%)'])
    
    return df

@st.cache_data
def calculate_correlation_matrix(df):
    """Calculate correlation matrix for numeric columns"""
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    if not numeric_df.empty and numeric_df.shape[1] > 1:
        return numeric_df.corr()
    return pd.DataFrame()

@st.cache_data
def calculate_regression_model(df, x_col, y_col):
    """Calculate OLS regression summary"""
    try:
        numeric_df = df[[x_col, y_col]].dropna()
        X = numeric_df[x_col]
        y = numeric_df[y_col]
        X = sm.add_constant(X)
        model = sm.OLS(y, X).fit()
        return model.summary().tables[1].as_text(), model.rsquared
    except Exception as e:
        return None, None

@st.cache_data
def calculate_advanced_statistics(df):
    """Calculate advanced statistical measures"""
    stats_dict = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if df[col].notna().sum() > 1:  # Need at least 2 values
            stats_dict[col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'skewness': stats.skew(df[col].dropna()),
                'kurtosis': stats.kurtosis(df[col].dropna()),
                'normality_p': stats.normaltest(df[col].dropna())[1] if len(df[col].dropna()) >= 8 else None
            }
    return stats_dict

@st.cache_resource
def perform_advanced_clustering(data, n_clusters=3):
    """Perform advanced clustering with optimal cluster determination"""
    try:
        # Select relevant numerical columns for clustering
        cols_for_clustering = ['Family Annual Income', 'Prequalification Percentage', 'Age']
        available_cols = [col for col in cols_for_clustering if col in data.columns]
        
        if len(available_cols) < 2:
            return None, None, None
            
        ml_df = data[available_cols].dropna()
        
        if len(ml_df) < 10:  # Need sufficient data points
            return None, None, None
            
        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(ml_df)
        
        # Determine optimal number of clusters using elbow method
        inertias = []
        K_range = range(1, min(10, len(ml_df)))
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(scaled_data)
            inertias.append(kmeans.inertia_)
        
        # Perform clustering with optimal number of clusters
        optimal_k = max(3, min(5, len(K_range)-1))  # Default to 3-5 clusters
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(scaled_data)
        
        # Add cluster labels to dataframe
        ml_df_with_clusters = ml_df.copy()
        ml_df_with_clusters['Cluster'] = cluster_labels
        
        return ml_df_with_clusters, kmeans, inertias
    except Exception as e:
        return None, None, None

@st.cache_resource
def perform_predictive_modeling(data):
    """Perform predictive modeling for admission outcomes"""
    try:
        # Select features for prediction
        feature_cols = []
        target_col = None
        
        # Define possible feature columns
        possible_features = ['Family Annual Income', 'Prequalification Percentage', 'Age']
        possible_targets = ['Student Status', 'Days_to_Admission']
        
        # Check which columns are available
        for col in possible_features:
            if col in data.columns:
                feature_cols.append(col)
        
        for col in possible_targets:
            if col in data.columns:
                target_col = col
                break
        
        if len(feature_cols) < 1 or target_col is None:
            return None, None, None, None
        
        # Prepare data
        model_df = data[feature_cols + [target_col]].dropna()
        
        if len(model_df) < 20:  # Need sufficient data points
            return None, None, None, None
        
        # Prepare features and target
        X = model_df[feature_cols]
        y = model_df[target_col]
        
        # Handle categorical target
        if y.dtype == 'object':
            # Encode categorical target
            le = LabelEncoder()
            y = le.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        if target_col == 'Student Status':
            # Classification for categorical target
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)
            
            return model, scaler, accuracy, report
        else:
            # Regression for continuous target
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            return model, scaler, mse, r2
            
    except Exception as e:
        print(f"Error in predictive modeling: {e}")
        return None, None, None, None

def render_admission_dashboard():
    """Render the admission dashboard as a module"""
    
    # Apply plotting style based on selected theme (set in master_dashboard)
    theme = st.session_state.get('theme', 'Light')
    if theme == 'Light':
        plt.style.use('seaborn-whitegrid')
        sns.set_style("whitegrid", {"axes.facecolor": "#ffffff", "grid.color": "#e6edf3"})
    elif theme == 'Dark':
        plt.style.use('dark_background')
        sns.set_style("darkgrid", {"axes.facecolor": "#1e293b", "grid.color": "#334155"})
    elif theme == 'Teal':
        plt.style.use('seaborn-whitegrid')
        sns.set_style("whitegrid", {"axes.facecolor": "#ecfeff", "grid.color": "#dffcfb"})
    elif theme == 'Coral':
        plt.style.use('seaborn-whitegrid')
        sns.set_style("whitegrid", {"axes.facecolor": "#fff7f5", "grid.color": "#fff1ef"})
    elif theme == 'Purple':
        plt.style.use('seaborn-whitegrid')
        sns.set_style("whitegrid", {"axes.facecolor": "#faf5ff", "grid.color": "#f3ecff"})

    # Admission Dashboard Specific Styles (Minimal)
    st.markdown("""
        <style>
        .metric-value {
            color: var(--accent-primary);
        }
        </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h2 style="font-size: 2.5rem; font-weight: 700; color: var(--text-primary); margin-bottom: 10px;">Admission Intelligence</h2>
        <p style="color: var(--text-secondary); font-size: 1.1rem;">Comprehensive analysis of admission data trends and KPIs</p>
    </div>
    """, unsafe_allow_html=True)

    # Load data with caching
    # ---------------------------------------------------------------------
    # DATA UPLOAD (Sidebar)
    # ---------------------------------------------------------------------
    st.sidebar.markdown("---")
    st.sidebar.header("📂 Admission Data")
    uploaded_files = st.sidebar.file_uploader(
        "Upload CSV / Excel",
        type=['csv', 'xlsx', 'xls'],
        accept_multiple_files=True,
    )

    if uploaded_files:
        # uploaded_files is a list when multiple files are selected
        names = [getattr(f, 'name', str(f)) for f in (uploaded_files if isinstance(uploaded_files, (list, tuple)) else [uploaded_files])]
        st.sidebar.success(f"Loaded {len(names)} file(s): {', '.join(names[:3])}{'...' if len(names)>3 else ''}")
        df = load_admission_data(uploaded_files)
    else:
        df = load_admission_data()

    # Check if data is loaded
    if df is None:
        st.error("❌ No data file found! Please upload a CSV file using the uploader above.")
        st.info("""📋 **Required CSV Columns:**
        - Date of Admission
        - enquiry date
        - Date of Birth
        - Gender
        - Category
        - Religion
        - Programme Name
        - Program Level
        - Student Status
        - And other relevant fields...
        """)
        st.markdown("""
        <div class="info-box">
            <h4>💡 Tips for Using This Dashboard:</h4>
            <ul>
                <li>Upload a CSV file containing admission data</li>
                <li>Ensure your data includes the required columns listed above</li>
                <li>Use the filters in the panel to analyze specific date ranges and categories</li>
                <li>Switch between tabs to view different types of analysis</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        return

    # Check if dataframe is empty
    if df is not None and df.empty:
        st.info("No data found. Please upload a CSV file using the uploader above.")
        st.markdown("""
        <div class="info-box">
            <h4>💡 Tips for Using This Dashboard:</h4>
            <ul>
                <li>Upload a CSV file containing admission data</li>
                <li>Ensure your data includes the required columns listed above</li>
                <li>Use the filters in the panel to analyze specific date ranges and categories</li>
                <li>Switch between tabs to view different types of analysis</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        return

    # ---------------------------------------------------------------------
    # FILTER PANEL (Sidebar)
    # ---------------------------------------------------------------------
    st.sidebar.subheader("🔍 Filters")
    
    # Initialize default lists
    states = ['All']
    categories = ['All']
    religions = ['All']
    sources = ['All']
    status_options = ['All']
    
    # Populate lists if data exists
    if df is not None and not df.empty:
        if 'erp20may_State' in df.columns: states = ['All'] + sorted(list(df['erp20may_State'].dropna().unique()))
        if 'Category' in df.columns: categories = ['All'] + sorted(list(df['Category'].dropna().unique()))
        if 'Religion' in df.columns: religions = ['All'] + sorted(list(df['Religion'].dropna().unique()))
        if 'Source' in df.columns: sources = ['All'] + sorted(list(df['Source'].dropna().unique()))
        if 'Student Status' in df.columns: status_options = ['All'] + sorted(list(df['Student Status'].dropna().unique()))
        
    # Stacked Filters
    selected_state = st.sidebar.multiselect("State", states, default=['All'])
    selected_category = st.sidebar.multiselect("Category", categories, default=['All'])
    selected_religion = st.sidebar.multiselect("Religion", religions, default=['All'])
    selected_source = st.sidebar.multiselect("Admission Source", sources, default=['All'])
    selected_status = st.sidebar.multiselect("Student Status", status_options, default=['All'])
    
    # Date Logic
    filtered_df = df.copy() if df is not None else pd.DataFrame()
    try:
        if df is not None and not df.empty and 'Date of Admission' in df.columns:
            # Drop NaT values for min/max calculation to avoid errors
            valid_dates = df['Date of Admission'].dropna()
            
            if not valid_dates.empty:
                min_date_raw = valid_dates.min()
                max_date_raw = valid_dates.max()
                
                # Convert to Python date objects (handling Timestamp vs datetime vs str)
                if isinstance(min_date_raw, pd.Timestamp):
                    min_date = min_date_raw.date()
                else:
                    min_date = pd.to_datetime(min_date_raw).date()
                    
                if isinstance(max_date_raw, pd.Timestamp):
                    max_date = max_date_raw.date()
                else:
                    max_date = pd.to_datetime(max_date_raw).date()
                
                # Ensure min <= max (can happen with dirty data)
                if min_date > max_date:
                    min_date, max_date = max_date, min_date
                
                date_range = st.sidebar.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
                    
                if isinstance(date_range, tuple) and len(date_range) == 2:
                    start_date, end_date = date_range
                    if start_date and end_date: # Ensure neither is None
                         filtered_df = filtered_df[
                            (filtered_df['Date of Admission'].dt.date >= start_date) &
                            (filtered_df['Date of Admission'].dt.date <= end_date)
                        ]
            else:
                st.sidebar.info("Date column exists but has no valid dates.")
    except Exception as e:
        st.sidebar.warning(f"Date filter error: {e}")
    
    # Additional Numeric Filters in Sidebar
    min_inc, max_inc = 0.0, 1000000.0
    min_sc, max_sc = 0.0, 100.0
    
    if df is not None and not df.empty:
        if 'Family Annual Income' in df.columns:
            min_inc = float(pd.to_numeric(df['Family Annual Income'], errors='coerce').min())
            max_inc = float(pd.to_numeric(df['Family Annual Income'], errors='coerce').max())
        if 'Prequalification Percentage' in df.columns:
            min_sc = float(pd.to_numeric(df['Prequalification Percentage'], errors='coerce').min())
            max_sc = float(pd.to_numeric(df['Prequalification Percentage'], errors='coerce').max())
    
    income_range = st.sidebar.slider("Family Income Range", min_inc, max_inc, (min_inc, max_inc))
    score_range = st.sidebar.slider("Avg Score (%)", min_sc, max_sc, (min_sc, max_sc))

    # Apply all filters
    try:
        # Make sure filtered_df is a DataFrame
        if not isinstance(filtered_df, pd.DataFrame):
            filtered_df = pd.DataFrame()
        
        # State filter
        if 'All' not in selected_state and selected_state and len(selected_state) > 0 and 'erp20may_State' in filtered_df.columns:
            # Ensure filtered_df is not empty and has the column
            if not filtered_df.empty:
                filtered_df = filtered_df[filtered_df['erp20may_State'].isin(selected_state)]
        
        # Category filter
        if 'All' not in selected_category and selected_category and len(selected_category) > 0 and 'Category' in filtered_df.columns:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[filtered_df['Category'].isin(selected_category)]
        
        # Religion filter
        if 'All' not in selected_religion and selected_religion and len(selected_religion) > 0 and 'Religion' in filtered_df.columns:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[filtered_df['Religion'].isin(selected_religion)]
        
        # Source filter
        if 'All' not in selected_source and selected_source and len(selected_source) > 0 and 'Source' in filtered_df.columns:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[filtered_df['Source'].isin(selected_source)]
        
        # Student Status filter
        if 'All' not in selected_status and selected_status and len(selected_status) > 0 and 'Student Status' in filtered_df.columns:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[filtered_df['Student Status'].isin(selected_status)]
        
        # Income filter
        if 'Family Annual Income' in filtered_df.columns and len(income_range) == 2:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[
                    (filtered_df['Family Annual Income'] >= income_range[0]) &
                    (filtered_df['Family Annual Income'] <= income_range[1])
                ]
        
        # Score filter
        if 'Prequalification Percentage' in filtered_df.columns and len(score_range) == 2:
            # Ensure filtered_df is not empty
            if not filtered_df.empty:
                filtered_df = filtered_df[
                    (filtered_df['Prequalification Percentage'] >= score_range[0]) &
                    (filtered_df['Prequalification Percentage'] <= score_range[1])
                ]
    except Exception as e:
        st.warning(f"Filter application error: {str(e)}")
        # Reset to original data if filters fail
        filtered_df = df.copy() if df is not None else pd.DataFrame()

    # Main dashboard content
    try:
        # Create tabs for different analysis sections
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
            "📈 Overview", 
            "📊 KPIs", 
            "👥 Demographics", 
            "🎓 Programs", 
            "📈 Trends", 
            "🌍 Geography", 
            "💰 Financial",
            "🤖 AI Insights",
            "📑 Smart Report",
            "🔬 Statistical Analysis"
        ])

        with tab1:
            st.header("Overview")
            
        # Calculate key metrics
        total_admissions = len(filtered_df)
        
        # Load other datasets for deeper context (Funnel)
        enquiries_count = total_admissions * 4 # Default Mock
        applicants_count = total_admissions * 2 # Default Mock
        
        try:
            conn = sqlite3.connect('tmu_analytics.db')
            # Check if tables exist
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='enquiries'")
            if cursor.fetchone():
                 enquiries_count = pd.read_sql("SELECT COUNT(*) FROM enquiries", conn).iloc[0,0]
            
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='applicants'")
            if cursor.fetchone():
                 applicants_count = pd.read_sql("SELECT COUNT(*) FROM applicants", conn).iloc[0,0]
            conn.close()
        except Exception as e:
             # print(e) # Silent fail to mock
             pass
        
        avg_income = filtered_df['Family Annual Income'].mean() if 'Family Annual Income' in filtered_df.columns else 0
        avg_score = filtered_df['Prequalification Percentage'].mean() if 'Prequalification Percentage' in filtered_df.columns else 0
        
        # Advanced metrics
        median_income = filtered_df['Family Annual Income'].median() if 'Family Annual Income' in filtered_df.columns else 0
        median_score = filtered_df['Prequalification Percentage'].median() if 'Prequalification Percentage' in filtered_df.columns else 0
        
        # Growth metrics
        growth_rate = 0
        if 'Date of Admission' in filtered_df.columns and not filtered_df.empty:
            filtered_df['Date of Admission'] = pd.to_datetime(filtered_df['Date of Admission'])
            # Calculate month-over-month growth
            monthly_counts = filtered_df.groupby(filtered_df['Date of Admission'].dt.to_period('M')).size()
            if len(monthly_counts) > 1:
                growth_rate = ((monthly_counts.iloc[-1] - monthly_counts.iloc[0]) / monthly_counts.iloc[0] * 100) if monthly_counts.iloc[0] > 0 else 0
        
        # Diversity metrics
        unique_states = len(filtered_df['erp20may_State'].unique()) if 'erp20may_State' in filtered_df.columns else 0
        unique_programs = len(filtered_df['Programme Name'].unique()) if 'Programme Name' in filtered_df.columns else 0
        
        with tab1:
            # --------------------------
            # ENHANCED FUTURISTIC KPIS
            # --------------------------
            kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
            
            with kpi1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Total Admissions</div>
                    <div class="metric-value">{total_admissions:,}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with kpi2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Total Enquiries</div>
                    <div class="metric-value">{enquiries_count:,}</div>
                </div>
                """, unsafe_allow_html=True)
                
            with kpi3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Avg Income</div>
                    <div class="metric-value">₹{avg_income/1000:.0f}K</div>
                </div>
                """, unsafe_allow_html=True)
                
            with kpi4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Avg Merit Score</div>
                    <div class="metric-value">{avg_score:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            with kpi5:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Growth Rate</div>
                    <div class="metric-value">{growth_rate:+.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            with kpi6:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Program Diversity</div>
                    <div class="metric-value">{unique_programs}</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # --------------------------
            # --------------------------
            # ENHANCED FUNNEL & TREND CHARTS
            # --------------------------
            col_funnel, col_trend = st.columns([2, 1])
            
            with col_funnel:
                st.subheader("🔻 Admission Funnel Analysis")
                funnel_data = dict(
                    number=[enquiries_count, applicants_count, total_admissions],
                    stage=["Enquiries", "Applicants", "Admitted"]
                )
                fig_funnel = px.funnel(funnel_data, x='number', y='stage', color_discrete_sequence=['#3b82f6', '#8b5cf6', '#10b981'])
                fig_funnel.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='white')
                st.plotly_chart(fig_funnel, use_container_width=True)
                
                # Funnel conversion rates
                enquiry_to_applicant_rate = (applicants_count / enquiries_count * 100) if enquiries_count > 0 else 0
                applicant_to_admit_rate = (total_admissions / applicants_count * 100) if applicants_count > 0 else 0
                overall_conversion_rate = (total_admissions / enquiries_count * 100) if enquiries_count > 0 else 0
                
                st.markdown(f"**Funnel Conversion Rates:**")
                st.markdown(f"- Enquiry → Applicant: **{enquiry_to_applicant_rate:.1f}%**")
                st.markdown(f"- Applicant → Admit: **{applicant_to_admit_rate:.1f}%**")
                st.markdown(f"- Overall Conversion: **{overall_conversion_rate:.1f}%**")
                    
            with col_trend:
                st.subheader("📈 Growth Trend")
                if 'Date of Admission' in filtered_df.columns:
                    # Monthly admission trend
                    filtered_df['Date of Admission'] = pd.to_datetime(filtered_df['Date of Admission'])
                    monthly_admissions = filtered_df.groupby(filtered_df['Date of Admission'].dt.to_period('M')).size()
                    
                    if len(monthly_admissions) > 1:
                        fig_trend = px.line(x=monthly_admissions.index.astype(str), y=monthly_admissions.values,
                                          title="Monthly Admissions Trend",
                                          labels={'x': 'Month', 'y': 'Admissions'},
                                          markers=True)
                        fig_trend.update_traces(line_color='#6366f1', marker_color='#8b5cf6')
                        fig_trend.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='white')
                        st.plotly_chart(fig_trend, use_container_width=True)
                        
                        # Trend insight
                        if len(monthly_admissions) >= 3:
                            # Calculate trend slope
                            x_vals = np.arange(len(monthly_admissions))
                            y_vals = monthly_admissions.values
                            slope = np.polyfit(x_vals, y_vals, 1)[0]
                            
                            if slope > 0:
                                st.success(f"📈 Positive trend (+{slope:.1f} admissions/month)")
                            elif slope < 0:
                                st.warning(f"📉 Negative trend ({slope:.1f} admissions/month)")
                            else:
                                st.info("➡️ Stable trend (0 admissions/month)")

            # --------------------------
            # TREEMAP & AREA CHARTS
            # --------------------------
            row2_c1, row2_c2 = st.columns(2)
            
            with row2_c1:
                st.subheader("🗺️ Program Distribution (Treemap)")
                if 'Program Level' in filtered_df.columns:
                    prog_counts = filtered_df['Program Level'].value_counts().reset_index()
                    prog_counts.columns = ['Program Level', 'Count']
                    fig_tree = px.treemap(prog_counts, path=['Program Level'], values='Count',
                                         color='Count', color_continuous_scale='Viridis')
                    fig_tree.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='white')
                    st.plotly_chart(fig_tree, use_container_width=True)
            
            with row2_c2:
                st.subheader("📈 Admission Trends (Area Chart)")
                if 'Month' in filtered_df.columns:
                    trend_data = filtered_df.groupby('Month').size().reset_index(name='Count')
                    # Make sure it's sorted
                    trend_data = trend_data.sort_values('Month')
                    fig_area = px.area(trend_data, x='Month', y='Count',
                                      color_discrete_sequence=['#f43f5e'])
                    fig_area.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='white')
                    st.plotly_chart(fig_area, use_container_width=True)
            
            # --------------------------
            # ROW 3: SIMPLE DISTRIBUTION CHARTS
            # --------------------------
            st.markdown("---")
            st.subheader("📊 Quick Insights")
            
            row3_c1, row3_c2, row3_c3 = st.columns(3)
            
            with row3_c1:
                if 'Gender' in filtered_df.columns:
                    gender_counts = filtered_df['Gender'].value_counts()
                    fig_gender = px.pie(values=gender_counts.values, names=gender_counts.index,
                                       title="👥 Gender Distribution",
                                       color_discrete_sequence=px.colors.qualitative.Bold)
                    st.plotly_chart(fig_gender, use_container_width=True)
            
            with row3_c2:
                if 'Category' in filtered_df.columns:
                    cat_counts = filtered_df['Category'].value_counts()
                    fig_cat = px.bar(x=cat_counts.index, y=cat_counts.values,
                                    title="🏷️ Category Breakdown",
                                    labels={'x': 'Category', 'y': 'Students'},
                                    text_auto=True,
                                    color=cat_counts.values,
                                    color_continuous_scale='Teal')
                    st.plotly_chart(fig_cat, use_container_width=True)
            
            with row3_c3:
                if 'Student Status' in filtered_df.columns:
                    status_counts = filtered_df['Student Status'].value_counts()
                    fig_status = px.pie(values=status_counts.values, names=status_counts.index,
                                       title="📋 Student Status",
                                       hole=0.4,
                                       color_discrete_sequence=px.colors.qualitative.Bold)
                    st.plotly_chart(fig_status, use_container_width=True)
            
            # --------------------------
            # ROW 4: GEOGRAPHIC & DEMOGRAPHIC
            # --------------------------
            st.markdown("---")
            st.subheader("🌍 Geographic & Demographic Overview")
            
            row4_c1, row4_c2 = st.columns(2)
            
            with row4_c1:
                if 'erp20may_State' in filtered_df.columns:
                    top_states = filtered_df['erp20may_State'].value_counts().head(10)
                    fig_states = px.bar(x=top_states.index, y=top_states.values,
                                       title="🗺️ Top 10 States",
                                       labels={'x': 'State', 'y': 'Students'},
                                       text_auto=True,
                                       color=top_states.values,
                                       color_continuous_scale='Viridis')
                    fig_states.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_states, use_container_width=True)
            
            with row4_c2:
                if 'Religion' in filtered_df.columns:
                    religion_counts = filtered_df['Religion'].value_counts()
                    fig_religion = px.bar(x=religion_counts.index, y=religion_counts.values,
                                         title="🕌 Religion Distribution",
                                         labels={'x': 'Religion', 'y': 'Students'},
                                         text_auto=True,
                                         color=religion_counts.values,
                                         color_continuous_scale='Sunset')
                    st.plotly_chart(fig_religion, use_container_width=True)
            
            # --------------------------
            # ROW 5: PROGRAMME INSIGHTS
            # --------------------------
            st.markdown("---")
            st.subheader("🎓 Programme Insights")
            
            row5_c1, row5_c2 = st.columns(2)
            
            with row5_c1:
                if 'Programme Name' in filtered_df.columns:
                    top_progs = filtered_df['Programme Name'].value_counts().head(8)
                    fig_progs = px.bar(y=top_progs.index, x=top_progs.values,
                                      title="🏆 Top 8 Programmes",
                                      labels={'x': 'Students', 'y': 'Programme'},
                                      text_auto=True,
                                      orientation='h',
                                      color=top_progs.values,
                                      color_continuous_scale='Magma')
                    st.plotly_chart(fig_progs, use_container_width=True)
            
            with row5_c2:
                if 'Source' in filtered_df.columns:
                    source_counts = filtered_df['Source'].value_counts()
                    fig_source = px.pie(values=source_counts.values, names=source_counts.index,
                                       title="📢 Admission Sources",
                                       color_discrete_sequence=px.colors.qualitative.Bold)
                    st.plotly_chart(fig_source, use_container_width=True)
            
            # --------------------------
            # ROW 6: PERFORMANCE METRICS
            # --------------------------
            st.markdown("---")
            st.subheader("📈 Performance Metrics")
            
            row6_c1, row6_c2, row6_c3 = st.columns(3)
            
            with row6_c1:
                if 'Age' in filtered_df.columns:
                    age_clean = filtered_df.dropna(subset=['Age'])
                    if not age_clean.empty:
                        fig_age = px.histogram(age_clean, x='Age',
                                              title="👤 Age Distribution",
                                              nbins=15,
                                              color_discrete_sequence=['#667eea'])
                        st.plotly_chart(fig_age, use_container_width=True)
            
            with row6_c2:
                if 'Prequalification Percentage' in filtered_df.columns:
                    score_clean = filtered_df.dropna(subset=['Prequalification Percentage'])
                    if not score_clean.empty:
                        fig_score = px.histogram(score_clean, x='Prequalification Percentage',
                                                title="📊 Merit Score Distribution",
                                                nbins=20,
                                                color_discrete_sequence=['#f093fb'])
                        st.plotly_chart(fig_score, use_container_width=True)
            
            with row6_c3:
                if 'Family Annual Income' in filtered_df.columns:
                    income_clean = filtered_df.dropna(subset=['Family Annual Income'])
                    if not income_clean.empty:
                        fig_income = px.histogram(income_clean, x='Family Annual Income',
                                                 title="💰 Income Distribution",
                                                 nbins=15,
                                                 color_discrete_sequence=['#10b981'])
                        st.plotly_chart(fig_income, use_container_width=True)
            
            # Keep original dataframe for debugging
            with st.expander("🔍 Cleaned Data Matrix"):
                 st.dataframe(filtered_df)

        with tab2:
            st.subheader("📌 Detailed Key Performance Indicators")
            
            # --------------------------
            # MOVED: CONVERSION EFFICIENCY GAUGE
            # --------------------------
            st.markdown("### ⚡ Process Efficiency")
            col_eff1, col_eff2 = st.columns([1, 2])
            
            with col_eff1:
                # Use variables from Tab 1 scope (total_admissions, enquiries_count)
                conv_rate = (total_admissions / enquiries_count * 100) if enquiries_count > 0 else 0
                
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = conv_rate,
                    delta = {'reference': 15, 'increasing': {'color': "#10b981"}},
                    title = {'text': "Enquiry to Admit %", 'font': {'color': 'white'}},
                    number = {'suffix': "%", 'font': {'color': 'white'}},
                    gauge = {
                        'axis': {'range': [None, 100], 'tickcolor': "white"},
                        'bar': {'color': "#10b981"},
                        'bgcolor': "rgba(0,0,0,0)",
                        'borderwidth': 2,
                        'bordercolor': "#333",
                        'steps': [
                            {'range': [0, 30], 'color': '#334155'},
                            {'range': [30, 70], 'color': '#1e293b'},
                            {'range': [70, 100], 'color': '#0f172a'}],
                        'threshold': {
                            'line': {'color': "#f59e0b", 'width': 4},
                            'thickness': 0.75,
                            'value': 15}}))
                fig_gauge.update_layout(height=300, margin=dict(l=20,r=20,t=50,b=20), paper_bgcolor='rgba(0,0,0,0)', font={'color': "white", 'family': "Rajdhani"})
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            with col_eff2:
                st.markdown("#### Efficiency Analysis")
                if conv_rate > 15:
                    st.success(f"✅ **High Efficiency:** Your conversion rate of {conv_rate:.1f}% is outperforming the industry benchmark of 15%. This indicates strong lead qualification and effective counseling.")
                else:
                    st.warning(f"⚠️ **Opportunity for Growth:** Your conversion rate of {conv_rate:.1f}% is below the industry benchmark (15%). Consider reviewing your lead nurturing process.")
                
                st.info(f"**Funnel Context:** Converting {total_admissions:,} admissions from a pool of {enquiries_count:,} enquiries.")

            st.markdown("---")
            
            if not filtered_df.empty:
                # Row 1: Enhanced Basic Distributions
                st.markdown("### 📊 Core Distribution Metrics")
                chart_col1, chart_col2, chart_col3 = st.columns(3)
                
                with chart_col1:
                    if 'Program Level' in filtered_df.columns:
                        program_counts = filtered_df['Program Level'].value_counts()
                        fig1 = px.pie(values=program_counts.values, names=program_counts.index, 
                                      title="📚 Distribution by Program Level", hole=0.4,
                                      color_discrete_sequence=px.colors.qualitative.Pastel)
                        fig1.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig1, use_container_width=True)
                        
                        # Statistical summary
                        st.markdown(f"**Insights:**")
                        dominant_level = program_counts.index[0] if not program_counts.empty else "N/A"
                        dominant_pct = (program_counts.iloc[0] / program_counts.sum() * 100) if not program_counts.empty else 0
                        st.markdown(f"- Dominant level: **{dominant_level}** ({dominant_pct:.1f}%)")
                        st.markdown(f"- Total levels: **{len(program_counts)}**")
                
                with chart_col2:
                    if 'Gender' in filtered_df.columns:
                        gender_counts = filtered_df['Gender'].value_counts()
                        fig2 = px.bar(x=gender_counts.index, y=gender_counts.values,
                                      labels={'x': 'Gender', 'y': 'Count'},
                                      title="👥 Gender Distribution", text_auto=True,
                                      color=gender_counts.values, color_continuous_scale='Viridis')
                        st.plotly_chart(fig2, use_container_width=True)
                        
                        # Gender ratio analysis
                        if len(gender_counts) >= 2:
                            male_count = gender_counts.get('Male', 0)
                            female_count = gender_counts.get('Female', 0)
                            total_gender = male_count + female_count
                            if total_gender > 0:
                                male_ratio = male_count / total_gender * 100
                                female_ratio = female_count / total_gender * 100
                                st.markdown(f"**Gender Ratio:**")
                                st.markdown(f"- Male: **{male_ratio:.1f}%**")
                                st.markdown(f"- Female: **{female_ratio:.1f}%**")
                                
                with chart_col3:
                    if 'Student Status' in filtered_df.columns:
                        status_counts = filtered_df['Student Status'].value_counts()
                        fig3 = px.pie(values=status_counts.values, names=status_counts.index,
                                      title="📊 Student Status", hole=0.3,
                                      color_discrete_sequence=px.colors.qualitative.Bold)
                        fig3.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig3, use_container_width=True)
                        
                        # Status insights
                        st.markdown(f"**Status Insights:**")
                        active_count = status_counts.get('Active', 0)
                        total_status = status_counts.sum()
                        if total_status > 0:
                            active_pct = active_count / total_status * 100
                            st.markdown(f"- Active students: **{active_pct:.1f}%**")
                        st.markdown(f"- Status categories: **{len(status_counts)}**")
                
                st.markdown("---")
                
                # Row 2: Advanced Statistical Charts with Insights
                st.markdown("### 📈 Statistical Analysis & Insights")
                adv_col1, adv_col2 = st.columns(2)
                
                with adv_col1:
                    if 'Age' in filtered_df.columns:
                        fig4 = px.histogram(filtered_df, x='Age', nbins=20,
                                            title="📊 Age Distribution Histogram",
                                            color_discrete_sequence=['#667eea'], 
                                            marginal="box", text_auto=True)
                        st.plotly_chart(fig4, use_container_width=True)
                        
                        # Age statistics
                        age_data = filtered_df['Age'].dropna()
                        if not age_data.empty:
                            mean_age = age_data.mean()
                            median_age = age_data.median()
                            std_age = age_data.std()
                            min_age = age_data.min()
                            max_age = age_data.max()
                            
                            st.markdown(f"**Age Statistics:**")
                            st.markdown(f"- Mean: **{mean_age:.1f} years**")
                            st.markdown(f"- Median: **{median_age:.1f} years**")
                            st.markdown(f"- Std Dev: **{std_age:.1f} years**")
                            st.markdown(f"- Range: **{min_age:.0f} - {max_age:.0f} years**")
                
                with adv_col2:
                    if 'Family Annual Income' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                        # Filter out NaN values for scatter plot
                        scatter_df = filtered_df.dropna(subset=['Family Annual Income', 'Prequalification Percentage'])
                        if 'Age' in scatter_df.columns:
                            scatter_df = scatter_df.dropna(subset=['Age'])
                        
                        if not scatter_df.empty:
                            fig5 = px.scatter(scatter_df, x='Family Annual Income', y='Prequalification Percentage',
                                                title="💰 Income vs. Merit Score",
                                                color='Gender' if 'Gender' in scatter_df.columns else None,
                                                size='Age' if 'Age' in scatter_df.columns else None,
                                                hover_data=['Programme Name'] if 'Programme Name' in scatter_df.columns else None,
                                                trendline="ols" if len(scatter_df) > 2 else None)  # Add trendline
                            st.plotly_chart(fig5, use_container_width=True)
                            
                            # Correlation analysis
                            corr_coef = scatter_df['Family Annual Income'].corr(scatter_df['Prequalification Percentage'])
                            st.markdown(f"**Relationship Analysis:**")
                            st.markdown(f"- Correlation coefficient: **{corr_coef:.3f}**")
                            
                            if abs(corr_coef) > 0.5:
                                st.success(f"✅ Strong {'positive' if corr_coef > 0 else 'negative'} relationship detected")
                            elif abs(corr_coef) > 0.3:
                                st.info(f"ℹ️ Moderate {'positive' if corr_coef > 0 else 'negative'} relationship detected")
                            else:
                                st.warning(f"⚠️ Weak relationship (|r| < 0.3)")
                
                st.markdown("---")
                
                # Row 3: Enhanced Box Plots with Statistical Tests
                st.markdown("### 📦 Distribution Analysis with Statistical Tests")
                box_col1, box_col2 = st.columns(2)
                
                with box_col1:
                    if 'Prequalification Percentage' in filtered_df.columns and 'Category' in filtered_df.columns:
                        box_df1 = filtered_df.dropna(subset=['Prequalification Percentage', 'Category'])
                        if not box_df1.empty:
                            fig_box1 = px.box(box_df1, x='Category', y='Prequalification Percentage',
                                             title="📊 Score Distribution by Category",
                                             color='Category', points="all")
                            st.plotly_chart(fig_box1, use_container_width=True)
                            
                            # ANOVA test for significant differences between categories
                            categories = box_df1['Category'].unique()
                            if len(categories) >= 2:
                                try:
                                    # Prepare data for ANOVA
                                    groups = [box_df1[box_df1['Category'] == cat]['Prequalification Percentage'] for cat in categories[:5]]  # Limit to first 5 categories
                                    groups = [group for group in groups if len(group) >= 5]  # Only groups with sufficient data
                                    
                                    if len(groups) >= 2:
                                        f_stat, p_val = stats.f_oneway(*groups)
                                        st.markdown(f"**Statistical Test Results (ANOVA):**")
                                        st.markdown(f"- F-statistic: **{f_stat:.3f}**")
                                        st.markdown(f"- p-value: **{p_val:.3f}**")
                                        
                                        if p_val < 0.05:
                                            st.success(f"✅ Significant differences between categories (p < 0.05)")
                                        else:
                                            st.info(f"ℹ️ No significant differences between categories (p ≥ 0.05)")
                                except Exception as e:
                                    st.warning(f"Could not perform statistical test: {str(e)}")
                
                with box_col2:
                    if 'Family Annual Income' in filtered_df.columns and 'Program Level' in filtered_df.columns:
                        box_df2 = filtered_df.dropna(subset=['Family Annual Income', 'Program Level'])
                        if not box_df2.empty:
                            fig_box2 = px.box(box_df2, x='Program Level', y='Family Annual Income',
                                             title="💵 Income Distribution by Level",
                                             color='Program Level', points="outliers")
                            st.plotly_chart(fig_box2, use_container_width=True)
                            
                            # Income disparity analysis
                            level_means = box_df2.groupby('Program Level')['Family Annual Income'].mean().sort_values(ascending=False)
                            if len(level_means) >= 2:
                                highest_level = level_means.index[0]
                                lowest_level = level_means.index[-1]
                                income_diff = level_means.iloc[0] - level_means.iloc[-1]
                                income_ratio = level_means.iloc[0] / level_means.iloc[-1] if level_means.iloc[-1] > 0 else float('inf')
                                
                                st.markdown(f"**Income Disparity Analysis:**")
                                st.markdown(f"- Highest avg income: **{highest_level}** (₹{level_means.iloc[0]:,.0f})")
                                st.markdown(f"- Lowest avg income: **{lowest_level}** (₹{level_means.iloc[-1]:,.0f})")
                                st.markdown(f"- Difference: **₹{income_diff:,.0f}**")
                                st.markdown(f"- Ratio: **{income_ratio:.1f}:1**")
                
                st.markdown("---")
                
                # Row 4: Enhanced Violin Plots with Density Analysis
                st.markdown("### 🎻 Detailed Distributions & Density Analysis")
                violin_col1, violin_col2 = st.columns(2)
                
                with violin_col1:
                    if 'Age' in filtered_df.columns and 'Gender' in filtered_df.columns:
                        violin_df1 = filtered_df.dropna(subset=['Age', 'Gender'])
                        if not violin_df1.empty:
                            fig_violin1 = px.violin(violin_df1, x='Gender', y='Age',
                                                   title="👤 Age Distribution by Gender",
                                                   box=True, points="all", color='Gender')
                            st.plotly_chart(fig_violin1, use_container_width=True)
                            
                            # Gender-based age analysis
                            gender_stats = violin_df1.groupby('Gender')['Age'].agg(['mean', 'std', 'median']).round(1)
                            st.markdown(f"**Gender-Based Age Analysis:**")
                            st.dataframe(gender_stats)
                
                with violin_col2:
                    if 'Prequalification Percentage' in filtered_df.columns and 'Religion' in filtered_df.columns:
                        violin_df2 = filtered_df.dropna(subset=['Prequalification Percentage', 'Religion'])
                        if not violin_df2.empty:
                            fig_violin2 = px.violin(violin_df2, x='Religion', y='Prequalification Percentage',
                                                   title="📖 Score by Religion",
                                                   box=True, color='Religion')
                            st.plotly_chart(fig_violin2, use_container_width=True)
                            
                            # Religion-based performance analysis
                            religion_stats = violin_df2.groupby('Religion')['Prequalification Percentage'].agg(['mean', 'std', 'count']).round(1)
                            religion_stats = religion_stats[religion_stats['count'] >= 5]  # Only religions with sufficient data
                            religion_stats = religion_stats.sort_values('mean', ascending=False)
                            
                            if not religion_stats.empty:
                                st.markdown(f"**Religion-Based Performance (Top Groups):**")
                                st.dataframe(religion_stats.head(3))
                                
                                top_religion = religion_stats.index[0]
                                bottom_religion = religion_stats.index[-1]
                                performance_gap = religion_stats.iloc[0]['mean'] - religion_stats.iloc[-1]['mean']
                                
                                st.markdown(f"**Performance Gap Analysis:**")
                                st.markdown(f"- Highest avg score: **{top_religion}** ({religion_stats.iloc[0]['mean']:.1f}%)")
                                st.markdown(f"- Lowest avg score: **{bottom_religion}** ({religion_stats.iloc[-1]['mean']:.1f}%)")
                                st.markdown(f"- Gap: **{performance_gap:.1f} percentage points**")
                
                st.markdown("---")
                
                # Row 5: Enhanced Hierarchical Visualizations
                st.markdown("### 🌟 Hierarchical & Multi-dimensional Analysis")
                hier_col1, hier_col2 = st.columns(2)
                
                with hier_col1:
                    if all(col in filtered_df.columns for col in ['Program Level', 'Category']):
                        sunburst_df = filtered_df.copy()
                        sunburst_df['Program Level'] = sunburst_df['Program Level'].fillna('Unknown')
                        sunburst_df['Category'] = sunburst_df['Category'].fillna('Unknown')
                        
                        fig_sun = px.sunburst(sunburst_df, 
                                            path=['Program Level', 'Category'], 
                                            title="☀️ Sunburst: Level → Category",
                                            color='Program Level',
                                            color_discrete_sequence=px.colors.qualitative.Pastel)
                        st.plotly_chart(fig_sun, use_container_width=True)
                        
                        # Hierarchical insights
                        level_category_counts = sunburst_df.groupby(['Program Level', 'Category']).size().reset_index(name='Count')
                        top_combination = level_category_counts.loc[level_category_counts['Count'].idxmax()] if not level_category_counts.empty else None
                        
                        if top_combination is not None:
                            st.markdown(f"**Hierarchical Insights:**")
                            st.markdown(f"- Most common combination: **{top_combination['Program Level']} → {top_combination['Category']}** ({top_combination['Count']} students)")
                            
                            # Diversity measure
                            unique_combinations = len(level_category_counts)
                            st.markdown(f"- Unique combinations: **{unique_combinations}**")
                
                with hier_col2:
                    if 'Programme Name' in filtered_df.columns:
                        prog_counts = filtered_df['Programme Name'].value_counts().head(15).reset_index()
                        prog_counts.columns = ['Programme', 'Count']
                        fig_tree = px.treemap(prog_counts, path=['Programme'], values='Count',
                                             title="🗺️ Treemap: Top 15 Programmes",
                                             color='Count', color_continuous_scale='Viridis')
                        st.plotly_chart(fig_tree, use_container_width=True)
                        
                        # Programme concentration analysis
                        total_students = prog_counts['Count'].sum()
                        top_5_share = prog_counts.head(5)['Count'].sum() / total_students * 100 if total_students > 0 else 0
                        
                        st.markdown(f"**Programme Concentration:**")
                        st.markdown(f"- Top 5 programmes hold **{top_5_share:.1f}%** of students")
                        
                        if top_5_share > 50:
                            st.warning(f"⚠️ High concentration risk - top programmes dominate")
                        elif top_5_share > 30:
                            st.info(f"ℹ️ Moderate programme concentration")
                        else:
                            st.success(f"✅ Good programme diversity")
                
                st.markdown("---")
                
                # Row 6: Enhanced Heatmap Correlation with Insights
                st.markdown("### 🔥 Correlation Analysis & Feature Relationships")
                numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_cols) >= 2:
                    corr_matrix = filtered_df[numeric_cols].corr()
                    fig_heat = px.imshow(corr_matrix, 
                                        title="🔥 Numeric Features Correlation Matrix",
                                        color_continuous_scale='RdBu_r',
                                        text_auto='.2f', aspect="auto")
                    st.plotly_chart(fig_heat, use_container_width=True)
                    
                    # Correlation insights
                    st.markdown(f"**Key Correlation Insights:**")
                    
                    # Find strongest correlations
                    corr_pairs = []
                    for i in range(len(corr_matrix.columns)):
                        for j in range(i+1, len(corr_matrix.columns)):
                            corr_val = corr_matrix.iloc[i, j]
                            if abs(corr_val) > 0.3:  # Only show moderate to strong correlations
                                corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
                    
                    if corr_pairs:
                        corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                        
                        # Show top positive and negative correlations
                        positive_corrs = [pair for pair in corr_pairs if pair[2] > 0][:3]
                        negative_corrs = [pair for pair in corr_pairs if pair[2] < 0][:3]
                        
                        if positive_corrs:
                            st.markdown(f"**Strongest Positive Correlations:**")
                            for col1, col2, corr_val in positive_corrs:
                                st.markdown(f"- **{col1}** ↔ **{col2}**: {corr_val:.2f}")
                        
                        if negative_corrs:
                            st.markdown(f"**Strongest Negative Correlations:**")
                            for col1, col2, corr_val in negative_corrs:
                                st.markdown(f"- **{col1}** ↔ **{col2}**: {corr_val:.2f}")
                        
                        # Multicollinearity warning
                        high_corrs = [pair for pair in corr_pairs if abs(pair[2]) > 0.8]
                        if high_corrs:
                            st.warning(f"⚠️ High correlations detected (>0.8) - potential multicollinearity issues")
                    else:
                        st.info(f"ℹ️ No strong correlations detected (|r| > 0.3)")
                else:
                    st.info("Need at least 2 numeric columns for correlation analysis")

            else:
                st.info("No data available for KPI analysis.")

        with tab3:
            st.header("👥 Demographics Analysis")
            if not filtered_df.empty:
                # Row 1: Enhanced Age Analysis
                st.markdown("### 📊 Age Demographics & Statistical Insights")
                age_col1, age_col2, age_col3 = st.columns(3)
                
                with age_col1:
                    if 'Age' in filtered_df.columns:
                        fig_age = px.histogram(filtered_df, x='Age', nbins=25,
                                              title="📈 Age Distribution",
                                              marginal="rug", color_discrete_sequence=['#667eea'])
                        st.plotly_chart(fig_age, use_container_width=True)
                        
                        # Age statistics
                        age_data = filtered_df['Age'].dropna()
                        if not age_data.empty:
                            mean_age = age_data.mean()
                            median_age = age_data.median()
                            std_age = age_data.std()
                            min_age = age_data.min()
                            max_age = age_data.max()
                            
                            st.markdown(f"**Age Summary:**")
                            st.markdown(f"- Mean: **{mean_age:.1f} years**")
                            st.markdown(f"- Median: **{median_age:.1f} years**")
                            st.markdown(f"- Std Dev: **{std_age:.1f} years**")
                            st.markdown(f"- Range: **{min_age:.0f}-{max_age:.0f} years**")
                
                with age_col2:
                    if 'Age' in filtered_df.columns and 'Gender' in filtered_df.columns:
                        fig_age_gender = px.histogram(filtered_df, x='Age', color='Gender',
                                                      title="👫 Age by Gender",
                                                      barmode='overlay', nbins=20, opacity=0.7)
                        st.plotly_chart(fig_age_gender, use_container_width=True)
                        
                        # Gender-based age comparison
                        age_gender_stats = filtered_df.groupby('Gender')['Age'].agg(['mean', 'std']).round(1)
                        st.markdown(f"**Gender-Based Age Comparison:**")
                        st.dataframe(age_gender_stats)
                
                with age_col3:
                    if 'Age' in filtered_df.columns:
                        # Age group analysis
                        age_groups = pd.cut(filtered_df['Age'], bins=[0, 18, 25, 35, 50, 100], 
                                          labels=['<18', '18-25', '26-35', '36-50', '50+'])
                        age_group_counts = age_groups.value_counts()
                        
                        fig_age_groups = px.pie(values=age_group_counts.values, names=age_group_counts.index,
                                              title="🎂 Age Group Distribution",
                                              color_discrete_sequence=px.colors.qualitative.Bold)
                        fig_age_groups.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig_age_groups, use_container_width=True)
                        
                        # Dominant age group
                        if not age_group_counts.empty:
                            dominant_group = age_group_counts.index[0]
                            dominant_pct = age_group_counts.iloc[0] / age_group_counts.sum() * 100
                            st.markdown(f"**Dominant Age Group:** {dominant_group} (**{dominant_pct:.1f}%**)")
                
                st.markdown("---")
                
                # Row 2: Enhanced Category Analysis
                st.markdown("### 🏷️ Category Demographics & Equity Analysis")
                cat_col1, cat_col2, cat_col3 = st.columns(3)
                
                with cat_col1:
                    if 'Category' in filtered_df.columns:
                        category_counts = filtered_df['Category'].value_counts()
                        fig_cat = px.bar(x=category_counts.index, y=category_counts.values,
                                        labels={'x': 'Category', 'y': 'Count'},
                                        title="📊 Distribution by Category",
                                        text_auto=True, color=category_counts.values,
                                        color_continuous_scale='Teal')
                        st.plotly_chart(fig_cat, use_container_width=True)
                        
                        # Category diversity index
                        total_students = category_counts.sum()
                        diversity_index = len(category_counts) / total_students * 100 if total_students > 0 else 0
                        st.markdown(f"**Category Insights:**")
                        st.markdown(f"- Total categories: **{len(category_counts)}**")
                        st.markdown(f"- Dominant category: **{category_counts.index[0]}** ({category_counts.iloc[0]/total_students*100:.1f}%)")
                        st.markdown(f"- Diversity index: **{diversity_index:.1f}**")
                
                with cat_col2:
                    if 'Category' in filtered_df.columns and 'Gender' in filtered_df.columns:
                        cat_gender = filtered_df.groupby(['Category', 'Gender']).size().reset_index(name='Count')
                        fig_cat_gender = px.bar(cat_gender, x='Category', y='Count', color='Gender',
                                               title="👥 Category by Gender",
                                               barmode='group', text_auto=True)
                        st.plotly_chart(fig_cat_gender, use_container_width=True)
                        
                        # Gender balance by category
                        category_gender_balance = filtered_df.groupby(['Category', 'Gender']).size().unstack(fill_value=0)
                        category_gender_ratios = category_gender_balance.div(category_gender_balance.sum(axis=1), axis=0) * 100
                        
                        st.markdown(f"**Gender Balance by Category:**")
                        for category in category_gender_ratios.index:
                            male_pct = category_gender_ratios.loc[category, 'Male'] if 'Male' in category_gender_ratios.columns else 0
                            female_pct = category_gender_ratios.loc[category, 'Female'] if 'Female' in category_gender_ratios.columns else 0
                            st.markdown(f"- {category}: M:{male_pct:.0f}% F:{female_pct:.0f}%")
                
                with cat_col3:
                    if 'Category' in filtered_df.columns and 'Program Level' in filtered_df.columns:
                        cat_level = filtered_df.groupby(['Category', 'Program Level']).size().reset_index(name='Count')
                        fig_cat_level = px.bar(cat_level, x='Category', y='Count', color='Program Level',
                                              title="📚 Category by Program Level",
                                              barmode='stack', text_auto=True)
                        st.plotly_chart(fig_cat_level, use_container_width=True)
                        
                        # Category-program preferences
                        category_preferences = filtered_df.groupby(['Category', 'Program Level']).size().unstack(fill_value=0)
                        for category in category_preferences.index:
                            preferred_level = category_preferences.loc[category].idxmax()
                            preference_pct = category_preferences.loc[category, preferred_level] / category_preferences.loc[category].sum() * 100
                            st.markdown(f"- {category}: Prefers **{preferred_level}** ({preference_pct:.0f}%)")
                
                st.markdown("---")
                
                # Row 3: Enhanced Religion Analysis
                st.markdown("### 🕌 Religion Demographics & Cultural Insights")
                rel_col1, rel_col2, rel_col3 = st.columns(3)
                
                with rel_col1:
                    if 'Religion' in filtered_df.columns:
                        religion_counts = filtered_df['Religion'].value_counts()
                        fig_rel = px.pie(values=religion_counts.values, names=religion_counts.index,
                                        title="📖 Distribution by Religion", hole=0.4,
                                        color_discrete_sequence=px.colors.qualitative.Vivid)
                        fig_rel.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig_rel, use_container_width=True)
                        
                        # Religious diversity
                        total_religious = religion_counts.sum()
                        dominant_religion = religion_counts.index[0] if not religion_counts.empty else "N/A"
                        dominant_religion_pct = (religion_counts.iloc[0] / total_religious * 100) if not religion_counts.empty and total_religious > 0 else 0
                        
                        st.markdown(f"**Religious Composition:**")
                        st.markdown(f"- Dominant religion: **{dominant_religion}** ({dominant_religion_pct:.1f}%)")
                        st.markdown(f"- Religious groups: **{len(religion_counts)}**")
                
                with rel_col2:
                    if 'Religion' in filtered_df.columns and 'Program Level' in filtered_df.columns:
                        rel_prog = filtered_df.groupby(['Religion', 'Program Level']).size().reset_index(name='Count')
                        fig_rel_prog = px.bar(rel_prog, x='Religion', y='Count', color='Program Level',
                                             title="📚 Religion by Program Level",
                                             barmode='stack', text_auto=True)
                        st.plotly_chart(fig_rel_prog, use_container_width=True)
                        
                        # Religious program preferences
                        religion_program_prefs = filtered_df.groupby(['Religion', 'Program Level']).size().unstack(fill_value=0)
                        for religion in religion_program_prefs.index:
                            preferred_program = religion_program_prefs.loc[religion].idxmax()
                            preference_pct = religion_program_prefs.loc[religion, preferred_program] / religion_program_prefs.loc[religion].sum() * 100
                            st.markdown(f"- {religion}: Prefers **{preferred_program}** ({preference_pct:.0f}%)")
                
                with rel_col3:
                    if 'Religion' in filtered_df.columns and 'Category' in filtered_df.columns:
                        rel_cat = filtered_df.groupby(['Religion', 'Category']).size().reset_index(name='Count')
                        fig_rel_cat = px.bar(rel_cat, x='Religion', y='Count', color='Category',
                                            title="🏷️ Religion by Category",
                                            barmode='stack', text_auto=True)
                        fig_rel_cat.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_rel_cat, use_container_width=True)
                        
                        # Religious-category intersections
                        religion_category_intersections = filtered_df.groupby(['Religion', 'Category']).size().unstack(fill_value=0)
                        st.markdown(f"**Key Religious-Category Intersections:**")
                        for religion in religion_category_intersections.index[:3]:  # Top 3 religions
                            dominant_category = religion_category_intersections.loc[religion].idxmax()
                            category_pct = religion_category_intersections.loc[religion, dominant_category] / religion_category_intersections.loc[religion].sum() * 100
                            st.markdown(f"- {religion}: Mostly **{dominant_category}** ({category_pct:.0f}%)")
                
                st.markdown("---")
                
                # Row 3b: Academic Performance Deep Dive
                st.markdown("### 🎓 Academic Performance Analysis")
                acad_col1, acad_col2 = st.columns(2)
                
                with acad_col1:
                    if 'Prequalification Percentage' in filtered_df.columns and 'Programme Name' in filtered_df.columns:
                        # Top Programs by Average Merit
                        prog_merit = filtered_df.groupby('Programme Name')['Prequalification Percentage'].mean().sort_values(ascending=True).tail(10)
                        
                        fig_merit = px.bar(prog_merit, x='Prequalification Percentage', y=prog_merit.index,
                                         title="🏅 Top 10 Programs by Avg. Merit Score",
                                         orientation='h',
                                         labels={'Prequalification Percentage': 'Avg. Merit Score (%)', 'Programme Name': ''},
                                         color='Prequalification Percentage',
                                         color_continuous_scale='Viridis')
                        st.plotly_chart(fig_merit, use_container_width=True)
                        
                with acad_col2:
                    if 'Gender' in filtered_df.columns and 'College' in filtered_df.columns:
                         # Gender Parity Index per College
                         gender_college = filtered_df.groupby(['College', 'Gender']).size().unstack(fill_value=0)
                         # Calculate Ratio: Female / Male (Standard GPI)
                         if 'Female' in gender_college.columns and 'Male' in gender_college.columns:
                             gender_college['GPI'] = gender_college['Female'] / gender_college['Male'].replace(0, 1) # avoid div by zero
                             
                             # Plot diverging bar for Gender Balance
                             # We can visualize the GPI
                             top_gpi = gender_college['GPI'].sort_values().tail(10)
                             
                             fig_gpi = px.stem(top_gpi, y=top_gpi.index, x='GPI',
                                              title="⚖️ Gender Parity Index (GPI) by College",
                                              labels={'GPI': 'GPI (Female/Male Ratio)', 'College': ''},
                                              color_discrete_sequence=['#605DEC'])
                             # Add reference line at GPI = 1
                             fig_gpi.add_vline(x=1, line_dash="dash", line_color="green", annotation_text="Parity (1.0)")
                             st.plotly_chart(fig_gpi, use_container_width=True)
                         else:
                             st.info("Insufficient gender data for GPI analysis.")
                st.markdown("### 🌍 Geographic Distribution & Regional Insights")
                geo_col1, geo_col2, geo_col3 = st.columns(3)
                
                with geo_col1:
                    if 'erp20may_State' in filtered_df.columns:
                        state_counts = filtered_df['erp20may_State'].value_counts().head(15)
                        fig_state = px.bar(state_counts, orientation='h',
                                          title="🗺️ Top 15 States",
                                          text_auto=True, color=state_counts.values,
                                          color_continuous_scale='Viridis')
                        fig_state.update_layout(yaxis_title="", xaxis_title="Count")
                        st.plotly_chart(fig_state, use_container_width=True)
                        
                        # Geographic concentration
                        total_geographic = state_counts.sum()
                        top_3_states = state_counts.head(3).sum()
                        concentration_pct = top_3_states / total_geographic * 100 if total_geographic > 0 else 0
                        
                        st.markdown(f"**Geographic Insights:**")
                        st.markdown(f"- Top state: **{state_counts.index[0]}** ({state_counts.iloc[0]/total_geographic*100:.1f}%)")
                        st.markdown(f"- Top 3 states hold: **{concentration_pct:.1f}%** of students")
                        
                        if concentration_pct > 50:
                            st.warning(f"⚠️ High geographic concentration - consider expanding outreach")
                
                with geo_col2:
                    if 'erp20may_State' in filtered_df.columns and 'Category' in filtered_df.columns:
                        top_states = filtered_df['erp20may_State'].value_counts().head(10).index
                        state_cat_df = filtered_df[filtered_df['erp20may_State'].isin(top_states)]
                        state_cat = state_cat_df.groupby(['erp20may_State', 'Category']).size().reset_index(name='Count')
                        fig_state_cat = px.bar(state_cat, x='erp20may_State', y='Count', color='Category',
                                              title="🏷️ Top States by Category",
                                              barmode='stack')
                        fig_state_cat.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_state_cat, use_container_width=True)
                        
                        # State-category diversity
                        state_category_diversity = state_cat_df.groupby('erp20may_State')['Category'].nunique()
                        avg_diversity = state_category_diversity.mean()
                        st.markdown(f"**Regional Diversity:**")
                        st.markdown(f"- Avg categories per state: **{avg_diversity:.1f}**")
                        most_diverse_state = state_category_diversity.idxmax()
                        st.markdown(f"- Most diverse state: **{most_diverse_state}** ({state_category_diversity[most_diverse_state]} categories)")
                
                with geo_col3:
                    if 'erp20may_State' in filtered_df.columns and 'Programme Name' in filtered_df.columns:
                        top_states = filtered_df['erp20may_State'].value_counts().head(8).index
                        state_prog_df = filtered_df[filtered_df['erp20may_State'].isin(top_states)]
                        state_prog = state_prog_df.groupby(['erp20may_State', 'Programme Name']).size().reset_index(name='Count')
                        fig_state_prog = px.bar(state_prog, x='erp20may_State', y='Count', color='Programme Name',
                                               title="🎓 Top States by Programme",
                                               barmode='stack')
                        fig_state_prog.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_state_prog, use_container_width=True)
                        
                        # Regional program preferences
                        state_program_prefs = state_prog_df.groupby(['erp20may_State', 'Programme Name']).size().unstack(fill_value=0)
                        st.markdown(f"**Regional Program Preferences:**")
                        for state in state_program_prefs.index[:3]:  # Top 3 states
                            preferred_program = state_program_prefs.loc[state].idxmax()
                            preference_pct = state_program_prefs.loc[state, preferred_program] / state_program_prefs.loc[state].sum() * 100
                            st.markdown(f"- {state}: Prefers **{preferred_program}** ({preference_pct:.0f}%)")
                
                st.markdown("---")
                
                st.markdown("---")
                
                # Row 5: Socio-Economic & Merit Analysis
                st.markdown("### 💰 Socio-Economic & Merit Analysis")
                socio_col1, socio_col2 = st.columns(2)
                
                with socio_col1:
                    if 'Family Annual Income' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                        # Clean data
                        plot_df = filtered_df.dropna(subset=['Family Annual Income', 'Prequalification Percentage'])
                        plot_df['Family Annual Income'] = pd.to_numeric(plot_df['Family Annual Income'], errors='coerce')
                        plot_df['Prequalification Percentage'] = pd.to_numeric(plot_df['Prequalification Percentage'], errors='coerce')
                        plot_df = plot_df.dropna()
                        
                        if not plot_df.empty:
                            fig_scatter = px.scatter(plot_df, x='Prequalification Percentage', y='Family Annual Income',
                                                   color='Category' if 'Category' in plot_df.columns else None,
                                                   title="📉 Income vs Merit Score Correlation",
                                                   hover_data=['Programme Name'] if 'Programme Name' in plot_df.columns else None,
                                                   labels={'Prequalification Percentage': 'Merit Score (%)', 'Family Annual Income': 'Annual Income'},
                                                   color_discrete_sequence=px.colors.qualitative.Bold)
                            st.plotly_chart(fig_scatter, use_container_width=True)
                            
                            # Correlation
                            corr = plot_df['Family Annual Income'].corr(plot_df['Prequalification Percentage'])
                            st.markdown(f"**Correlation:** {corr:.3f} (Income vs Merit)")
                
                with socio_col2:
                    if 'Category' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                        fig_box = px.box(filtered_df, x='Category', y='Prequalification Percentage',
                                       color='Category',
                                       title="📦 Merit Score Distribution by Category",
                                       labels={'Prequalification Percentage': 'Merit Score (%)'},
                                       color_discrete_sequence=px.colors.qualitative.Bold)
                        st.plotly_chart(fig_box, use_container_width=True)

                # Row 6: Enhanced Multi-dimensional Analysis
                st.markdown("### 🔬 Multi-Dimensional Analysis & Intersectionality")
                multi_col1, multi_col2, multi_col3 = st.columns(3)
                
                with multi_col1:
                    if all(col in filtered_df.columns for col in ['Gender', 'Category', 'Religion']):
                        sunburst_df2 = filtered_df.copy()
                        sunburst_df2['Gender'] = sunburst_df2['Gender'].fillna('Unknown')
                        sunburst_df2['Category'] = sunburst_df2['Category'].fillna('Unknown')
                        sunburst_df2['Religion'] = sunburst_df2['Religion'].fillna('Unknown')
                        
                        fig_sunburst = px.sunburst(sunburst_df2,
                                                  path=['Gender', 'Category', 'Religion'],
                                                  title="☀️ Gender → Category → Religion",
                                                  color='Gender')
                        st.plotly_chart(fig_sunburst, use_container_width=True)
                        
                        # Intersectional insights
                        intersection_counts = sunburst_df2.groupby(['Gender', 'Category', 'Religion']).size()
                        top_intersection = intersection_counts.idxmax() if not intersection_counts.empty else None
                        if top_intersection:
                            st.markdown(f"**Largest Intersection Group:**")
                            st.markdown(f"- **{top_intersection[0]}** → **{top_intersection[1]}** → **{top_intersection[2]}**")
                
                with multi_col2:
                    if 'Age' in filtered_df.columns and 'Category' in filtered_df.columns:
                        strip_df = filtered_df.dropna(subset=['Age', 'Category'])
                        if not strip_df.empty:
                            fig_strip = px.strip(strip_df, x='Category', y='Age',
                                                title="📊 Age Distribution Across Categories",
                                                color='Category')
                            st.plotly_chart(fig_strip, use_container_width=True)
                            
                            # Category-based age analysis
                            category_ages = strip_df.groupby('Category')['Age'].agg(['mean', 'std']).round(1)
                            st.markdown(f"**Age by Category:**")
                            st.dataframe(category_ages)
                
                with multi_col3:
                    if all(col in filtered_df.columns for col in ['erp20may_State', 'Category', 'Gender']):
                        # Three-way demographic analysis
                        three_way_df = filtered_df.dropna(subset=['erp20may_State', 'Category', 'Gender'])
                        if not three_way_df.empty:
                            three_way_counts = three_way_df.groupby(['erp20may_State', 'Category', 'Gender']).size().reset_index(name='Count')
                            three_way_counts = three_way_counts.nlargest(15, 'Count')  # Top 15 combinations
                            
                            fig_3d = px.bar(three_way_counts, x='erp20may_State', y='Count', color='Category',
                                           pattern_shape='Gender', title="立体📊 State-Category-Gender Analysis",
                                           barmode='group')
                            fig_3d.update_layout(xaxis_tickangle=-45)
                            st.plotly_chart(fig_3d, use_container_width=True)
                            
                            # Key demographic combinations
                            top_combinations = three_way_counts.nlargest(3, 'Count')
                            st.markdown(f"**Key Demographic Combinations:**")
                            for idx, row in top_combinations.iterrows():
                                st.markdown(f"- {row['erp20may_State']} → {row['Category']} → {row['Gender']}: **{row['Count']}** students")
                
                # Advanced Demographic Profiling
                st.markdown("---")
                st.markdown("### 🎯 Advanced Demographic Profiling")
                
                # Create demographic segments
                if all(col in filtered_df.columns for col in ['Age', 'Gender', 'Category', 'erp20may_State']):
                    # Age segmentation
                    filtered_df['Age_Segment'] = pd.cut(filtered_df['Age'], 
                                                       bins=[0, 22, 28, 35, 100], 
                                                       labels=['Young Adult', 'Early Career', 'Mid-Career', 'Experienced'])
                    
                    # Geographic segmentation
                    state_counts = filtered_df['erp20may_State'].value_counts()
                    top_states = state_counts.head(5).index
                    filtered_df['Geo_Segment'] = filtered_df['erp20may_State'].apply(
                        lambda x: 'Top Region' if x in top_states else 'Other Region')
                    
                    # Create comprehensive demographic profile
                    demographic_profile = filtered_df.groupby(['Age_Segment', 'Gender', 'Category', 'Geo_Segment']).size().reset_index(name='Count')
                    demographic_profile = demographic_profile.nlargest(10, 'Count')
                    
                    st.markdown(f"**Top Demographic Profiles:**")
                    for idx, row in demographic_profile.iterrows():
                        profile_desc = f"{row['Age_Segment']}, {row['Gender']}, {row['Category']}, {row['Geo_Segment']}"
                        st.markdown(f"- **{profile_desc}**: {row['Count']} students")
                    
                    # Diversity metrics
                    total_profiles = len(demographic_profile)
                    st.markdown(f"**Profile Diversity:** {total_profiles} distinct demographic combinations identified")
                    
                    if total_profiles > 20:
                        st.success(f"✅ High demographic diversity - broad audience reach")
                    elif total_profiles > 10:
                        st.info(f"ℹ️ Moderate demographic diversity")
                    else:
                        st.warning(f"⚠️ Limited demographic diversity - consider targeted outreach")
                
                # Additional Advanced Analysis
                st.markdown("---")
                st.markdown("### 📊 Additional Advanced Analytics")
                
                # Parallel Coordinates Plot for Multi-dimensional Analysis
                if all(col in filtered_df.columns for col in ['Age', 'Family Annual Income', 'Prequalification Percentage', 'Category']):
                    # Sample data for performance (Plotly parallel coordinates can be heavy)
                    parallel_df = filtered_df[[col for col in ['Age', 'Family Annual Income', 'Prequalification Percentage', 'Category'] if col in filtered_df.columns]].dropna().head(100)
                    if not parallel_df.empty and len(parallel_df) > 5:
                        # Normalize numeric columns for better visualization
                        numeric_cols = parallel_df.select_dtypes(include=[np.number]).columns
                        for col in numeric_cols:
                            if parallel_df[col].std() > 0:  # Avoid division by zero
                                parallel_df[f'{col}_norm'] = (parallel_df[col] - parallel_df[col].min()) / (parallel_df[col].max() - parallel_df[col].min())
                            else:
                                parallel_df[f'{col}_norm'] = 0
                        
                        # Create dimensions for parallel coordinates
                        dimensions = []
                        for col in numeric_cols:
                            dimensions.append(dict(label=col.replace('_', ' '), values=parallel_df[f'{col}_norm']))
                        
                        if 'Category' in parallel_df.columns:
                            dimensions.append(dict(label='Category', values=parallel_df['Category']))
                        
                        fig_parallel = go.Figure(data=go.Parcoords(
                            line=dict(color=parallel_df['Prequalification Percentage'] if 'Prequalification Percentage' in parallel_df.columns else None,
                                     colorscale='Viridis',
                                     showscale=True),
                            dimensions=dimensions
                        ))
                        fig_parallel.update_layout(title="ParallelGrouping: Multi-dimensional Student Profile Analysis")
                        st.plotly_chart(fig_parallel, use_container_width=True)
                        
                        st.markdown("**ParallelGrouping Analysis:** This visualization shows relationships between multiple variables simultaneously. Each line represents a student profile.")
                
                # Radar Chart for Comparative Analysis
                if all(col in filtered_df.columns for col in ['Family Annual Income', 'Prequalification Percentage', 'Age']):
                    # Group by category and calculate averages
                    if 'Category' in filtered_df.columns:
                        category_averages = filtered_df.groupby('Category')[['Family Annual Income', 'Prequalification Percentage', 'Age']].mean().reset_index()
                        
                        if len(category_averages) >= 2:  # Need at least 2 categories for comparison
                            fig_radar = go.Figure()
                            
                            for idx, row in category_averages.iterrows():
                                fig_radar.add_trace(go.Scatterpolar(
                                    r=[row['Family Annual Income']/100000,  # Normalize for better visualization
                                       row['Prequalification Percentage']/10,
                                       row['Age']/10],
                                    theta=['Income (Lakh)', 'Merit (%)', 'Age (Decades)'],
                                    fill='toself',
                                    name=row['Category']
                                ))
                            
                            fig_radar.update_layout(
                                polar=dict(
                                    radialaxis=dict(
                                        visible=True,
                                        range=[0, max([
                                            category_averages['Family Annual Income'].max()/100000,
                                            category_averages['Prequalification Percentage'].max()/10,
                                            category_averages['Age'].max()/10
                                        ])]
                                    )),
                                showlegend=True,
                                title="🎯 Category Comparison: Income vs Merit vs Age"
                            )
                            st.plotly_chart(fig_radar, use_container_width=True)
                            
                            st.markdown("**Radar Chart Analysis:** This visualization compares categories across multiple dimensions. Distance from center represents magnitude.")
                
                # Scatter Matrix for Correlation Analysis
                numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_cols) >= 3:
                    # Limit to first 5 numeric columns for readability
                    selected_cols = numeric_cols[:5]
                    scatter_matrix_df = filtered_df[selected_cols].dropna()
                    
                    if len(scatter_matrix_df) > 10:  # Need sufficient data points
                        fig_splom = go.Figure(data=go.Splom(
                            dimensions=[dict(label=col, values=scatter_matrix_df[col]) for col in selected_cols],
                            diagonal_visible=False,
                            showupperhalf=False,
                            marker=dict(
                                color=filtered_df['Prequalification Percentage'] if 'Prequalification Percentage' in filtered_df.columns else None,
                                colorscale='Viridis',
                                showscale=True,
                                line_color='white',
                                line_width=0.5
                            )
                        ))
                        fig_splom.update_layout(
                            title="🌀 Scatter Matrix: Variable Relationships",
                            width=800,
                            height=800
                        )
                        st.plotly_chart(fig_splom, use_container_width=True)
                        
                        st.markdown("**Scatter Matrix Analysis:** This grid shows pairwise relationships between variables. Diagonal shows distributions.")
                
                # Enhanced Outlier Detection
                st.markdown("---")
                st.markdown("### 🔍 Enhanced Outlier Detection")
                
                # Outlier detection for numeric columns
                numeric_columns = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_columns) > 0:
                    outlier_col1, outlier_col2 = st.columns(2)
                    
                    with outlier_col1:
                        selected_outlier_column = st.selectbox("Select Column for Outlier Analysis", numeric_columns, key="outlier_col")
                        if selected_outlier_column in filtered_df.columns:
                            # Calculate outliers using IQR method
                            Q1 = filtered_df[selected_outlier_column].quantile(0.25)
                            Q3 = filtered_df[selected_outlier_column].quantile(0.75)
                            IQR = Q3 - Q1
                            lower_bound = Q1 - 1.5 * IQR
                            upper_bound = Q3 + 1.5 * IQR
                            
                            outliers = filtered_df[(filtered_df[selected_outlier_column] < lower_bound) | 
                                                (filtered_df[selected_outlier_column] > upper_bound)]
                            
                            # Visualization
                            fig_outliers = px.box(filtered_df, y=selected_outlier_column, 
                                                title=f"Box Plot: {selected_outlier_column} Outlier Detection",
                                                points="all")
                            st.plotly_chart(fig_outliers, use_container_width=True)
                            
                            # Statistics
                            st.markdown(f"**Outlier Statistics for {selected_outlier_column}:**")
                            st.markdown(f"- Total outliers detected: **{len(outliers)}** ({len(outliers)/len(filtered_df)*100:.1f}% of data)")
                            st.markdown(f"- Lower bound: **{lower_bound:.2f}**")
                            st.markdown(f"- Upper bound: **{upper_bound:.2f}**")
                            st.markdown(f"- IQR: **{IQR:.2f}**")
                    
                    with outlier_col2:
                        # Z-score based outlier detection
                        if selected_outlier_column in filtered_df.columns:
                            # Calculate z-scores
                            z_scores = np.abs(stats.zscore(filtered_df[selected_outlier_column].dropna()))
                            z_threshold = 3  # Standard threshold for outliers
                            z_outliers = z_scores > z_threshold
                            
                            # Visualization
                            fig_zscore = px.histogram(filtered_df, x=selected_outlier_column, 
                                                    title=f"Histogram: {selected_outlier_column} (Z-score Analysis)",
                                                    color=z_scores > z_threshold,
                                                    color_discrete_map={True: '#ef4444', False: '#3b82f6'},
                                                    nbins=30)
                            st.plotly_chart(fig_zscore, use_container_width=True)
                            
                            # Statistics
                            st.markdown(f"**Z-Score Analysis for {selected_outlier_column}:**")
                            st.markdown(f"- Z-score outliers (|z| > 3): **{np.sum(z_outliers)}** ({np.sum(z_outliers)/len(z_scores)*100:.1f}% of data)")
                            st.markdown(f"- Mean z-score: **{np.mean(z_scores):.2f}**")
                            st.markdown(f"- Max z-score: **{np.max(z_scores):.2f}**")
                
                # Data Quality Metrics
                st.markdown("---")
                st.markdown("### 📊 Data Quality Assessment")
                
                # Missing data analysis
                missing_data = filtered_df.isnull().sum()
                missing_data_pct = (missing_data / len(filtered_df)) * 100
                missing_df = pd.DataFrame({
                    'Missing Count': missing_data,
                    'Percentage': missing_data_pct
                }).sort_values('Percentage', ascending=False)
                
                missing_df = missing_df[missing_df['Percentage'] > 0]  # Only show columns with missing data
                
                if not missing_df.empty:
                    fig_missing = px.bar(missing_df, x=missing_df.index, y='Percentage',
                                       title="Missing Data Analysis by Column",
                                       color='Percentage', color_continuous_scale='Reds')
                    fig_missing.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_missing, use_container_width=True)
                    
                    st.markdown("**Data Quality Metrics:**")
                    st.dataframe(missing_df.style.format({'Percentage': "{:.2f}%"}).background_gradient(cmap='Reds'))
                    
                    # Overall data quality score
                    total_cells = filtered_df.size
                    missing_cells = missing_data.sum()
                    data_quality_score = (1 - missing_cells/total_cells) * 100
                    
                    st.metric("Overall Data Quality Score", f"{data_quality_score:.1f}%")
                    
                    if data_quality_score > 90:
                        st.success("✅ Excellent data quality")
                    elif data_quality_score > 75:
                        st.info("ℹ️ Good data quality with minor gaps")
                    else:
                        st.warning("⚠️ Data quality concerns - consider data cleaning")
                else:
                    st.success("✅ No missing data detected - excellent data completeness")
                    st.metric("Overall Data Quality Score", "100.0%")
                
                # Confidence Intervals for Key Metrics
                st.markdown("---")
                st.markdown("### 📊 Confidence Intervals for Key Metrics")
                
                # Calculate confidence intervals for important metrics
                if len(filtered_df) > 30:  # Need sufficient sample size for reliable confidence intervals
                    confidence_col1, confidence_col2 = st.columns(2)
                    
                    with confidence_col1:
                        # Confidence interval for average family income
                        if 'Family Annual Income' in filtered_df.columns:
                            income_data = filtered_df['Family Annual Income'].dropna()
                            if len(income_data) > 0:
                                mean_income = income_data.mean()
                                std_income = income_data.std()
                                n_income = len(income_data)
                                
                                # 95% confidence interval (z = 1.96)
                                z_score = 1.96
                                margin_error = z_score * (std_income / np.sqrt(n_income))
                                ci_lower = mean_income - margin_error
                                ci_upper = mean_income + margin_error
                                
                                st.markdown("**Family Annual Income (95% CI):**")
                                st.metric("Mean Income", f"₹{mean_income:,.0f}")
                                st.markdown(f"**Confidence Interval:** ₹{ci_lower:,.0f} to ₹{ci_upper:,.0f}")
                                st.progress(min(1.0, (ci_upper - ci_lower) / (mean_income * 0.5)))  # Progress bar showing relative uncertainty
                                
                                if (ci_upper - ci_lower) / mean_income < 0.3:
                                    st.success("✅ Narrow confidence interval - high precision estimate")
                                else:
                                    st.info("ℹ️ Wide confidence interval - larger sample size recommended for better precision")
                    
                    with confidence_col2:
                        # Confidence interval for average prequalification percentage
                        if 'Prequalification Percentage' in filtered_df.columns:
                            score_data = filtered_df['Prequalification Percentage'].dropna()
                            if len(score_data) > 0:
                                mean_score = score_data.mean()
                                std_score = score_data.std()
                                n_score = len(score_data)
                                
                                # 95% confidence interval (z = 1.96)
                                z_score = 1.96
                                margin_error = z_score * (std_score / np.sqrt(n_score))
                                ci_lower = mean_score - margin_error
                                ci_upper = mean_score + margin_error
                                
                                st.markdown("**Prequalification Score (95% CI):**")
                                st.metric("Mean Score", f"{mean_score:.1f}%")
                                st.markdown(f"**Confidence Interval:** {ci_lower:.1f}% to {ci_upper:.1f}%")
                                st.progress(min(1.0, (ci_upper - ci_lower) / 20))  # Progress bar showing relative uncertainty
                                
                                if (ci_upper - ci_lower) < 5:
                                    st.success("✅ Narrow confidence interval - high precision estimate")
                                else:
                                    st.info("ℹ️ Wide confidence interval - larger sample size recommended for better precision")
                    
                    # Confidence interval for admission rate
                    total_admissions = len(filtered_df)
                    if 'Student Status' in filtered_df.columns and total_admissions > 0:
                        active_admissions = len(filtered_df[filtered_df['Student Status'] == 'Active'])
                        admission_rate = (active_admissions / total_admissions) * 100
                        
                        # For proportions, use Wilson score interval for better accuracy
                        z = 1.96  # 95% confidence
                        n = total_admissions
                        p = admission_rate / 100
                        
                        denominator = 1 + z*z/n
                        centre_adjusted_probability = (p + z*z/(2*n)) / denominator
                        adjusted_standard_deviation = np.sqrt((p*(1-p) + z*z/(4*n)) / n) / denominator
                        
                        lower_limit = centre_adjusted_probability - z*adjusted_standard_deviation
                        upper_limit = centre_adjusted_probability + z*adjusted_standard_deviation
                        
                        st.markdown("---")
                        st.markdown("**Admission Rate (95% CI):**")
                        st.metric("Admission Rate", f"{admission_rate:.1f}%")
                        st.markdown(f"**Confidence Interval:** {lower_limit*100:.1f}% to {upper_limit*100:.1f}%")
                        
                        if (upper_limit - lower_limit) < 0.1:
                            st.success("✅ Precise admission rate estimate")
                        else:
                            st.info("ℹ️ Admission rate estimate has moderate uncertainty")
                else:
                    st.info("Need at least 30 data points for reliable confidence intervals")
            else:
                st.info("No data available for demographics analysis.")

        with tab4:
            st.header("🎓 Programs Analysis")
            if not filtered_df.empty:
                # Row 1: Enhanced Programme Distribution
                st.markdown("### 📚 Programme Overview & Market Share")
                prog_col1, prog_col2, prog_col3 = st.columns(3)
                
                with prog_col1:
                    if 'Programme Name' in filtered_df.columns:
                        prog_counts = filtered_df['Programme Name'].value_counts().head(15)
                        fig_prog = px.bar(x=prog_counts.index, y=prog_counts.values,
                                         labels={'x': 'Programme', 'y': 'Count'},
                                         title="🏆 Top 15 Programmes",
                                         text_auto=True, color=prog_counts.values,
                                         color_continuous_scale='Plasma')
                        fig_prog.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_prog, use_container_width=True)
                        
                        # Programme market share
                        total_students = prog_counts.sum()
                        top_3_share = prog_counts.head(3).sum() / total_students * 100 if total_students > 0 else 0
                        st.markdown(f"**Market Share Analysis:**")
                        st.markdown(f"- Top programme: **{prog_counts.index[0]}** ({prog_counts.iloc[0]/total_students*100:.1f}%)")
                        st.markdown(f"- Top 3 programmes: **{top_3_share:.1f}%** of total")
                        
                        if top_3_share > 50:
                            st.warning(f"⚠️ High concentration risk - top programmes dominate")
                
                with prog_col2:
                    if 'Programme Name' in filtered_df.columns:
                        prog_counts_all = filtered_df['Programme Name'].value_counts().head(10)
                        fig_prog_pie = px.pie(values=prog_counts_all.values, names=prog_counts_all.index,
                                             title="📊 Top 10 Programmes (Pie)",
                                             hole=0.4, color_discrete_sequence=px.colors.sequential.Turbo)
                        fig_prog_pie.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig_prog_pie, use_container_width=True)
                        
                        # Programme diversity
                        total_unique_programmes = len(filtered_df['Programme Name'].unique())
                        st.markdown(f"**Programme Diversity:**")
                        st.markdown(f"- Unique programmes: **{total_unique_programmes}**")
                        st.markdown(f"- Represented programmes: **{len(prog_counts_all)}**")
                
                with prog_col3:
                    if 'Programme Name' in filtered_df.columns:
                        # Programme popularity trend
                        prog_popularity = filtered_df['Programme Name'].value_counts().head(10)
                        fig_popularity = px.bar(x=prog_popularity.values, y=prog_popularity.index,
                                               orientation='h', title="📈 Programme Popularity Ranking",
                                               text_auto=True, color=prog_popularity.values,
                                               color_continuous_scale='Cividis')
                        fig_popularity.update_layout(yaxis_title="", xaxis_title="Student Count")
                        st.plotly_chart(fig_popularity, use_container_width=True)
                        
                        # Growth potential indicator
                        long_tail_programmes = len(prog_popularity[prog_popularity < prog_popularity.median()])
                        st.markdown(f"**Growth Opportunities:**")
                        st.markdown(f"- Long-tail programmes: **{long_tail_programmes}** with growth potential")
                
                st.markdown("---")
                
                # Row 2: Enhanced Program Level Analysis
                st.markdown("### 📖 Program Level Insights & Segmentation")
                level_col1, level_col2, level_col3 = st.columns(3)
                
                with level_col1:
                    if 'Program Level' in filtered_df.columns:
                        level_counts = filtered_df['Program Level'].value_counts()
                        fig_level = px.bar(x=level_counts.index, y=level_counts.values,
                                          labels={'x': 'Program Level', 'y': 'Count'},
                                          title="📚 Distribution by Program Level",
                                          text_auto=True, color=level_counts.values,
                                          color_continuous_scale='Blues')
                        st.plotly_chart(fig_level, use_container_width=True)
                        
                        # Level insights
                        dominant_level = level_counts.index[0] if not level_counts.empty else "N/A"
                        dominant_pct = (level_counts.iloc[0] / level_counts.sum() * 100) if not level_counts.empty else 0
                        st.markdown(f"**Level Insights:**")
                        st.markdown(f"- Dominant level: **{dominant_level}** ({dominant_pct:.1f}%)")
                        st.markdown(f"- Total levels: **{len(level_counts)}**")
                
                with level_col2:
                    if 'Program Level' in filtered_df.columns and 'Gender' in filtered_df.columns:
                        level_gender = filtered_df.groupby(['Program Level', 'Gender']).size().reset_index(name='Count')
                        fig_level_gender = px.bar(level_gender, x='Program Level', y='Count', color='Gender',
                                                 title="👥 Program Level by Gender",
                                                 barmode='group', text_auto=True)
                        st.plotly_chart(fig_level_gender, use_container_width=True)
                        
                        # Gender distribution by level
                        level_gender_pivot = level_gender.pivot(index='Program Level', columns='Gender', values='Count').fillna(0)
                        for level in level_gender_pivot.index:
                            total_level = level_gender_pivot.loc[level].sum()
                            if total_level > 0:
                                male_pct = level_gender_pivot.loc[level, 'Male'] / total_level * 100 if 'Male' in level_gender_pivot.columns else 0
                                female_pct = level_gender_pivot.loc[level, 'Female'] / total_level * 100 if 'Female' in level_gender_pivot.columns else 0
                                st.markdown(f"- {level}: M:{male_pct:.0f}% F:{female_pct:.0f}%")
                
                with level_col3:
                    if 'Program Level' in filtered_df.columns and 'Category' in filtered_df.columns:
                        level_category = filtered_df.groupby(['Program Level', 'Category']).size().reset_index(name='Count')
                        fig_level_category = px.bar(level_category, x='Program Level', y='Count', color='Category',
                                                   title="🏷️ Program Level by Category",
                                                   barmode='stack', text_auto=True)
                        st.plotly_chart(fig_level_category, use_container_width=True)
                        
                        # Level-category preferences
                        level_category_pivot = level_category.pivot(index='Program Level', columns='Category', values='Count').fillna(0)
                        for level in level_category_pivot.index:
                            dominant_category = level_category_pivot.loc[level].idxmax()
                            category_pct = level_category_pivot.loc[level, dominant_category] / level_category_pivot.loc[level].sum() * 100
                            st.markdown(f"- {level}: **{dominant_category}** ({category_pct:.0f}%)")
                
                st.markdown("---")
                
                # Row 3: Enhanced Programme vs Demographics
                st.markdown("### 🔬 Programme Demographics & Preferences")
                demo_col1, demo_col2, demo_col3 = st.columns(3)
                
                with demo_col1:
                    if 'Programme Name' in filtered_df.columns and 'Category' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(8).index
                        prog_cat_df = filtered_df[filtered_df['Programme Name'].isin(top_progs)]
                        prog_cat = prog_cat_df.groupby(['Programme Name', 'Category']).size().reset_index(name='Count')
                        fig_prog_cat = px.bar(prog_cat, x='Programme Name', y='Count', color='Category',
                                             title="🏷️ Top Programmes by Category",
                                             barmode='stack')
                        fig_prog_cat.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_prog_cat, use_container_width=True)
                        
                        # Programme-category affinities
                        prog_cat_pivot = prog_cat.pivot(index='Programme Name', columns='Category', values='Count').fillna(0)
                        for programme in prog_cat_pivot.index:
                            dominant_category = prog_cat_pivot.loc[programme].idxmax()
                            category_pct = prog_cat_pivot.loc[programme, dominant_category] / prog_cat_pivot.loc[programme].sum() * 100
                            st.markdown(f"- {programme}: **{dominant_category}** ({category_pct:.0f}%)")
                
                with demo_col2:
                    if 'Programme Name' in filtered_df.columns and 'erp20may_State' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(5).index
                        top_states = filtered_df['erp20may_State'].value_counts().head(5).index
                        prog_state_df = filtered_df[
                            (filtered_df['Programme Name'].isin(top_progs)) &
                            (filtered_df['erp20may_State'].isin(top_states))
                        ]
                        prog_state = prog_state_df.groupby(['Programme Name', 'erp20may_State']).size().reset_index(name='Count')
                        fig_prog_state = px.bar(prog_state, x='Programme Name', y='Count', color='erp20may_State',
                                               title="🗺️ Top Programmes by State",
                                               barmode='group')
                        fig_prog_state.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_prog_state, use_container_width=True)
                        
                        # Regional programme preferences
                        prog_state_pivot = prog_state.pivot(index='Programme Name', columns='erp20may_State', values='Count').fillna(0)
                        for programme in prog_state_pivot.index:
                            preferred_state = prog_state_pivot.loc[programme].idxmax()
                            state_pct = prog_state_pivot.loc[programme, preferred_state] / prog_state_pivot.loc[programme].sum() * 100
                            st.markdown(f"- {programme}: **{preferred_state}** ({state_pct:.0f}%)")
                
                with demo_col3:
                    if 'Programme Name' in filtered_df.columns and 'Religion' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(6).index
                        prog_religion_df = filtered_df[filtered_df['Programme Name'].isin(top_progs)]
                        prog_religion = prog_religion_df.groupby(['Programme Name', 'Religion']).size().reset_index(name='Count')
                        fig_prog_religion = px.bar(prog_religion, x='Programme Name', y='Count', color='Religion',
                                                  title="🕌 Top Programmes by Religion",
                                                  barmode='stack')
                        fig_prog_religion.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_prog_religion, use_container_width=True)
                        
                        # Religious programme preferences
                        prog_religion_pivot = prog_religion.pivot(index='Programme Name', columns='Religion', values='Count').fillna(0)
                        for programme in prog_religion_pivot.index:
                            dominant_religion = prog_religion_pivot.loc[programme].idxmax()
                            religion_pct = prog_religion_pivot.loc[programme, dominant_religion] / prog_religion_pivot.loc[programme].sum() * 100
                            st.markdown(f"- {programme}: **{dominant_religion}** ({religion_pct:.0f}%)")
                
                st.markdown("---")
                
                # Row 4: Advanced Program Visualizations
                st.markdown("### 🌟 Advanced Program Analytics & Hierarchy")
                adv_col1, adv_col2, adv_col3 = st.columns(3)
                
                with adv_col1:
                    if all(col in filtered_df.columns for col in ['Program Level', 'Programme Name']):
                        # Treemap
                        prog_level_counts = filtered_df.groupby(['Program Level', 'Programme Name']).size().reset_index(name='Count')
                        prog_level_counts = prog_level_counts.nlargest(20, 'Count')
                        fig_tree = px.treemap(prog_level_counts, path=['Program Level', 'Programme Name'], values='Count',
                                             title="🗺️ Treemap: Level → Programme",
                                             color='Count', color_continuous_scale='Viridis')
                        st.plotly_chart(fig_tree, use_container_width=True)
                        
                        # Hierarchy insights
                        level_program_counts = prog_level_counts.groupby('Program Level')['Programme Name'].count()
                        st.markdown(f"**Hierarchy Insights:**")
                        for level in level_program_counts.index:
                            st.markdown(f"- {level}: **{level_program_counts.loc[level]}** programmes")
                
                with adv_col2:
                    if all(col in filtered_df.columns for col in ['Program Level', 'Category']):
                        # Sunburst
                        sunburst_df3 = filtered_df.copy()
                        sunburst_df3['Program Level'] = sunburst_df3['Program Level'].fillna('Unknown')
                        sunburst_df3['Category'] = sunburst_df3['Category'].fillna('Unknown')
                        
                        fig_sun = px.sunburst(sunburst_df3,
                                            path=['Program Level', 'Category'],
                                            title="☀️ Sunburst: Level → Category",
                                            color='Program Level')
                        st.plotly_chart(fig_sun, use_container_width=True)
                        
                        # Level-category intersections
                        level_cat_counts = sunburst_df3.groupby(['Program Level', 'Category']).size()
                        top_intersection = level_cat_counts.idxmax() if not level_cat_counts.empty else None
                        if top_intersection:
                            st.markdown(f"**Dominant Intersection:** {top_intersection[0]} → {top_intersection[1]}")
                
                with adv_col3:
                    if all(col in filtered_df.columns for col in ['Programme Name', 'Category', 'Gender']):
                        # 3D Program Analysis
                        prog_3d_df = filtered_df.dropna(subset=['Programme Name', 'Category', 'Gender'])
                        if not prog_3d_df.empty:
                            prog_3d_counts = prog_3d_df.groupby(['Programme Name', 'Category', 'Gender']).size().reset_index(name='Count')
                            prog_3d_counts = prog_3d_counts.nlargest(15, 'Count')
                            
                            fig_3d = px.bar(prog_3d_counts, x='Programme Name', y='Count', color='Category',
                                           pattern_shape='Gender', title="立体📊 Programme-Category-Gender",
                                           barmode='group')
                            fig_3d.update_layout(xaxis_tickangle=-45)
                            st.plotly_chart(fig_3d, use_container_width=True)
                            
                            # Key programme demographics
                            top_combinations = prog_3d_counts.nlargest(3, 'Count')
                            st.markdown(f"**Key Programme Demographics:**")
                            for idx, row in top_combinations.iterrows():
                                st.markdown(f"- {row['Programme Name']}: {row['Category']}, {row['Gender']} ({row['Count']} students)")
                
                st.markdown("---")
                
                # Row 5: Enhanced Programme Performance Metrics
                st.markdown("### 📊 Programme Performance & Quality Metrics")
                perf_col1, perf_col2, perf_col3 = st.columns(3)
                
                with perf_col1:
                    if 'Programme Name' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(10).index
                        prog_score_df = filtered_df[filtered_df['Programme Name'].isin(top_progs)]
                        fig_prog_score = px.box(prog_score_df, x='Programme Name', y='Prequalification Percentage',
                                               title="📈 Score Distribution by Programme",
                                               color='Programme Name', points="outliers")
                        fig_prog_score.update_layout(xaxis_tickangle=-45, showlegend=False)
                        st.plotly_chart(fig_prog_score, use_container_width=True)
                        
                        # Performance statistics
                        prog_scores = prog_score_df.groupby('Programme Name')['Prequalification Percentage'].agg(['mean', 'std', 'count']).round(1)
                        prog_scores = prog_scores[prog_scores['count'] >= 5]  # Only programmes with sufficient data
                        prog_scores = prog_scores.sort_values('mean', ascending=False)
                        
                        if not prog_scores.empty:
                            st.markdown(f"**Top Performing Programmes:**")
                            top_performer = prog_scores.index[0]
                            st.markdown(f"- Highest avg score: **{top_performer}** ({prog_scores.iloc[0]['mean']}%)")
                            
                            # Performance spread
                            score_range = prog_scores['mean'].max() - prog_scores['mean'].min()
                            st.markdown(f"- Score range across programmes: **{score_range:.1f} percentage points**")
                
                with perf_col2:
                    if 'Programme Name' in filtered_df.columns and 'Family Annual Income' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(10).index
                        prog_income_df = filtered_df[filtered_df['Programme Name'].isin(top_progs)]
                        avg_income = prog_income_df.groupby('Programme Name')['Family Annual Income'].mean().sort_values(ascending=False)
                        fig_prog_income = px.bar(x=avg_income.index, y=avg_income.values,
                                                title="💰 Average Income by Programme",
                                                text_auto='.0f', color=avg_income.values,
                                                color_continuous_scale='Greens')
                        fig_prog_income.update_layout(xaxis_tickangle=-45, xaxis_title="", yaxis_title="Avg Income (₹)")
                        st.plotly_chart(fig_prog_income, use_container_width=True)
                        
                        # Economic accessibility
                        income_stats = avg_income.describe()
                        st.markdown(f"**Economic Accessibility:**")
                        st.markdown(f"- Highest avg income programme: **₹{income_stats['max']:,.0f}**")
                        st.markdown(f"- Lowest avg income programme: **₹{income_stats['min']:,.0f}**")
                        st.markdown(f"- Income disparity: **₹{income_stats['max'] - income_stats['min']:,.0f}**")
                
                with perf_col3:
                    if 'Programme Name' in filtered_df.columns and 'Days_to_Admission' in filtered_df.columns:
                        top_progs = filtered_df['Programme Name'].value_counts().head(10).index
                        prog_time_df = filtered_df[filtered_df['Programme Name'].isin(top_progs)]
                        avg_time = prog_time_df.groupby('Programme Name')['Days_to_Admission'].mean().sort_values()
                        fig_prog_time = px.bar(x=avg_time.index, y=avg_time.values,
                                              title="⏱️ Avg Processing Time by Programme",
                                              text_auto='.0f', color=avg_time.values,
                                              color_continuous_scale='Blues')
                        fig_prog_time.update_layout(xaxis_tickangle=-45, xaxis_title="", yaxis_title="Days")
                        st.plotly_chart(fig_prog_time, use_container_width=True)
                        
                        # Efficiency metrics
                        st.markdown(f"**Processing Efficiency:**")
                        fastest_program = avg_time.index[0]
                        slowest_program = avg_time.index[-1]
                        st.markdown(f"- Fastest processing: **{fastest_program}** ({avg_time.iloc[0]:.0f} days)")
                        st.markdown(f"- Slowest processing: **{slowest_program}** ({avg_time.iloc[-1]:.0f} days)")
                        st.markdown(f"- Efficiency gap: **{avg_time.iloc[-1] - avg_time.iloc[0]:.0f} days**")
                        
                        if avg_time.iloc[-1] > 30:
                            st.warning(f"⚠️ Some programmes exceed 30-day processing target")
                
                # Advanced Programme Analytics
                st.markdown("---")
                st.markdown("### 🎯 Advanced Programme Analytics & Recommendations")
                
                # Programme health score
                if all(col in filtered_df.columns for col in ['Programme Name', 'Prequalification Percentage', 'Family Annual Income', 'Days_to_Admission']):
                    programme_metrics = filtered_df.groupby('Programme Name').agg({
                        'Prequalification Percentage': 'mean',
                        'Family Annual Income': 'mean',
                        'Days_to_Admission': 'mean',
                        'Programme Name': 'count'  # Count as size
                    }).rename(columns={'Programme Name': 'Student_Count'})
                    
                    # Normalize metrics for scoring (higher is better for scores/income, lower is better for time)
                    programme_metrics['Score_Normalized'] = (programme_metrics['Prequalification Percentage'] - programme_metrics['Prequalification Percentage'].min()) / (programme_metrics['Prequalification Percentage'].max() - programme_metrics['Prequalification Percentage'].min())
                    programme_metrics['Income_Normalized'] = (programme_metrics['Family Annual Income'] - programme_metrics['Family Annual Income'].min()) / (programme_metrics['Family Annual Income'].max() - programme_metrics['Family Annual Income'].min())
                    programme_metrics['Time_Normalized'] = 1 - (programme_metrics['Days_to_Admission'] - programme_metrics['Days_to_Admission'].min()) / (programme_metrics['Days_to_Admission'].max() - programme_metrics['Days_to_Admission'].min())
                    
                    # Calculate composite score
                    programme_metrics['Health_Score'] = (programme_metrics['Score_Normalized'] + programme_metrics['Income_Normalized'] + programme_metrics['Time_Normalized']) / 3 * 100
                    programme_metrics = programme_metrics.sort_values('Health_Score', ascending=False)
                    
                    # Display top programmes
                    st.markdown(f"**Programme Health Rankings:**")
                    top_3_health = programme_metrics.head(3)
                    for idx, (programme, row) in enumerate(top_3_health.iterrows()):
                        st.markdown(f"{idx+1}. **{programme}**: Health Score {row['Health_Score']:.1f}/100")
                    
                    # Recommendations
                    st.markdown(f"**Strategic Recommendations:**")
                    best_programme = programme_metrics.index[0]
                    worst_programme = programme_metrics.index[-1]
                    st.markdown(f"- 🏆 Highlight **{best_programme}** as flagship programme")
                    st.markdown(f"- ⚠️ Review **{worst_programme}** for improvement opportunities")
                    
                    # Programme portfolio balance
                    total_programmes = len(programme_metrics)
                    high_performers = len(programme_metrics[programme_metrics['Health_Score'] > 70])
                    low_performers = len(programme_metrics[programme_metrics['Health_Score'] < 40])
                    
                    st.markdown(f"- 📊 Portfolio balance: {high_performers} strong, {low_performers} needing support out of {total_programmes} total")
                    
                    if high_performers / total_programmes > 0.6:
                        st.success(f"✅ Strong programme portfolio with majority high performers")
                    elif low_performers / total_programmes > 0.3:
                        st.warning(f"⚠️ Concerning number of underperforming programmes - strategic review recommended")
                
                # Predictive Modeling Section
                st.markdown("---")
                st.markdown("### 🔮 Predictive Modeling & Insights")
                
                # Perform predictive modeling
                model, scaler, metric1, metric2 = perform_predictive_modeling(filtered_df)
                
                if model is not None:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Model Performance**")
                        if isinstance(metric1, (int, float)) and metric1 <= 1:
                            st.metric("Model Accuracy", f"{metric1:.2f}")
                            st.info("Classification model trained successfully")
                        else:
                            st.metric("Model MSE", f"{metric1:.2f}")
                            st.metric("Model R²", f"{metric2:.2f}")
                            st.info("Regression model trained successfully")
                    
                    with col2:
                        st.markdown("**Feature Importance**")
                        # Show feature importance if available
                        if hasattr(model, 'feature_importances_'):
                            feature_cols = []
                            possible_features = ['Family Annual Income', 'Prequalification Percentage', 'Age']
                            for col in possible_features:
                                if col in filtered_df.columns:
                                    feature_cols.append(col)
                            
                            if len(feature_cols) > 0:
                                importance_df = pd.DataFrame({
                                    'Feature': feature_cols,
                                    'Importance': model.feature_importances_
                                }).sort_values('Importance', ascending=False)
                                
                                fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                                              title='Feature Importance in Predictions',
                                              color='Importance', color_continuous_scale='Viridis')
                                st.plotly_chart(fig_imp, use_container_width=True)
                else:
                    st.info("Insufficient data for predictive modeling. Need at least 20 records with relevant features.")
            else:
                st.info("No data available for programs analysis.")

        with tab5:
            st.header("Trends Analysis")
            if not filtered_df.empty:
                # Admission Trends over Time
                if 'Date of Admission' in filtered_df.columns:
                    st.subheader("Admission Trends Over Time")
                    # Create monthly admission counts
                    filtered_df['Admission_Month'] = filtered_df['Date of Admission'].dt.to_period('M').astype(str)
                    monthly_counts = filtered_df['Admission_Month'].value_counts().sort_index()
                    
                    fig_trend = px.line(x=monthly_counts.index, y=monthly_counts.values,
                                       labels={'x': 'Month', 'y': 'Number of Admissions'},
                                       title="Monthly Admission Trends")
                    st.plotly_chart(fig_trend, use_container_width=True)
                
                # Score Trends
                if 'Prequalification Percentage' in filtered_df.columns and 'Date of Admission' in filtered_df.columns:
                    st.subheader("Average Score Trends")
                    # Group by month and calculate average scores
                    monthly_scores = filtered_df.groupby('Admission_Month')['Prequalification Percentage'].mean()
                    
                    fig_score_trend = px.line(x=monthly_scores.index, y=monthly_scores.values,
                                             labels={'x': 'Month', 'y': 'Average Score'},
                                             title="Average Prequalification Score Trends")
                    st.plotly_chart(fig_score_trend, use_container_width=True)
            else:
                st.info("No data available for trends analysis.")

        with tab6:
            st.header("Geographic Analysis")
            if not filtered_df.empty:
                # State-wise Analysis
                if 'erp20may_State' in filtered_df.columns:
                    st.subheader("State-wise Admission Distribution")
                    state_counts = filtered_df['erp20may_State'].value_counts().head(10)
                    fig_state = px.bar(x=state_counts.index, y=state_counts.values,
                                      labels={'x': 'State', 'y': 'Number of Admissions'},
                                      title="Top 10 States by Admissions")
                    fig_state.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_state, use_container_width=True)
                
                # State-wise Average Income
                if 'erp20may_State' in filtered_df.columns and 'Family Annual Income' in filtered_df.columns:
                    st.subheader("Average Family Income by State")
                    state_income = filtered_df.groupby('erp20may_State')['Family Annual Income'].mean().sort_values(ascending=False).head(10)
                    fig_income = px.bar(x=state_income.index, y=state_income.values,
                                       labels={'x': 'State', 'y': 'Average Income (₹)'},
                                       title="Top 10 States by Average Family Income")
                    fig_income.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_income, use_container_width=True)
            else:
                st.info("No data available for geographic analysis.")

        with tab7:
            st.header("Financial Analysis")
            if not filtered_df.empty:
                # Income Distribution
                if 'Family Annual Income' in filtered_df.columns:
                    st.subheader("Family Annual Income Distribution")
                    fig_income_dist = px.histogram(filtered_df, x='Family Annual Income', nbins=30,
                                                  title="Distribution of Family Annual Income")
                    st.plotly_chart(fig_income_dist, use_container_width=True)
                
                # Income vs Score Correlation
                if 'Family Annual Income' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                    st.subheader("Income vs. Prequalification Score")
                    fig_corr = px.scatter(filtered_df, x='Family Annual Income', y='Prequalification Percentage',
                                         title="Correlation between Family Income and Prequalification Score",
                                         labels={'Family Annual Income': 'Family Annual Income (₹)',
                                                'Prequalification Percentage': 'Prequalification Score (%)'})
                    st.plotly_chart(fig_corr, use_container_width=True)
                
                # Income by Category
                if 'Family Annual Income' in filtered_df.columns and 'Category' in filtered_df.columns:
                    st.subheader("Average Income by Category")
                    category_income = filtered_df.groupby('Category')['Family Annual Income'].mean().sort_values(ascending=False)
                    fig_cat_income = px.bar(x=category_income.index, y=category_income.values,
                                           labels={'x': 'Category', 'y': 'Average Income (₹)'},
                                           title="Average Family Income by Category")
                    st.plotly_chart(fig_cat_income, use_container_width=True)
            else:
                st.info("No data available for financial analysis.")

        with tab8:
            st.header("🤖 AI Insights & Advanced Analytics")
            st.markdown("""
            <div class="info-box">
                <h4>🔮 Predictive Intelligence Engine</h4>
                <p>This module uses statistical modeling and machine learning to forecast future trends and identify key performance drivers.</p>
            </div>
            """, unsafe_allow_html=True)

            if not filtered_df.empty:
                # Enhanced Forecasting with Multiple Models
                st.subheader("🔮 Admission Forecasting & Trends")
                forecast_col1, forecast_col2 = st.columns(2)
                
                with forecast_col1:
                    st.markdown("**📈 Time Series Forecasting**")
                    if 'Date of Admission' in filtered_df.columns:
                        # Prepare time series data
                        ts_df = filtered_df.copy()
                        ts_df['Date of Admission'] = pd.to_datetime(ts_df['Date of Admission'])
                        ts_df['MonthCode'] = ts_df['Date of Admission'].dt.to_period('M')
                        monthly_counts = ts_df.groupby('MonthCode').size()
                        
                        if len(monthly_counts) >= 3:
                            # Multiple forecasting approaches
                            y = monthly_counts.values
                            x = np.arange(len(y))
                            
                            # Linear trend
                            z_linear = np.polyfit(x, y, 1)
                            p_linear = np.poly1d(z_linear)
                            
                            # Quadratic trend
                            z_quad = np.polyfit(x, y, 2)
                            p_quad = np.poly1d(z_quad)
                            
                            # Forecast next 6 months
                            future_x = np.arange(len(y), len(y)+6)
                            forecast_linear = p_linear(future_x)
                            forecast_quad = p_quad(future_x)
                                                    
                            # Moving average for smoothing
                            window_size = min(3, len(y))
                            moving_avg = pd.Series(y).rolling(window=window_size).mean().iloc[-1] if window_size <= len(y) else np.mean(y)
                                                    
                            # Plot
                            fig_forecast = go.Figure()
                            fig_forecast.add_trace(go.Scatter(x=list(range(len(y))), y=y, mode='lines+markers', name='Actual', line=dict(color='#6366f1')))
                            fig_forecast.add_trace(go.Scatter(x=future_x, y=forecast_linear, mode='lines+markers', name='Linear Forecast', line=dict(color='#10b981', dash='dash')))
                            fig_forecast.add_trace(go.Scatter(x=future_x, y=forecast_quad, mode='lines+markers', name='Quadratic Forecast', line=dict(color='#f59e0b', dash='dot')))
                            fig_forecast.update_layout(title="Projected Admission Trend (Next 6 Months)", xaxis_title="Time Period", yaxis_title="Admissions")
                            st.plotly_chart(fig_forecast, use_container_width=True)
                                                    
                            # Insight Text
                            trend_direction = "increasing" if z_linear[0] > 0 else "decreasing"
                            st.success(f"📈 **Forecast Summary:** Admission trend is {trend_direction}. Expected admissions next month: ~{int(forecast_linear[0])}.", icon="🤖")
                                                    
                            # Confidence estimation
                            residuals_linear = y - p_linear(x)
                            mse_linear = np.mean(residuals_linear**2)
                            st.info(f"📊 Model Confidence: Linear (RMSE: {np.sqrt(mse_linear):.1f}), Quadratic (Higher order fit)")
                                                    
                            # Time Series Decomposition
                            st.markdown("---")
                            st.subheader("📈 Time Series Decomposition")
                                                    
                            # Perform seasonal decomposition if we have enough data points
                            if len(y) >= 12:  # Need at least 12 data points for meaningful decomposition
                                try:
                                    import statsmodels.api as sm
                                                            
                                    # Create a pandas Series with proper date index for decomposition
                                    ts_series = pd.Series(y, index=pd.date_range(start='2020-01-01', periods=len(y), freq='M'))
                                                            
                                    # Perform seasonal decomposition
                                    decomposition = sm.tsa.seasonal_decompose(ts_series, model='additive', period=12)
                                                            
                                    # Plot decomposition components
                                    fig_decomp = make_subplots(rows=4, cols=1, subplot_titles=('Original', 'Trend', 'Seasonal', 'Residual'))
                                                            
                                    fig_decomp.add_trace(go.Scatter(x=ts_series.index, y=decomposition.observed, name='Original'), row=1, col=1)
                                    fig_decomp.add_trace(go.Scatter(x=ts_series.index, y=decomposition.trend, name='Trend'), row=2, col=1)
                                    fig_decomp.add_trace(go.Scatter(x=ts_series.index, y=decomposition.seasonal, name='Seasonal'), row=3, col=1)
                                    fig_decomp.add_trace(go.Scatter(x=ts_series.index, y=decomposition.resid, name='Residual'), row=4, col=1)
                                                            
                                    fig_decomp.update_layout(height=800, title_text="Time Series Decomposition: Trend, Seasonal, and Residual Components")
                                    st.plotly_chart(fig_decomp, use_container_width=True)
                                                            
                                    # Insights from decomposition
                                    trend_slope = np.polyfit(range(len(decomposition.trend.dropna())), decomposition.trend.dropna(), 1)[0]
                                    seasonal_amplitude = decomposition.seasonal.max() - decomposition.seasonal.min()
                                    residual_std = decomposition.resid.std()
                                                            
                                    st.markdown("**Decomposition Insights:**")
                                    st.markdown(f"- Trend direction: **{'Upward' if trend_slope > 0 else 'Downward' if trend_slope < 0 else 'Stable'}**")
                                    st.markdown(f"- Seasonal amplitude: **{seasonal_amplitude:.1f}** admissions")
                                    st.markdown(f"- Residual variability (noise): **{residual_std:.1f}** admissions")
                                                            
                                    if abs(trend_slope) > 0.5:
                                        st.success("✅ Strong trend component detected")
                                    if seasonal_amplitude > 5:
                                        st.info("ℹ️ Seasonal patterns present in the data")
                                    if residual_std < 10:
                                        st.success("✅ Low noise level - data is relatively stable")
                                    else:
                                        st.warning("⚠️ High noise level - data has significant irregular fluctuations")
                                                        
                                except Exception as e:
                                    st.warning(f"Time series decomposition requires additional dependencies: {e}")
                            else:
                                st.info("Need at least 12 data points for time series decomposition")
                        else:
                            st.warning("Insufficient data history for forecasting (need 3+ months).")
                    else:
                        st.warning("Date column missing for forecasting.")

                with forecast_col2:
                    st.markdown("**🧬 Key Drivers Analysis**")
                    # Correlation Matrix
                    numeric_df = filtered_df.select_dtypes(include=[np.number])
                    if not numeric_df.empty and numeric_df.shape[1] > 1:
                        corr_matrix = numeric_df.corr()
                        fig_corr_heat = px.imshow(corr_matrix, 
                                                text_auto=".2f", 
                                                aspect="auto",
                                                color_continuous_scale='RdBu_r',
                                                title="Feature Correlation Matrix")
                        st.plotly_chart(fig_corr_heat, use_container_width=True)
                        
                        # Highlight significant correlations
                        high_corr_pairs = []
                        for i in range(len(corr_matrix.columns)):
                            for j in range(i+1, len(corr_matrix.columns)):
                                corr_val = corr_matrix.iloc[i, j]
                                if abs(corr_val) > 0.5:  # Strong correlation threshold
                                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
                        
                        if high_corr_pairs:
                            st.markdown("**Significant Relationships:**")
                            for col1, col2, corr_val in high_corr_pairs[:3]:  # Show top 3
                                direction = "positive" if corr_val > 0 else "negative"
                                st.markdown(f"• **{col1}** and **{col2}**: {direction} correlation ({corr_val:.2f})")
                    else:
                        st.info("Not enough numeric data for correlation analysis.")

                # Advanced Sunburst and Hierarchical Analysis
                st.markdown("---")
                st.subheader("🎯 Deep Dive: Program Hierarchies & Segmentation")
                hierarchy_col1, hierarchy_col2 = st.columns(2)
                
                with hierarchy_col1:
                    if all(col in filtered_df.columns for col in ['Program Level', 'Programme Name', 'Category']):
                        # Handle missing values for hierarchy
                        sunburst_df = filtered_df.fillna({
                            'Program Level': 'Unknown Level',
                            'Programme Name': 'Unknown Program',
                            'Category': 'Unknown Category'
                        })
                        fig_sun = px.sunburst(sunburst_df, 
                                            path=['Program Level', 'Programme Name', 'Category'], 
                                            values=None, # Count
                                            title="Hierarchical View: Level > Program > Category",
                                            color='Program Level',
                                            color_discrete_sequence=px.colors.qualitative.Prism)
                        fig_sun.update_layout(height=500)
                        st.plotly_chart(fig_sun, use_container_width=True)
                    else:
                        st.info("Requires Program Level, Programme Name, and Category columns.")
                
                with hierarchy_col2:
                    # Enhanced Segmentation Analysis
                    st.markdown("**🧠 Advanced Applicant Segmentation**")
                    if 'Family Annual Income' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                        try:
                            ml_df_with_clusters, kmeans_model, inertias = perform_advanced_clustering(filtered_df)
                            
                            if ml_df_with_clusters is not None and not ml_df_with_clusters.empty:
                                fig_segments = px.scatter(ml_df_with_clusters, 
                                                       x='Family Annual Income', 
                                                       y='Prequalification Percentage',
                                                       color='Cluster',
                                                       title="Enhanced Applicant Segmentation",
                                                       template='plotly_white',
                                                       color_continuous_scale='Viridis')
                                fig_segments.update_traces(marker=dict(size=12, line=dict(width=1, color='DarkSlateGrey')))
                                st.plotly_chart(fig_segments, use_container_width=True)
                                
                                # Cluster statistics
                                cluster_stats = ml_df_with_clusters.groupby('Cluster').agg({
                                    'Family Annual Income': ['mean', 'std'],
                                    'Prequalification Percentage': ['mean', 'std']
                                }).round(2)
                                
                                st.markdown("**_SEGMENT PROFILE SUMMARY:_**")
                                st.dataframe(cluster_stats)
                                
                                st.info("💡 **ML Insight:** This enhanced model segments applicants based on financial capability and academic merit. Use these profiles to customize outreach and scholarship strategies.")
                            else:
                                st.warning("Not enough data points for reliable segmentation.")
                        except Exception as e:
                            st.error(f"Error in advanced ML model: {e}")
                    else:
                        st.info("Requires Family Annual Income and Prequalification Percentage for segmentation.")

                # Automated Recommendations with Statistical Significance
                st.markdown("---")
                st.subheader("💡 Smart Strategic Recommendations")
                
                # Statistical analysis for recommendations
                recommendations_col1, recommendations_col2 = st.columns(2)
                
                with recommendations_col1:
                    # Geographic analysis
                    if 'erp20may_State' in filtered_df.columns:
                        state_counts = filtered_df['erp20may_State'].value_counts()
                        top_state = state_counts.index[0] if not state_counts.empty else "Unknown"
                        top_state_count = state_counts.iloc[0] if not state_counts.empty else 0
                        total_count = len(filtered_df)
                        top_state_percentage = (top_state_count / total_count * 100) if total_count > 0 else 0
                        
                        st.markdown(f"""
                        <div class="success-box" style="background: rgba(16, 185, 129, 0.1); padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                            <h5>🌐 Geographic Focus</h5>
                            <p><strong>{top_state}</strong> represents <strong>{top_state_percentage:.1f}%</strong> of admissions. 
                            Consider doubling down on localized campaigns in this region to maximize ROI.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Program analysis
                    if 'Programme Name' in filtered_df.columns:
                        program_counts = filtered_df['Programme Name'].value_counts()
                        top_program = program_counts.index[0] if not program_counts.empty else "Unknown"
                        top_program_count = program_counts.iloc[0] if not program_counts.empty else 0
                        top_program_percentage = (top_program_count / total_count * 100) if total_count > 0 else 0
                        
                        st.markdown(f"""
                        <div class="info-box" style="background: rgba(59, 130, 246, 0.1); padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                            <h5>🎓 Program Priority</h5>
                            <p><strong>{top_program}</strong> accounts for <strong>{top_program_percentage:.1f}%</strong> of admissions. 
                            Ensure sufficient faculty and resources for this high-demand program.</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with recommendations_col2:
                    # Retention analysis
                    if 'Days_to_Admission' in filtered_df.columns:
                        avg_days = filtered_df['Days_to_Admission'].mean()
                        median_days = filtered_df['Days_to_Admission'].median()
                        
                        alert_level = "high" if avg_days > 30 else "moderate" if avg_days > 15 else "low"
                        alert_color = "#ef4444" if avg_days > 30 else "#f59e0b" if avg_days > 15 else "#10b981"
                        
                        st.markdown(f"""
                        <div class="warning-box" style="background: rgba(249, 115, 22, 0.1); padding: 15px; border-radius: 10px; margin-bottom: 15px; border-left: 4px solid {alert_color}">
                            <h5>⏱️ Admission Process Efficiency</h5>
                            <p>Average time to admission: <strong>{avg_days:.1f} days</strong> (median: {median_days:.1f} days)<br>
                            Alert level: <span style="color:{alert_color}">{alert_level.title()}</span>. 
                            {'Consider streamlining the application review process.' if avg_days > 30 else 'Process timing appears efficient.'}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Category diversity analysis
                    if 'Category' in filtered_df.columns:
                        category_diversity = len(filtered_df['Category'].unique())
                        st.markdown(f"""
                        <div class="info-box" style="background: rgba(139, 92, 246, 0.1); padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                            <h5>👥 Diversity Index</h5>
                            <p><strong>{category_diversity}</strong> unique categories represented.<br>
                            {'Healthy diversity in applicant pool.' if category_diversity > 3 else 'Consider outreach to underrepresented categories.'}</p>
                        </div>
                        """, unsafe_allow_html=True)

                # Predictive Analytics Section
                st.markdown("---")
                st.subheader("🔮 Predictive Analytics: Admission Likelihood")
                
                # Feature importance and prediction model
                pred_col1, pred_col2 = st.columns(2)
                
                with pred_col1:
                    st.markdown("**📊 Feature Importance Analysis**")
                    # Analyze factors that influence admission success
                    if all(col in filtered_df.columns for col in ['Family Annual Income', 'Prequalification Percentage', 'Student Status']) and 'Active' in filtered_df['Student Status'].values:
                        try:
                            # Prepare data for predictive modeling
                            pred_df = filtered_df[['Family Annual Income', 'Prequalification Percentage', 'Student Status']].dropna()
                            if len(pred_df) > 20:  # Need sufficient data
                                # Create binary target: Active = 1, Others = 0
                                pred_df['Target'] = (pred_df['Student Status'] == 'Active').astype(int)
                                
                                # Train Random Forest for feature importance
                                X = pred_df[['Family Annual Income', 'Prequalification Percentage']]
                                y = pred_df['Target']
                                
                                rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
                                rf_model.fit(X, y)
                                
                                # Feature importance
                                feature_importance = pd.DataFrame({
                                    'Feature': X.columns,
                                    'Importance': rf_model.feature_importances_
                                }).sort_values('Importance', ascending=False)
                                
                                fig_importance = px.bar(feature_importance, x='Importance', y='Feature', 
                                                      orientation='h', title='Factors Influencing Admission Success')
                                st.plotly_chart(fig_importance, use_container_width=True)
                                
                                # Display insights
                                top_factor = feature_importance.iloc[0]['Feature']
                                top_importance = feature_importance.iloc[0]['Importance']
                                st.info(f"🔍 **Key Insight:** {top_factor} is the strongest predictor of admission success ({top_importance:.1%} importance).")
                            else:
                                st.warning("Insufficient data for predictive modeling (need 20+ records).")
                        except Exception as e:
                            st.error(f"Error in predictive modeling: {e}")
                    else:
                        st.info("Requires Family Annual Income, Prequalification Percentage, and Student Status for predictive analysis.")
                
                with pred_col2:
                    st.markdown("**🎯 Admission Probability Estimator**")
                    # Interactive prediction widget
                    if all(col in filtered_df.columns for col in ['Family Annual Income', 'Prequalification Percentage']):
                        income_min = filtered_df['Family Annual Income'].min()
                        income_max = filtered_df['Family Annual Income'].max()
                        score_min = filtered_df['Prequalification Percentage'].min()
                        score_max = filtered_df['Prequalification Percentage'].max()
                        
                        st.markdown("_Estimate admission likelihood for new applicants:_")
                        income_input = st.number_input("Family Annual Income (₹)", 
                                                     min_value=float(income_min) if not pd.isna(income_min) else 0.0,
                                                     max_value=float(income_max) if not pd.isna(income_max) else 10000000.0,
                                                     value=float(income_min) if not pd.isna(income_min) else 500000.0,
                                                     step=50000.0)
                        score_input = st.slider("Prequalification Score (%)", 
                                               min_value=int(score_min) if not pd.isna(score_min) else 0,
                                               max_value=int(score_max) if not pd.isna(score_max) else 100,
                                               value=int((score_min + score_max)/2) if not (pd.isna(score_min) or pd.isna(score_max)) else 75)
                        
                        # Simple heuristic-based probability
                        income_percentile = ((income_input - income_min) / (income_max - income_min)) if (income_max - income_min) > 0 else 0.5
                        score_percentile = score_input / 100
                        
                        # Weighted probability (adjust weights as needed)
                        prob = 0.4 * income_percentile + 0.6 * score_percentile
                        prob = max(0, min(1, prob))  # Clamp between 0 and 1
                        
                        # Visualization
                        fig_prob = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob * 100,
                            title={'text': "Admission Likelihood (%)"},
                            gauge={
                                'axis': {'range': [0, 100]},
                                'bar': {'color': "#10b981" if prob > 0.7 else "#f59e0b" if prob > 0.4 else "#ef4444"},
                                'steps': [
                                    {'range': [0, 40], 'color': "#fee2e2"},
                                    {'range': [40, 70], 'color': "#fef3c7"},
                                    {'range': [70, 100], 'color': "#dcfce7"}
                                ],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': 70
                                }
                            }
                        ))
                        st.plotly_chart(fig_prob, use_container_width=True)
                        
                        # Recommendation based on probability
                        if prob > 0.7:
                            st.success("✅ High likelihood of admission. Proceed with confidence!")
                        elif prob > 0.4:
                            st.warning("⚠️ Moderate likelihood. Consider strengthening application materials.")
                        else:
                            st.error("❌ Low likelihood. Recommend exploring alternative programs or improving qualifications.")
                    else:
                        st.info("Requires Family Annual Income and Prequalification Percentage for probability estimation.")
                
                # Advanced Segmentation and Profiling
                st.markdown("---")
                st.subheader("👥 Advanced Applicant Segmentation & Profiling")
                
                # Create demographic segments
                if all(col in filtered_df.columns for col in ['Age', 'Gender', 'Category', 'erp20may_State', 'Family Annual Income', 'Prequalification Percentage']):
                    # Age segmentation
                    filtered_df['Age_Segment'] = pd.cut(filtered_df['Age'], 
                                                       bins=[0, 22, 28, 35, 100], 
                                                       labels=['Young Adult (0-22)', 'Early Career (23-28)', 'Mid-Career (29-35)', 'Experienced (35+)'])
                    # Handle NaN values in segmentation
                    filtered_df['Age_Segment'] = filtered_df['Age_Segment'].cat.add_categories(['Unknown']).fillna('Unknown')
                    
                    # Income segmentation
                    filtered_df['Income_Segment'] = pd.cut(filtered_df['Family Annual Income'], 
                                                         bins=[0, 300000, 600000, 1000000, float('inf')], 
                                                         labels=['Low (<3L)', 'Medium (3-6L)', 'High (6-10L)', 'Very High (>10L)'])
                    # Handle NaN values in segmentation
                    filtered_df['Income_Segment'] = filtered_df['Income_Segment'].cat.add_categories(['Unknown']).fillna('Unknown')
                    
                    # Academic performance segmentation
                    filtered_df['Academic_Segment'] = pd.cut(filtered_df['Prequalification Percentage'], 
                                                           bins=[0, 60, 75, 85, 100], 
                                                           labels=['Below Average (<60%)', 'Average (60-75%)', 'Good (75-85%)', 'Excellent (>85%)'])
                    # Handle NaN values in segmentation
                    filtered_df['Academic_Segment'] = filtered_df['Academic_Segment'].cat.add_categories(['Unknown']).fillna('Unknown')
                    
                    # Create comprehensive demographic profile
                    demographic_profile = filtered_df.groupby(['Age_Segment', 'Income_Segment', 'Academic_Segment']).size().reset_index(name='Count')
                    demographic_profile = demographic_profile.nlargest(15, 'Count')
                    
                    # Visualization
                    fig_segments = px.sunburst(filtered_df, 
                                             path=['Age_Segment', 'Income_Segment', 'Academic_Segment'], 
                                             values=None,  # Count
                                             title="Applicant Segmentation: Age → Income → Academic Performance",
                                             color='Academic_Segment',
                                             color_discrete_sequence=px.colors.qualitative.Set3)
                    st.plotly_chart(fig_segments, use_container_width=True)
                    
                    st.markdown("**_SEGMENT PROFILE SUMMARY:_**")
                    st.dataframe(demographic_profile)
                    
                    # Diversity metrics
                    total_profiles = len(demographic_profile)
                    st.markdown(f"**Profile Diversity:** {total_profiles} distinct demographic combinations identified")
                    
                    if total_profiles > 20:
                        st.success(f"✅ High demographic diversity - broad audience reach")
                    elif total_profiles > 10:
                        st.info(f"ℹ️ Moderate demographic diversity")
                    else:
                        st.warning(f"⚠️ Limited demographic diversity - consider targeted outreach")
                    
                    # Cross-tabulation analysis
                    st.markdown("**Cross-Segmentation Analysis:**")
                    cross_tab = pd.crosstab(filtered_df['Income_Segment'], filtered_df['Academic_Segment'], margins=True)
                    st.dataframe(cross_tab)
                    
                    # Insights from cross-tabulation
                    high_income_high_academic = len(filtered_df[(filtered_df['Income_Segment'] == 'High (6-10L)') & 
                                                              (filtered_df['Academic_Segment'] == 'Good (75-85%)')]) + \
                                              len(filtered_df[(filtered_df['Income_Segment'] == 'High (6-10L)') & 
                                                              (filtered_df['Academic_Segment'] == 'Excellent (>85%)')]) + \
                                              len(filtered_df[(filtered_df['Income_Segment'] == 'Very High (>10L)') & 
                                                              (filtered_df['Academic_Segment'] == 'Good (75-85%)')]) + \
                                              len(filtered_df[(filtered_df['Income_Segment'] == 'Very High (>10L)') & 
                                                              (filtered_df['Academic_Segment'] == 'Excellent (>85%)')])
                    
                    st.info(f"🎓 **Premium Segment:** {high_income_high_academic} applicants with high income and high academic performance")
                else:
                    st.info("Requires Age, Gender, Category, State, Family Annual Income, and Prequalification Percentage for advanced segmentation.")
                
                # Enhanced Clustering with Silhouette Analysis
                st.markdown("---")
                st.subheader("🔬 Enhanced Clustering Analysis")
                
                # Perform advanced clustering
                ml_df_with_clusters, kmeans_model, inertias = perform_advanced_clustering(filtered_df)
                
                if ml_df_with_clusters is not None and not ml_df_with_clusters.empty:
                    cluster_col1, cluster_col2 = st.columns(2)
                    
                    with cluster_col1:
                        # Elbow method visualization
                        fig_elbow = px.line(x=list(range(1, len(inertias)+1)), y=inertias,
                                          title="Elbow Method for Optimal Clusters",
                                          labels={'x': 'Number of Clusters', 'y': 'Inertia'})
                        fig_elbow.add_vline(x=3, line_dash="dash", line_color="red", annotation_text="Optimal Clusters")
                        st.plotly_chart(fig_elbow, use_container_width=True)
                        
                        # Cluster statistics
                        cluster_stats = ml_df_with_clusters.groupby('Cluster').agg({
                            'Family Annual Income': ['mean', 'std'],
                            'Prequalification Percentage': ['mean', 'std'],
                            'Age': ['mean', 'std']
                        }).round(2)
                        
                        st.markdown("**_CLUSTER PROFILE SUMMARY:_**")
                        st.dataframe(cluster_stats)
                    
                    with cluster_col2:
                        # 3D scatter plot if we have at least 3 features
                        numeric_cols_for_clustering = ['Family Annual Income', 'Prequalification Percentage', 'Age']
                        available_cols = [col for col in numeric_cols_for_clustering if col in ml_df_with_clusters.columns]
                        
                        if len(available_cols) >= 3:
                            fig_3d = px.scatter_3d(ml_df_with_clusters, 
                                                 x=available_cols[0], 
                                                 y=available_cols[1], 
                                                 z=available_cols[2],
                                                 color='Cluster',
                                                 title="3D Clustering Visualization",
                                                 color_continuous_scale='Viridis')
                            st.plotly_chart(fig_3d, use_container_width=True)
                        elif len(available_cols) >= 2:
                            fig_2d = px.scatter(ml_df_with_clusters, 
                                              x=available_cols[0], 
                                              y=available_cols[1],
                                              color='Cluster',
                                              title="2D Clustering Visualization",
                                              color_continuous_scale='Viridis')
                            st.plotly_chart(fig_2d, use_container_width=True)
                        
                        # Silhouette analysis
                        try:
                            from sklearn.metrics import silhouette_score, silhouette_samples
                            
                            # Prepare data for silhouette analysis
                            silhouette_cols = [col for col in available_cols if col in ml_df_with_clusters.columns]
                            if len(silhouette_cols) >= 2:
                                X_silhouette = ml_df_with_clusters[silhouette_cols].fillna(0)
                                silhouette_avg = silhouette_score(X_silhouette, ml_df_with_clusters['Cluster'])
                                
                                st.markdown(f"**Silhouette Analysis:**")
                                st.markdown(f"- Average Silhouette Score: **{silhouette_avg:.3f}**")
                                
                                if silhouette_avg > 0.5:
                                    st.success("✅ Good clustering quality (well-separated clusters)")
                                elif silhouette_avg > 0.25:
                                    st.info("ℹ️ Fair clustering quality (some overlap)")
                                else:
                                    st.warning("⚠️ Poor clustering quality (significant overlap)")
                        except Exception as e:
                            st.warning(f"Silhouette analysis not available: {e}")
                else:
                    st.info("Insufficient data for clustering analysis. Need at least 10 records with numeric features.")

            else:
                st.info("No data available for AI analysis.")

        with tab9:
            st.header("📑 Smart Executive Report")
            st.markdown("""
            <div style="background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%); padding: 30px; border-radius: 15px; color: white; margin-bottom: 30px;">
                <h2 style="margin: 0 0 10px 0;">📊 Multi-Format Analytics Report</h2>
                <p style="margin: 0; font-size: 16px;">Generate comprehensive reports with all charts in HTML, PDF, Word, and PPT formats</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Report Options
            col1, col2 = st.columns(2)
            with col1:
                recipient_name = st.text_input("Prepared For (Recipient Name)", value="Jessica Johnson")
                include_charts = st.checkbox("Include All Charts", value=True)
                debug_mode = st.checkbox("Enable Debug Mode (save generated reports)", value=False, help="Saves generated HTML/Word/PPT to debug_reports/")
            with col2:
                include_insights = st.checkbox("Include AI Insights", value=True)
                include_recommendations = st.checkbox("Include Recommendations", value=True)
            
            if st.button("🎨 Generate Professional Report Bundle", type="primary", use_container_width=True):
                with st.spinner("Generating multi-format report bundle (HTML, Word, PPT)..."):
                    try:
                        from report_generator import generate_professional_html_report, generate_word_report, generate_ppt_report
                        
                        # Prepare metrics
                        total_adm = len(filtered_df)
                        avg_inc = filtered_df['Family Annual Income'].mean() if 'Family Annual Income' in filtered_df.columns else 0
                        avg_sc = filtered_df['Prequalification Percentage'].mean() if 'Prequalification Percentage' in filtered_df.columns else 0
                        
                        metrics = {
                            "Total Admissions": f"{total_adm:,}",
                            "Avg. Family Income": f"₹{avg_inc:,.0f}",
                            "Avg. Merit Score": f"{avg_sc:.1f}%",
                            "Top State": filtered_df['erp20may_State'].mode()[0] if 'erp20may_State' in filtered_df.columns and not filtered_df.empty else "N/A"
                        }
                        
                        # Prepare charts
                        charts_data = []
                        if include_charts:
                            # Chart 1: Admission Trend
                            if 'Date of Admission' in filtered_df.columns:
                                temp_df = filtered_df.copy()
                                temp_df['Admission_Month'] = temp_df['Date of Admission'].dt.to_period('M').astype(str)
                                monthly_counts = temp_df['Admission_Month'].value_counts().sort_index()
                                fig1 = px.line(x=monthly_counts.index, y=monthly_counts.values,
                                             title="Monthly Admission Trends", markers=True)
                                charts_data.append({'title': 'Monthly Admission Trends', 'fig': fig1})
                            
                            # Chart 2: Top States
                            if 'erp20may_State' in filtered_df.columns:
                                state_counts = filtered_df['erp20may_State'].value_counts().head(10)
                                fig2 = px.bar(x=state_counts.index, y=state_counts.values,
                                            title="Top 10 States by Admissions",
                                            color=state_counts.values, color_continuous_scale='Viridis')
                                charts_data.append({'title': 'Top 10 States', 'fig': fig2})
                            
                            # Chart 3: Category Distribution
                            if 'Category' in filtered_df.columns:
                                cat_counts = filtered_df['Category'].value_counts()
                                fig3 = px.pie(values=cat_counts.values, names=cat_counts.index,
                                            title="Admission by Category", hole=0.4,
                                            color_discrete_sequence=px.colors.sequential.Teal)
                                charts_data.append({'title': 'Category Distribution', 'fig': fig3})
                            
                            # Chart 4: Top Programmes
                            if 'Programme Name' in filtered_df.columns:
                                prog_counts = filtered_df['Programme Name'].value_counts().head(10)
                                fig4 = px.bar(y=prog_counts.index, x=prog_counts.values,
                                            title="Top 10 Programmes", orientation='h',
                                            color=prog_counts.values, color_continuous_scale='Magma')
                                charts_data.append({'title': 'Top 10 Programmes', 'fig': fig4})
                            
                            # Chart 5: Income vs Score
                            if 'Family Annual Income' in filtered_df.columns and 'Prequalification Percentage' in filtered_df.columns:
                                scatter_df = filtered_df.dropna(subset=['Family Annual Income', 'Prequalification Percentage']).head(200) # Sample for perf
                                fig5 = px.scatter(scatter_df, x='Family Annual Income', y='Prequalification Percentage',
                                                title="Income vs Merit Score Correlation",
                                                color='Category' if 'Category' in scatter_df.columns else None)
                                charts_data.append({'title': 'Income vs Merit Score Analysis', 'fig': fig5})

                        # Prepare insights & recommendations
                        insights = []
                        if include_insights:
                            top_state = filtered_df['erp20may_State'].mode()[0] if 'erp20may_State' in filtered_df.columns and not filtered_df.empty else "N/A"
                            top_prog = filtered_df['Programme Name'].mode()[0] if 'Programme Name' in filtered_df.columns and not filtered_df.empty else "N/A"
                            insights = [
                                f"<strong>Dominant Geography:</strong> {top_state} is the primary source of admissions, contributing significantly to the total volume.",
                                f"<strong>Flagship Program:</strong> {top_prog} leads in student enrollment, indicating high market demand.",
                                f"<strong>Quality Metric:</strong> Average merit score of {avg_sc:.1f}% reflects the academic standard of the intake.",
                                f"<strong>Economic Profile:</strong> Average family income stands at ₹{avg_inc:,.0f}, suggesting the target economic demographic."
                            ]
                        
                        recommendations = []
                        if include_recommendations:
                            recommendations = [
                                f"<strong>Geographic Expansion:</strong> While {filtered_df['erp20may_State'].mode()[0] if 'erp20may_State' in filtered_df.columns and not filtered_df.empty else 'N/A'} is strong, look for opportunities in adjacent high-potential states.",
                                "<strong>Scholarship Optimization:</strong> Align scholarship thresholds with the Income vs Score correlation data to maximize impact.",
                                "<strong>Program capacity:</strong> Review resource allocation for top 10 programs which account for the majority of admissions.",
                                "<strong>Digital Outreach:</strong> Target demographics similar to the current 'Average Admit' profile on social media platforms."
                            ]
                        
                        # Ensure charts are converted to image bytes before report generation
                        import plotly.io as pio
                        for chart in charts_data:
                            try:
                                if 'img_bytes' not in chart:
                                    chart['img_bytes'] = pio.to_image(chart['fig'], format='png', width=800, height=500)
                            except Exception as e:
                                st.warning(f"Chart conversion failed for '{chart.get('title','unknown')}': {e}")

                        # Generate HTML Report
                        html = generate_professional_html_report(
                            dashboard_name="Admission",
                            metrics=metrics, charts_data=charts_data,
                            insights=insights, recommendations=recommendations,
                            recipient_name=recipient_name
                        )
                        
                        # Generate Word Report
                        word_buffer = generate_word_report(
                            dashboard_name="Admission", metrics=metrics,
                            charts_data=charts_data, insights=insights,
                            recommendations=recommendations, recipient_name=recipient_name
                        )
                        
                        # Generate PPT Report
                        ppt_buffer = generate_ppt_report(
                            dashboard_name="Admission", metrics=metrics,
                            charts_data=charts_data, insights=insights,
                            recommendations=recommendations, recipient_name=recipient_name
                        )
                        
                        st.success("✅ Professional reports generated successfully!")
                        # Persist files to disk when debug is enabled
                        if locals().get('debug_mode'):
                            try:
                                import debug_utils
                                logger = debug_utils.get_logger()
                                html_path = debug_utils.save_buffer(html, f"Admission_Report_{timestamp}.html")
                                word_path = debug_utils.save_buffer(word_buffer, f"Admission_Report_{timestamp}.docx")
                                ppt_path = debug_utils.save_buffer(ppt_buffer, f"Admission_Report_{timestamp}.pptx")
                                logger.info(f"Saved reports: {html_path}, {word_path}, {ppt_path}")
                                st.info(f"Debug reports saved to debug_reports/")
                            except Exception as e:
                                st.warning(f"Failed to save debug reports: {e}")
                        st.markdown("### 📥 Download Reports")
                        
                        col_d1, col_d2, col_d3 = st.columns(3)
                        
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        
                        with col_d1:
                            b64_html = base64.b64encode(html.encode()).decode()
                            href_html = f'<a href="data:text/html;base64,{b64_html}" download="TMU_Admission_Report_{timestamp}.html"><button style="width:100%; background-color: #3b82f6; color: white; padding: 10px; border: none; border-radius: 5px; cursor: pointer;">� Download HTML Report</button></a>'
                            st.markdown(href_html, unsafe_allow_html=True)
                            
                        with col_d2:
                            st.download_button(
                                label="📝 Download Word Report",
                                data=word_buffer,
                                file_name=f"TMU_Admission_Report_{timestamp}.docx",
                                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                key="word_dl_adm"
                            )
                            
                        with col_d3:
                            st.download_button(
                                label="📊 Download PPT Presentation",
                                data=ppt_buffer,
                                file_name=f"TMU_Admission_Report_{timestamp}.pptx",
                                mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                                key="ppt_dl_adm"
                            )

                    except Exception as e:
                        st.error(f"Error generating report: {str(e)}")
                        st.exception(e)

        with tab10:
            st.header("🔬 Advanced Statistical Analysis")
            st.markdown("""
            <div style="background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 20px;">
                <h3 style="margin:0; color: #f8fafc;">📊 Data Science Workbench</h3>
                <p style="color: #94a3b8; margin: 5px 0 0 0;">Deep-dive analysis using Matplotlib, Seaborn, SciPy, and Statsmodels</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Prepare numeric data
            numeric_df = filtered_df.select_dtypes(include=[np.number]).dropna()
            
            if not numeric_df.empty and numeric_df.shape[1] > 1:
                # Advanced Statistical Tests
                st.subheader("📐 Statistical Tests & Hypothesis Validation")
                stat_col1, stat_col2 = st.columns(2)
                
                with stat_col1:
                    st.markdown("**📈 Distribution Analysis**")
                    target_col = st.selectbox("Select Variable for Distribution Analysis", numeric_df.columns)
                    
                    # Enhanced distribution plot with statistical annotations
                    fig_dist, ax = plt.subplots(figsize=(10, 6))
                    sns.histplot(data=numeric_df, x=target_col, kde=True, color='#8b5cf6', ax=ax, alpha=0.7)
                    
                    # Add statistical information
                    mean_val = numeric_df[target_col].mean()
                    median_val = numeric_df[target_col].median()
                    std_val = numeric_df[target_col].std()
                    
                    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
                    ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
                    ax.legend()
                    
                    ax.set_title(f"Distribution of {target_col}\n(Std Dev: {std_val:.2f})", color='white')
                    ax.set_xlabel(target_col, color='white')
                    ax.set_ylabel("Count", color='white')
                    ax.tick_params(colors='white')
                    fig_dist.patch.set_alpha(0)
                    ax.patch.set_alpha(0)
                    st.pyplot(fig_dist)
                    
                    # Statistical tests
                    if len(numeric_df[target_col]) >= 8:  # Normality test requires minimum sample size
                        # Normality test
                        shapiro_stat, shapiro_p = stats.shapiro(numeric_df[target_col].sample(min(5000, len(numeric_df[target_col]))))  # Limit sample size
                        
                        st.markdown(f"**Statistical Properties of {target_col}:**")
                        st.markdown(f"- Mean: **{mean_val:.2f}**")
                        st.markdown(f"- Median: **{median_val:.2f}**")
                        st.markdown(f"- Std Dev: **{std_val:.2f}**")
                        st.markdown(f"- Skewness: **{stats.skew(numeric_df[target_col]):.3f}** {'(Symmetrical)' if abs(stats.skew(numeric_df[target_col])) < 0.5 else '(Skewed)'})")
                        st.markdown(f"- Kurtosis: **{stats.kurtosis(numeric_df[target_col]):.3f}** {'(Normal)' if abs(stats.kurtosis(numeric_df[target_col])) < 0.5 else '(Heavy/Light Tailed)'})")
                        
                        if shapiro_p > 0.05:
                            st.success(f" Shapiro-Wilk Test: Data appears normally distributed (p={shapiro_p:.3f})")
                        else:
                            st.warning(f" Shapiro-Wilk Test: Data is not normally distributed (p={shapiro_p:.3f}). Consider non-parametric tests.")
                
                with stat_col2:
                    st.markdown("**🔬 Hypothesis Testing**")
                    # Compare two groups if categorical variables exist
                    categorical_cols = filtered_df.select_dtypes(include=['object']).columns
                    numeric_cols = numeric_df.columns
                    
                    if len(categorical_cols) > 0 and len(numeric_cols) > 0:
                        cat_col = st.selectbox("Select Categorical Variable", categorical_cols)
                        num_col = st.selectbox("Select Numeric Variable to Compare", numeric_cols)
                        
                        if cat_col in filtered_df.columns and num_col in filtered_df.columns:
                            # Filter out missing values
                            test_df = filtered_df[[cat_col, num_col]].dropna()
                            
                            if len(test_df[cat_col].unique()) >= 2 and len(test_df) >= 10:
                                unique_groups = test_df[cat_col].unique()[:2]  # Compare first two groups
                                group1_data = test_df[test_df[cat_col] == unique_groups[0]][num_col]
                                group2_data = test_df[test_df[cat_col] == unique_groups[1]][num_col]
                                
                                if len(group1_data) >= 5 and len(group2_data) >= 5:  # Minimum sample size
                                    # Perform t-test or Mann-Whitney U test based on normality
                                    try:
                                        # Check normality for both groups
                                        _, p1 = stats.shapiro(group1_data.sample(min(1000, len(group1_data))))
                                        _, p2 = stats.shapiro(group2_data.sample(min(1000, len(group2_data))))
                                        
                                        if p1 > 0.05 and p2 > 0.05:
                                            # Use t-test for normally distributed data
                                            t_stat, p_val = stats.ttest_ind(group1_data, group2_data)
                                            test_type = "Independent t-test"
                                        else:
                                            # Use Mann-Whitney U test for non-normal data
                                            t_stat, p_val = stats.mannwhitneyu(group1_data, group2_data)
                                            test_type = "Mann-Whitney U test"
                                        
                                        st.markdown(f"**{test_type} Results:**")
                                        st.markdown(f"- Comparing **{unique_groups[0]}** vs **{unique_groups[1]}**")
                                        st.markdown(f"- Test statistic: **{t_stat:.3f}**")
                                        st.markdown(f"- p-value: **{p_val:.3f}**")
                                        
                                        if p_val < 0.05:
                                            st.success(f" ✅ Statistically significant difference detected (p < 0.05)")
                                            diff_mean = group1_data.mean() - group2_data.mean()
                                            st.markdown(f"- Mean difference: **{diff_mean:.2f}**")
                                        else:
                                            st.info(f" ❌ No statistically significant difference (p ≥ 0.05)")
                                    except Exception as e:
                                        st.warning(f"Could not perform statistical test: {str(e)}")
                                else:
                                    st.info("Insufficient data in groups for statistical testing (minimum 5 samples per group)")
                            else:
                                st.info("Need at least 2 categories and 10 total samples for hypothesis testing")
                        else:
                            st.info("Selected columns not found in data")
                    else:
                        st.info("Need both categorical and numeric variables for hypothesis testing")
                
                st.markdown("---")
                # Enhanced Correlation Analysis
                st.subheader("🔗 Advanced Correlation Analysis")
                corr_col1, corr_col2 = st.columns(2)
                
                with corr_col1:
                    st.markdown("**🔥 Correlation Heatmap (Enhanced)**")
                    # Use Cached Correlation
                    corr_matrix = calculate_correlation_matrix(numeric_df)
                    
                    if not corr_matrix.empty:
                        # Create mask for upper triangle
                        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                        
                        fig_corr, ax = plt.subplots(figsize=(12, 8))
                        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5, 
                                  ax=ax, mask=mask, cbar_kws={"shrink": .8})
                        ax.set_title("Enhanced Feature Correlation Matrix", color='white')
                        ax.tick_params(colors='white')
                        plt.xticks(rotation=45)
                        plt.yticks(rotation=0)
                        fig_corr.patch.set_alpha(0)
                        ax.patch.set_alpha(0)
                        st.pyplot(fig_corr)
                        
                        # Identify strongest correlations
                        corr_pairs = []
                        for i in range(len(corr_matrix.columns)):
                            for j in range(i+1, len(corr_matrix.columns)):
                                corr_val = corr_matrix.iloc[i, j]
                                if abs(corr_val) > 0.3:  # Only show moderate to strong correlations
                                    corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_val))
                        
                        if corr_pairs:
                            corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                            st.markdown("**Strongest Correlations:**")
                            for col1, col2, corr_val in corr_pairs[:5]:  # Show top 5
                                strength = "Very Strong" if abs(corr_val) > 0.7 else "Strong" if abs(corr_val) > 0.5 else "Moderate"
                                direction = "Positive" if corr_val > 0 else "Negative"
                                st.markdown(f"• **{col1}** ↔ **{col2}**: {strength} {direction} correlation ({corr_val:.2f})")
                
                with corr_col2:
                    st.markdown("**📈 Regression Analysis**")
                    # Multiple regression options
                    x_vars = st.multiselect("Select Predictor Variables", numeric_df.columns, 
                                          default=[col for col in ['Family Annual Income', 'Prequalification Percentage'] if col in numeric_df.columns][:1])
                    y_var = st.selectbox("Select Target Variable", [col for col in numeric_df.columns if col not in x_vars], 
                                       index=0 if 'Prequalification Percentage' in numeric_df.columns and 'Prequalification Percentage' not in x_vars else 0)
                    
                    if x_vars and y_var and y_var in numeric_df.columns and all(var in numeric_df.columns for var in x_vars):
                        # Prepare data
                        reg_df = numeric_df[x_vars + [y_var]].dropna()
                        
                        if len(reg_df) >= len(x_vars) + 10:  # Adequate sample size
                            try:
                                X = reg_df[x_vars]
                                y = reg_df[y_var]
                                X = sm.add_constant(X)  # Add intercept
                                
                                # Fit OLS model
                                model = sm.OLS(y, X).fit()
                                
                                st.info(f"**Multiple Regression: {y_var} ~ {' + '.join(x_vars)}**")
                                
                                # Show key results
                                st.markdown(f"**Model Summary:**")
                                st.markdown(f"- R-squared: **{model.rsquared:.3f}**")
                                st.markdown(f"- Adjusted R-squared: **{model.rsquared_adj:.3f}**")
                                st.markdown(f"- F-statistic: **{model.fvalue:.2f}** (p={model.f_pvalue:.3f})")
                                
                                if model.f_pvalue < 0.05:
                                    st.success(" ✅ Overall model is statistically significant (p < 0.05)")
                                else:
                                    st.warning(" ❌ Overall model is not statistically significant (p ≥ 0.05)")
                                
                                # Show coefficient table (simplified)
                                coef_df = pd.DataFrame({
                                    'Variable': model.params.index,
                                    'Coefficient': model.params.values,
                                    'P-value': model.pvalues.values
                                })
                                coef_df['Significant'] = coef_df['P-value'] < 0.05
                                st.dataframe(coef_df.style.apply(lambda x: ['background-color: #10b981' if x.name == 'Significant' and x else '' for _ in x], axis=1))
                                
                            except Exception as e:
                                st.error(f"Error in regression analysis: {str(e)}")
                        else:
                            st.warning("Insufficient data for regression analysis (need more observations than predictors + 10)")
                    else:
                        st.info("Select variables for regression analysis")
                
                # Outlier Detection
                st.markdown("---")
                st.subheader("🔍 Outlier Detection & Data Quality")
                outlier_col1, outlier_col2 = st.columns(2)
                
                with outlier_col1:
                    st.markdown("**📊 Box Plot Analysis**")
                    outlier_var = st.selectbox("Select Variable for Outlier Detection", numeric_df.columns)
                    
                    if outlier_var in numeric_df.columns:
                        fig_box, ax = plt.subplots(figsize=(10, 4))
                        sns.boxplot(y=numeric_df[outlier_var], ax=ax, color='#8b5cf6')
                        ax.set_title(f"Outlier Detection for {outlier_var}", color='white')
                        ax.set_ylabel(outlier_var, color='white')
                        ax.tick_params(colors='white')
                        fig_box.patch.set_alpha(0)
                        ax.patch.set_alpha(0)
                        st.pyplot(fig_box)
                        
                        # Calculate outliers
                        Q1 = numeric_df[outlier_var].quantile(0.25)
                        Q3 = numeric_df[outlier_var].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_bound = Q1 - 1.5 * IQR
                        upper_bound = Q3 + 1.5 * IQR
                        
                        outliers = numeric_df[(numeric_df[outlier_var] < lower_bound) | (numeric_df[outlier_var] > upper_bound)]
                        outlier_percentage = len(outliers) / len(numeric_df) * 100
                        
                        st.markdown(f"**Outlier Statistics for {outlier_var}:**")
                        st.markdown(f"- Number of outliers: **{len(outliers)}** ({outlier_percentage:.1f}% of data)")
                        st.markdown(f"- Lower bound: **{lower_bound:.2f}**")
                        st.markdown(f"- Upper bound: **{upper_bound:.2f}**")
                        
                        if len(outliers) > 0:
                            st.warning(f" ⚠️ Found {len(outliers)} potential outliers. Consider investigating these data points.")
                        else:
                            st.success(" ✅ No significant outliers detected.")
                
                with outlier_col2:
                    st.markdown("**📈 Data Quality Metrics**")
                    # Missing data analysis
                    missing_data = filtered_df.isnull().sum()
                    missing_data_pct = (missing_data / len(filtered_df)) * 100
                    missing_df = pd.DataFrame({
                        'Missing Count': missing_data,
                        'Percentage': missing_data_pct
                    }).sort_values('Percentage', ascending=False)
                    
                    missing_df = missing_df[missing_df['Percentage'] > 0]  # Only show columns with missing data
                    
                    if not missing_df.empty:
                        st.markdown("**Missing Data Analysis:**")
                        st.dataframe(missing_df.style.format({'Percentage': "{:.1f}%"}).background_gradient(cmap='Reds'))
                        
                        # Data quality score
                        total_cells = filtered_df.size
                        missing_cells = missing_data.sum()
                        data_quality_score = (1 - missing_cells/total_cells) * 100
                        
                        st.markdown(f"**Overall Data Quality Score: {data_quality_score:.1f}%**")
                        
                        if data_quality_score > 90:
                            st.success(" ✅ Excellent data quality")
                        elif data_quality_score > 75:
                            st.info(" ℹ️ Good data quality with minor gaps")
                        else:
                            st.warning(" ⚠️ Data quality concerns - consider data cleaning")
                    else:
                        st.success(" ✅ No missing data detected - excellent data completeness")
                        st.markdown("**Overall Data Quality Score: 100.0%**")
            else:
                st.warning("Not enough numeric data for statistical analysis. Need at least 2 numeric columns with data.")
    
    except Exception as e:
        st.error(f"Error displaying dashboard content: {str(e)}")

# Allow direct execution for testing
if __name__ == "__main__":
    render_admission_dashboard()