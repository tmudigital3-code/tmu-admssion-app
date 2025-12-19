# Admission Analytics Suite

A comprehensive interactive dashboard suite for analyzing Admission, Applicant, and Enquiry data. This application is built with Streamlit and provides a unified interface to access deep analytics across different domains of the admission process.

## 📊 Dashboards Included

This suite consolidates three powerful analytical modules:

### 1. 🏫 Admission Dashboard
Analyze comprehensive admission data to gain insights into:
- Key Performance Indicators (KPIs)
- Enrollment trends over time
- Demographic distributions
- Comparative analysis across different programs/courses

### 2. 🎓 Applicant Dashboard
Explore applicant profiles and behavior:
- Demographic breakdowns of applicants
- Performance metrics and test scores
- Geographic distribution
- Success and rejection analysis

### 3. 📞 Enquiry Dashboard
Track and optimize the pre-admission engagement:
- Enquiry volume tracking
- Channel effectiveness analysis
- Conversion rates from enquiry to application
- Response time metrics

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. Clone or download this repository
2. Navigate to the project directory
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Application

You can start the application using the provided batch file (Windows) or via command line.

**Option 1: Using the Batch File (Windows)**
Double-click `run_master_dashboard.bat` or run it from the command line:
```cmd
run_master_dashboard.bat
```

**Option 2: Using Command Line**
```bash
streamlit run master_dashboard.py
```

The application will launch in your default web browser (typically at `http://localhost:8501`).

Upload notes:
- The dashboards now accept multiple CSV or Excel files at once via the sidebar uploaders.
- Supported file types: `csv`, `xlsx`, `xls`. When multiple files are uploaded they are concatenated before analysis.
- Reports (HTML/Word/PPT) now pre-generate chart images before packaging, reducing intermittent missing-chart issues. If a chart fails to convert it will be shown as a placeholder and a warning will be displayed during report generation.
- Debugging: enable "Enable Debug Mode" in the Report tab to save generated HTML/Word/PPT to `debug_reports/` and collect logs at `debug_reports/report_generation.log`. Use this when reports intermittently miss charts.

## 🛠️ Technologies Used

- **Streamlit**: For the interactive web interface
- **Pandas**: For data manipulation and analysis
- **Plotly & Matplotlib**: For data visualization
- **Seaborn**: For statistical data visualization

## 📂 Project Structure

- `master_dashboard.py`: Main entry point and navigation controller
- `admission_dashboard_module.py`: Logic for the Admission Dashboard
- `applicant_dashboard_module.py`: Logic for the Applicant Dashboard
- `enquiry_dashboard_module.py`: Logic for the Enquiry Dashboard
- `requirements.txt`: List of Python dependencies
