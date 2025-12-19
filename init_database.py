import pandas as pd
import sqlite3
import os

def init_db():
    print("Initializing Database...")
    
    base_dir = os.getcwd()
    db_path = os.path.join(base_dir, "tmu_analytics.db")
    
    # 1. Admissions Data
    adm_csv_rel = "sample dataset/admission data/2025 admissions  - primary only (1).csv"
    adm_csv_path = os.path.join(base_dir, adm_csv_rel)

    # 2. Enquiry Data
    enq_csv_rel = "sample dataset/enquiry/all enquiry - Sheet1.csv"
    enq_csv_path = os.path.join(base_dir, enq_csv_rel)
    
    # 3. Applicant Data
    app_dir = os.path.join(base_dir, "sample dataset", "applicant")

    conn = sqlite3.connect(db_path)

    # PROCESS ADMISSIONS
    if os.path.exists(adm_csv_path):
        try:
            print(f"Loading Admissions: {adm_csv_path}")
            df_adm = pd.read_csv(adm_csv_path, encoding='utf-8', on_bad_lines='skip')
            df_adm.columns = df_adm.columns.str.strip()
            
            # Deduplicate columns
            new_cols = []
            seen = set()
            for col in df_adm.columns:
                c_lower = col.lower()
                if c_lower in seen:
                    counter = 1
                    while f"{col}_{counter}".lower() in seen:
                        counter += 1
                    new_col = f"{col}_{counter}"
                    new_cols.append(new_col)
                    seen.add(new_col.lower())
                else:
                    new_cols.append(col)
                    seen.add(c_lower)
            df_adm.columns = new_cols

            # Basic Date Prep
            if 'Date of Admission' in df_adm.columns:
                df_adm['Date of Admission'] = pd.to_datetime(df_adm['Date of Admission'], errors='coerce')
                df_adm['Month'] = df_adm['Date of Admission'].dt.to_period('M').astype(str)
            
            # Additional processing
            if 'enquiry date' in df_adm.columns:
                 df_adm['enquiry date'] = pd.to_datetime(df_adm['enquiry date'], errors='coerce')
            
            # Calculate days to admission if possible
            if 'Date of Admission' in df_adm.columns and 'enquiry date' in df_adm.columns:
                df_adm['Days_to_Admission'] = (df_adm['Date of Admission'] - df_adm['enquiry date']).dt.days

            print("Saving admissions to DB...")
            df_adm.to_sql('admissions', conn, if_exists='replace', index=False)
        except Exception as e:
            print(f"Error processing admissions: {e}")
    else:
        print(f"Warning: Admission CSV not found at {adm_csv_path}")

    # PROCESS ENQUIRIES
    if os.path.exists(enq_csv_path):
        try:
            print(f"Loading Enquiries: {enq_csv_path}")
            df_enq = pd.read_csv(enq_csv_path, encoding='utf-8', on_bad_lines='skip')
            df_enq.columns = df_enq.columns.str.strip()
            print("Saving enquiries to DB...")
            df_enq.to_sql('enquiries', conn, if_exists='replace', index=False)
        except Exception as e:
            print(f"Error processing enquiries: {e}")
    else:
        print(f"Warning: Enquiry CSV not found at {enq_csv_path}")

    # PROCESS APPLICANTS
    if os.path.exists(app_dir):
        try:
            app_files = [f for f in os.listdir(app_dir) if f.endswith('.csv')]
            app_dfs = []
            for f in app_files:
                f_path = os.path.join(app_dir, f)
                print(f"Loading Applicant File: {f_path}")
                try:
                    d = pd.read_csv(f_path, encoding='utf-8', on_bad_lines='skip')
                    app_dfs.append(d)
                except:
                    pass
            
            if app_dfs:
                df_app = pd.concat(app_dfs, ignore_index=True)
                df_app.columns = df_app.columns.str.strip()
                print(f"Saving {len(df_app)} applicants to DB...")
                df_app.to_sql('applicants', conn, if_exists='replace', index=False)
            else:
                print("No applicant CSVs found.")
        except Exception as e:
            print(f"Error processing applicants: {e}")
    else:
        print(f"Warning: Applicant dir not found at {app_dir}")

    conn.close()
    print("Database initialization complete.")

if __name__ == "__main__":
    init_db()
