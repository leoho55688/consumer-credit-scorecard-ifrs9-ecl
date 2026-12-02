# Consumer Credit Scorecard & IFRS 9 Expected Credit Loss (ECL) Model

An end-to-end retail credit risk modeling and provisioning pipeline built with **MySQL 8.0+**, **Python (pandas, scikit-learn, SciPy)**, and **Excel (OpenPyXL)**. Designed around **HKMA (Hong Kong Monetary Authority)** retail credit risk governance and **IFRS 9** accounting standards, this project covers cohort extraction, Weight of Evidence (WoE) scorecard development, Points-to-Double-Odds (PDO) score scaling, and portfolio-level Expected Credit Loss (ECL = PD × LGD × EAD) simulation.

---

## Project Architecture

```text
LendingClub CSVs ──▶ MySQL 8.0+ (CTEs & Window Functions)
                          │
                          ├──▶ model_cohort (221,824 matured loans | 20.38% Bad Rate)
                          │         │
                          │         ▼
                          │    WoE Binning & IV Selection (IV >= 0.02)
                          │         │
                          │         ▼
                          │    Logistic Regression PD Model + PDO=20 Score Scaling
                          │
                          └──▶ active_portfolio (27,575 current loans | $214.41M EAD)
                                    │
                                    ▼
                               IFRS 9 ECL Engine (ECL = PD × 45% LGD × EAD)
                                    │
                                    ▼
                               IFRS9_ECL_Portfolio_Summary.xlsx (Tiers A–E & Chart)
```

---

## Key Results & Model Governance Summary

### 1. Cohort & Data Engineering (MySQL)
* **Source Dataset:** LendingClub Loan Data (250,000 records ingested into MySQL via `SQLAlchemy` + `PyMySQL`).
* **Default Definition:** Aligned with HKMA / Basel 90+ Days Past Due (DPD) and Charge-Off criteria (`Charged Off`, `Default`, `Late (31-120 days)` mapped to `1`; `Fully Paid` mapped to `0`).
* **SQL Feature Engineering:** Built multi-step Common Table Expressions (CTEs) and window functions (`ROW_NUMBER()`, `LAG()`) partitioned by borrower to reconstruct facility sequence, prior delinquency history, and previous loan exposure.
* **Cohort Split:**
  * **Modeling Cohort (`model_cohort`):** `221,824` matured loans (`20.38%` overall default rate).
  * **Active Portfolio (`active_portfolio`):** `27,575` current loans reserved for IFRS 9 ECL simulation.

### 2. Application Scorecard Performance (Python)
* **Leakage Prevention:** Excluded post-origination and pricing variables (`int_rate`, `grade`, `sub_grade`, `out_prncp`) so the model reflects true application-time underwriting.
* **Feature Selection (IV ≥ 0.02):** Retained 8 predictive features out of 17 candidates:
  * `term_months` (IV: `0.3401`), `dti` (IV: `0.0875`), `loan_amnt` (IV: `0.0507`), `inq_last_6mths` (IV: `0.0311`), `annual_inc` (IV: `0.0265`), `home_ownership` (IV: `0.0253`), `purpose` (IV: `0.0221`), `revol_util` (IV: `0.0219`).
* **Out-of-Sample Validation Metrics (70/30 Stratified Split):**
  * **Train ROC-AUC:** `0.6982`
  * **Test ROC-AUC:** `0.6964` (minimal train-test spread confirms strong generalization)
  * **Test Gini Coefficient:** `0.3928`
  * **Test KS Statistic:** `29.16%` (`0.2916`)
* **PDO Score Scaling:** Calibrated log-odds to a `300–850` credit score range using **PDO = 20** and **Base Score = 600 at 50:1 Good:Bad odds** (Non-default mean score: `533.7` vs. Default mean score: `518.5`).

### 3. IFRS 9 Expected Credit Loss (ECL) Simulation
Simulated 12-month Expected Credit Loss across the active portfolio (N = 27,575 facilities) using ECL = PD × LGD × EAD, assuming a standard **45% LGD** for unsecured retail exposures and current outstanding principal (`out_prncp`) as **EAD**:

| Risk Tier | IFRS 9 Staging | Underwriting Policy | Accounts | Portfolio Share | Avg Score | Avg 12M PD | Total EAD (\$) | Total IFRS 9 ECL (\$) | ECL Coverage |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier A (Super Prime)** | Stage 1 (12M ECL) | Auto-Approve / Best Rate | 2 | 0.01% | 556.5 | 8.19% | \$1,021.96 | \$37.94 | 3.71% |
| **Tier B (Prime)** | Stage 1 (12M ECL) | Auto-Approve / Standard Rate | 19 | 0.07% | 545.8 | 11.63% | \$53,558.69 | \$2,794.83 | 5.22% |
| **Tier C (Near-Prime)** | Stage 1 (12M ECL) | Approve / Risk-Based Pricing | 922 | 3.34% | 528.4 | 19.35% | \$7,655,192.28 | \$668,832.40 | 8.74% |
| **Tier D (Subprime)** | Stage 2 (SICR Watch) | Manual Review / Income Proof | 6,833 | 24.78% | 515.6 | 27.22% | \$57,183,197.60 | \$6,991,531.00 | 12.23% |
| **Tier E (High Risk)** | Stage 2 (SICR Watch) | Decline / Tighten Cutoff | 19,799 | 71.80% | 495.9 | 42.58% | \$149,518,180.99 | \$28,423,120.00 | 19.01% |
| **Total / Portfolio Avg** | — | — | **27,575** | **100.0%** | **502.0** | **37.65%** | **\$214,411,151.52** | **\$36,086,315.12** | **16.83%** |

---

## Repository Structure

```text
├── config.py                          # Centralized MySQL connection engine
├── sql/
│   ├── 01_init_schema.sql             # Database index setup
│   └── 02_feature_engineering.sql     # CTEs, window functions, and cohort tables
├── 00_download_dataset.py             # Download LendingClub CSV via kagglehub
├── 01_load_mysql.py                   # Ingests LendingClub CSV into MySQL & indexes borrower_id
├── 02_run_mysql_sql.py                # Executes MySQL CTEs & window functions (ROW_NUMBER, LAG)
├── 03_build_scorecard.py              # WoE/IV feature selection, Logistic Regression, AUC/Gini/KS, PDO scaling
├── 04_ifrs9_ecl_excel.py              # Scores active portfolio, computes ECL, exports formatted Excel report
├── scorecard_artifacts.pkl            # Serialized WoE mappings, trained model, and PDO parameters
├── IFRS9_ECL_Portfolio_Summary.xlsx   # Executive Excel workbook with conditional formatting & bar chart
└── README.md
```

---

## How to Run

### 1. Prerequisites
* Python 3.9+
* MySQL Server 8.0+ (required for SQL window functions)

### 2. Setup Environment & Database
```bash
# Activate virtual environment and install dependencies
pip install -r requirements.txt
```
Create the MySQL schema:
```sql
CREATE DATABASE IF NOT EXISTS lending_club_credit_risk;
```

### 3. Execute Pipeline Sequentially
Update your MySQL credentials (`DB_USER`, `DB_PASS`) in scripts `01` through `04`, then run:
```bash
python 00_download_dataset.py
python 01_load_mysql.py
python 02_run_mysql_sql.py
python 03_build_scorecard.py
python 04_ifrs9_ecl_excel.py
```

---

## Future Enhancements (Production Roadmap)
* **Macroeconomic Overlay (IFRS 9 Forward-Looking Adjustment):** Incorporate HK macroeconomic scenarios (Base, Upturn, Downturn GDP/unemployment forecasts) to convert Point-in-Time (PiT) 12-month PDs into multi-year Lifetime PD curves for Stage 2 accounts.
* **Population Stability Index (PSI):** Add automated PSI monitoring to track score distribution drift between origination cohorts and current vintages.
* **Reject Inference:** Integrate the LendingClub rejected loans dataset to adjust for selection bias in through-the-door applicant scoring.
