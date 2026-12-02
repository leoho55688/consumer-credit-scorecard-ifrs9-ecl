-- 02_feature_engineering.sql
-- Reconstructs borrower history using MySQL 8.0+ CTEs & Window Functions
-- Outputs: model_cohort (matured loans) & active_portfolio (current loans for IFRS 9 ECL)

DROP TABLE IF EXISTS borrower_features;
DROP TABLE IF EXISTS model_cohort;
DROP TABLE IF EXISTS active_portfolio;

CREATE TABLE borrower_features AS
WITH cleaned_loans AS (
    SELECT 
        CAST(id AS CHAR(50)) AS loan_id,
        borrower_id,
        CAST(loan_amnt AS DECIMAL(12,2)) AS loan_amnt,
        CAST(out_prncp AS DECIMAL(12,2)) AS out_prncp,
        CAST(TRIM(REPLACE(term, 'months', '')) AS UNSIGNED) AS term_months,
        CAST(TRIM(REPLACE(int_rate, '%', '')) AS DECIMAL(6,2)) AS int_rate,
        grade,
        home_ownership,
        CAST(annual_inc AS DECIMAL(14,2)) AS annual_inc,
        purpose,
        CAST(dti AS DECIMAL(8,2)) AS dti,
        COALESCE(delinq_2yrs, 0) AS delinq_2yrs,
        COALESCE(inq_last_6mths, 0) AS inq_last_6mths,
        COALESCE(open_acc, 0) AS open_acc,
        COALESCE(pub_rec, 0) AS pub_rec,
        CAST(COALESCE(revol_bal, 0) AS DECIMAL(14,2)) AS revol_bal,
        CAST(TRIM(REPLACE(revol_util, '%', '')) AS DECIMAL(6,2)) AS revol_util,
        COALESCE(total_acc, 0) AS total_acc,
        STR_TO_DATE(CONCAT('01-', issue_d), '%d-%b-%Y') AS issue_date,
        loan_status,
        -- HKMA / Basel 90+ DPD & Charge-off Default Definition
        CASE 
            WHEN loan_status IN ('Charged Off', 'Default', 'Late (31-120 days)', 
                                 'Does not meet the credit policy. Status:Charged Off') THEN 1
            WHEN loan_status IN ('Fully Paid', 
                                 'Does not meet the credit policy. Status:Fully Paid') THEN 0
            ELSE NULL
        END AS default_flag
    FROM raw_loans
    WHERE loan_amnt IS NOT NULL 
      AND annual_inc > 0
      AND issue_d IS NOT NULL
)
SELECT 
    *,
    -- Window Function 1: Chronological application sequence per borrower
    ROW_NUMBER() OVER (
        PARTITION BY borrower_id 
        ORDER BY issue_date ASC, loan_id ASC
    ) AS loan_seq,
    -- Window Function 2: Historical delinquency from previous facility
    LAG(delinq_2yrs, 1, 0) OVER (
        PARTITION BY borrower_id 
        ORDER BY issue_date ASC, loan_id ASC
    ) AS prev_delinq_2yrs,
    -- Window Function 3: Previous loan exposure
    LAG(loan_amnt, 1, 0) OVER (
        PARTITION BY borrower_id 
        ORDER BY issue_date ASC, loan_id ASC
    ) AS prev_loan_amnt,
    -- Derogatory credit flag
    CASE 
        WHEN delinq_2yrs > 0 OR pub_rec > 0 THEN 1 
        ELSE 0 
    END AS derogatory_flag
FROM cleaned_loans;

-- Matured Cohort for Application Scorecard Training
CREATE TABLE model_cohort AS 
SELECT * FROM borrower_features WHERE default_flag IS NOT NULL;

-- Active Portfolio for IFRS 9 ECL Simulation
CREATE TABLE active_portfolio AS 
SELECT * FROM borrower_features WHERE loan_status = 'Current';
