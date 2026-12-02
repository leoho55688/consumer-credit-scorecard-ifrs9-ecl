import pickle
import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from sqlalchemy import create_engine

from config import engine

# 1. Load Scorecard Artifacts & Active Portfolio
print("Loading scorecard artifacts and active_portfolio from MySQL...")
with open("scorecard_artifacts.pkl", "rb") as f:
    artifacts = pickle.load(f)

selected_features = artifacts["selected_features"]
woe_transformers = artifacts["woe_transformers"]
clf = artifacts["model"]
pdo_params = artifacts["pdo_params"]
metrics = artifacts["metrics"]

df_active = pd.read_sql("SELECT * FROM active_portfolio", engine)


# 2. Apply WoE Transformations & Predict PD + Credit Score
def apply_woe(series, woe_map, bin_edges=None, is_numeric=True):
    if is_numeric:
        if bin_edges is not None:
            binned = (
                pd.cut(series, bins=bin_edges, include_lowest=True)
                .astype(str)
                .fillna("Missing")
            )
        else:
            binned = series.fillna(-999).astype(str)
    else:
        binned = series.fillna("Missing").astype(str)
    return binned.map(woe_map).fillna(0.0)


X_active_woe = pd.DataFrame(index=df_active.index)
for col in selected_features:
    meta = woe_transformers[col]
    X_active_woe[col] = apply_woe(
        df_active[col], meta["woe_map"], meta["bin_edges"], meta["is_numeric"]
    )

df_active["pd_12m"] = clf.predict_proba(X_active_woe)[:, 1]

# PDO Score Scaling (PDO=20, Base=600 at 50:1 Odds)
factor = pdo_params["factor"]
offset = pdo_params["offset"]
pd_clipped = np.clip(df_active["pd_12m"], 1e-6, 1 - 1e-6)
df_active["credit_score"] = np.clip(
    np.round(offset + factor * np.log((1.0 - pd_clipped) / pd_clipped)),
    300,
    850,
).astype(int)

# 3. Assign Risk Tiers (Tier A to Tier E) Calibrated to Your Portfolio Score Distribution (457 - 576)
# Using quantile/score cutoffs so all 5 tiers are well-populated and risk-ordered
bins = [0, 510, 525, 540, 555, 900]
labels = [
    "Tier E (High Risk)",
    "Tier D (Subprime)",
    "Tier C (Near-Prime)",
    "Tier B (Prime)",
    "Tier A (Super Prime)",
]
df_active["risk_tier"] = pd.cut(
    df_active["credit_score"], bins=bins, labels=labels, right=False
)

# Order tiers from A -> E for executive reporting
tier_order = [
    "Tier A (Super Prime)",
    "Tier B (Prime)",
    "Tier C (Near-Prime)",
    "Tier D (Subprime)",
    "Tier E (High Risk)",
]
df_active["risk_tier"] = pd.Categorical(
    df_active["risk_tier"], categories=tier_order, ordered=True
)

# 4. IFRS 9 ECL Calculation: ECL = PD * LGD * EAD
LGD_UNSECURED = 0.45  # Standard 45% LGD assumption for unsecured retail loans
df_active["lgd"] = LGD_UNSECURED
# Use current outstanding principal as EAD (fallback to loan_amnt if 0)
df_active["ead"] = np.where(
    df_active["out_prncp"] > 0, df_active["out_prncp"], df_active["loan_amnt"]
)
df_active["ecl"] = df_active["pd_12m"] * df_active["lgd"] * df_active["ead"]

# Map IFRS 9 Stage & Underwriting Policy Action
stage_map = {
    "Tier A (Super Prime)": ("Stage 1 (12M ECL)", "Auto-Approve / Best Rate"),
    "Tier B (Prime)": ("Stage 1 (12M ECL)", "Auto-Approve / Standard Rate"),
    "Tier C (Near-Prime)": ("Stage 1 (12M ECL)", "Approve / Risk-Based Pricing"),
    "Tier D (Subprime)": (
        "Stage 2 (SICR Watch)",
        "Manual Review / Income Proof",
    ),
    "Tier E (High Risk)": (
        "Stage 2 (SICR Watch)",
        "Decline / Tighten Cutoff",
    ),
}

# 5. Aggregate Risk-Tier Summary Table
summary = (
    df_active.groupby("risk_tier", observed=False)
    .agg(
        account_count=("loan_id", "count"),
        avg_score=("credit_score", "mean"),
        avg_pd=("pd_12m", "mean"),
        avg_lgd=("lgd", "mean"),
        total_ead=("ead", "sum"),
        total_ecl=("ecl", "sum"),
    )
    .reset_index()
)

total_accounts = summary["account_count"].sum()
summary["portfolio_share"] = summary["account_count"] / total_accounts
summary["ecl_coverage_pct"] = summary["total_ecl"] / summary["total_ead"]
summary["ifrs9_stage"] = summary["risk_tier"].map(lambda x: stage_map[x][0])
summary["credit_policy"] = summary["risk_tier"].map(lambda x: stage_map[x][1])

# Reorder columns for clean presentation
summary_export = summary[[
    "risk_tier",
    "ifrs9_stage",
    "credit_policy",
    "account_count",
    "portfolio_share",
    "avg_score",
    "avg_pd",
    "avg_lgd",
    "total_ead",
    "total_ecl",
    "ecl_coverage_pct",
]].copy()

summary_export.columns = [
    "Risk Tier",
    "IFRS 9 Staging",
    "Underwriting Action",
    "Account Count",
    "Portfolio Share",
    "Avg Credit Score",
    "Avg 12M PD",
    "LGD Assumption",
    "Total EAD ($)",
    "Total IFRS 9 ECL ($)",
    "ECL Coverage (%)",
]

print("\n--- IFRS 9 Portfolio Expected Credit Loss (ECL) Summary ---")
print(summary_export.to_string(index=False))
print(f"\nTotal Portfolio EAD : ${summary_export['Total EAD ($)'].sum():,.2f}")
print(
    f"Total Portfolio ECL : ${summary_export['Total IFRS 9 ECL ($)'].sum():,.2f}"
)
print(
    f"Overall ECL Rate    : {(summary_export['Total IFRS 9 ECL ($)'].sum() / summary_export['Total EAD ($)'].sum()):.2%}"
)

# 6. Export Formatted Excel Report with Conditional Formatting & Bar Chart
excel_file = "IFRS9_ECL_Portfolio_Summary.xlsx"
with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    summary_export.to_excel(
        writer, sheet_name="Executive_ECL_Summary", index=False, startrow=3
    )

    # Tab 2: Governance & Validation Metrics
    gov_df = pd.DataFrame({
        "Metric / Parameter": [
            "Model Type",
            "Out-of-Sample ROC-AUC",
            "Out-of-Sample Gini Coefficient",
            "Out-of-Sample KS Statistic",
            "Points to Double Odds (PDO)",
            "Base Score / Base Odds",
            "Unsecured Retail LGD Assumption",
            "Active Portfolio Size (Accounts)",
            "Total Portfolio Exposure (EAD)",
            "Total Expected Credit Loss (ECL)",
        ],
        "Value": [
            "WoE Logistic Regression Application Scorecard",
            f"{metrics['test_auc']:.4f}",
            f"{metrics['test_gini']:.4f}",
            f"{metrics['test_ks']:.2%}",
            f"{pdo_params['PDO']} points",
            f"{pdo_params['BASE_SCORE']} at {int(pdo_params['BASE_ODDS'])}:1 Good:Bad Odds",
            f"{LGD_UNSECURED:.0%}",
            f"{total_accounts:,}",
            f"${summary_export['Total EAD ($)'].sum():,.2f}",
            f"${summary_export['Total IFRS 9 ECL ($)'].sum():,.2f}",
        ],
    })
    gov_df.to_excel(
        writer, sheet_name="Model_Governance", index=False, startrow=2
    )

    # Tab 3: Sample Loan-Level Scored Accounts
    sample_cols = [
        "loan_id",
        "borrower_id",
        "term_months",
        "dti",
        "loan_amnt",
        "annual_inc",
        "credit_score",
        "risk_tier",
        "pd_12m",
        "lgd",
        "ead",
        "ecl",
    ]
    df_active[sample_cols].head(1000).to_excel(
        writer, sheet_name="Loan_Level_Sample", index=False
    )

# Apply OpenPyXL Styling, Totals Row, Conditional Formatting, and Bar Chart
wb = openpyxl.load_workbook(excel_file)
ws = wb["Executive_ECL_Summary"]

# Title Banner
ws["A1"] = "Retail Credit Scorecard & IFRS 9 Expected Credit Loss (ECL) Summary"
ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="1F4E78")
ws["A2"] = (
    "Methodology: WoE Logistic Regression PD | PDO=20 Scaling | ECL = PD × LGD (45%) × EAD"
)
ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="595959")

# Header Styling (Row 4)
header_fill = PatternFill(
    start_color="1F4E78", end_color="1F4E78", fill_type="solid"
)
header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
thin_border = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)

for col_idx in range(1, 12):
    cell = ws.cell(row=4, column=col_idx)
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(
        horizontal="center", vertical="center", wrap_text=True
    )
    cell.border = thin_border
ws.row_dimensions[4].height = 28

# Data Rows Formatting (Rows 5 to 9)
for row_idx in range(5, 10):
    ws.cell(row=row_idx, column=4).number_format = "#,##0"
    ws.cell(row=row_idx, column=5).number_format = "0.0%"
    ws.cell(row=row_idx, column=6).number_format = "0.0"
    ws.cell(row=row_idx, column=7).number_format = "0.00%"
    ws.cell(row=row_idx, column=8).number_format = "0.0%"
    ws.cell(row=row_idx, column=9).number_format = "$#,##0"
    ws.cell(row=row_idx, column=10).number_format = "$#,##0"
    ws.cell(row=row_idx, column=11).number_format = "0.00%"
    for col_idx in range(1, 12):
        ws.cell(row=row_idx, column=col_idx).border = thin_border

# Add Total / Portfolio Weighted Row (Row 10)
ws["A10"] = "Total / Portfolio Average"
ws["D10"] = "=SUM(D5:D9)"
ws["E10"] = "=SUM(E5:E9)"
ws["F10"] = "=SUMPRODUCT(D5:D9,F5:F9)/D10"
ws["G10"] = "=SUMPRODUCT(I5:I9,G5:G9)/I10"
ws["H10"] = "=AVERAGE(H5:H9)"
ws["I10"] = "=SUM(I5:I9)"
ws["J10"] = "=SUM(J5:J9)"
ws["K10"] = "=J10/I10"

total_fill = PatternFill(
    start_color="D9E1F2", end_color="D9E1F2", fill_type="solid"
)
total_font = Font(name="Calibri", size=11, bold=True)
for col_idx in range(1, 12):
    c = ws.cell(row=10, column=col_idx)
    c.fill = total_fill
    c.font = total_font
    c.border = thin_border

ws["D10"].number_format = "#,##0"
ws["E10"].number_format = "0.0%"
ws["F10"].number_format = "0.0"
ws["G10"].number_format = "0.00%"
ws["H10"].number_format = "0.0%"
ws["I10"].number_format = "$#,##0"
ws["J10"].number_format = "$#,##0"
ws["K10"].number_format = "0.00%"

color_scale = ColorScaleRule(
start_type="min",
start_color="63BE7B",
mid_type="percentile",
mid_value=50,
mid_color="FFEB84",
end_type="max",
end_color="F8696B",
)
ws.conditional_formatting.add("J5:J9", color_scale)
ws.conditional_formatting.add("G5:G9", color_scale)

chart = BarChart()
chart.type = "col"
chart.style = 10
chart.title = "IFRS 9 Expected Credit Loss (ECL) by Risk Tier"
chart.y_axis.title = "Expected Credit Loss ($)"
chart.x_axis.title = "Credit Scorecard Risk Tier"
chart.legend = None
data_ref = Reference(ws, min_col=10, min_row=4, max_row=9)
cats_ref = Reference(ws, min_col=1, min_row=5, max_row=9)
chart.add_data(data_ref, titles_from_data=True)
chart.set_categories(cats_ref)
chart.width = 18
chart.height = 10
ws.add_chart(chart, "A13")

for col in ws.columns:
    max_len = 0
    col_letter = get_column_letter(col[0].column)
    for cell in col:
        if cell.row >= 4 and cell.value is not None:
            val_str = str(cell.value)
            if not val_str.startswith("="):
                max_len = max(max_len, len(val_str))
                ws.column_dimensions[col_letter].width = max(max_len + 4, 14)
wb.save(excel_file)
print(
    f"\nSuccessfully generated '{excel_file}' with conditional formatting and Bar Chart!"
)