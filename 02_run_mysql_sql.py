import pandas as pd
from sqlalchemy import create_engine, text

from config import engine, execute_sql_file

print("Executing sql/02_feature_engineering.sql...")
with engine.begin() as conn:
    execute_sql_file("sql/02_feature_engineering.sql", conn)

# Verify row counts and default rate
summary = pd.read_sql(
    """
    SELECT 
        (SELECT COUNT(*) FROM model_cohort) AS model_rows,
        (SELECT AVG(default_flag) FROM model_cohort) AS default_rate,
        (SELECT COUNT(*) FROM active_portfolio) AS active_rows
""",
    engine,
)

print(
    f"Modeling Cohort saved: {summary['model_rows'][0]:,} rows | Default Rate: {summary['default_rate'][0]:.2%}"
)
print(
    f"Active Portfolio saved: {summary['active_rows'][0]:,} rows (for IFRS 9 ECL)"
)
