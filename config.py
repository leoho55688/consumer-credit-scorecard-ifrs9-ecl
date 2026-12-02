from sqlalchemy import create_engine, text

# --- MySQL Configuration ---
DB_USER = "root"
DB_PASS = "password"
DB_HOST = "localhost"
DB_PORT = "3306"
DB_NAME = "lending_club_credit_risk"

DATABASE_URL = (
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)
engine = create_engine(DATABASE_URL)

def execute_sql_file(filepath, conn):
    with open(filepath, "r", encoding="utf-8") as f:
        sql_script = f.read()
    for stmt in sql_script.split(";"):
        stmt = stmt.strip()
        if stmt:
            conn.execute(text(stmt))