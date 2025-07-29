import snowflake.connector
from pathlib import Path
from config import SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, SNOWFLAKE_ACCOUNT, SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA
import pandas as pd


def run_sql_file(file_path: str):
    """Executes a SQL script from file on Snowflake."""
    with open(file_path, "r") as f:
        query = f.read()

    conn = snowflake.connector.connect(
        user=SNOWFLAKE_USER,
        password=SNOWFLAKE_PASSWORD,
        account=SNOWFLAKE_ACCOUNT,
        warehouse=SNOWFLAKE_WAREHOUSE,
        database=SNOWFLAKE_DATABASE,
        schema=SNOWFLAKE_SCHEMA
    )
    cur = conn.cursor()
    try:
        cur.execute(query)
        print("SQL script executed successfully.")
    finally:
        cur.close()
        conn.close()


def fetch_data(query: str) -> pd.DataFrame:
    """Fetches data as a DataFrame from Snowflake."""
    conn = snowflake.connector.connect(
    user=SNOWFLAKE_USER,
    password=SNOWFLAKE_PASSWORD,
    account=SNOWFLAKE_ACCOUNT,
    warehouse=SNOWFLAKE_WAREHOUSE,
    database=SNOWFLAKE_DATABASE,
    schema=SNOWFLAKE_SCHEMA
    )
    cur = conn.cursor()
    try:
        cur.execute(query)
        df = cur.fetch_pandas_all()
        return df
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    # Run SQL to refresh the joined table/view
    #run_sql_file("sql/join_gsc_ads.sql")

    # Fetch latest data from Snowflake
    df = fetch_data("SELECT * FROM CORE.SANDBOX.JOINED_GSC_ADS")
    print(f"Rows fetched: {len(df)}")

    # Create output directory if it doesn't exist
    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as Parquet and CSV
    df.to_parquet(output_dir / "full_joined_ads_data.parquet", index=False)
    df.to_csv(output_dir / "full_joined_ads_data.csv", index=False)
    print("Saved to output/full_joined_ads_data.{parquet,csv}")