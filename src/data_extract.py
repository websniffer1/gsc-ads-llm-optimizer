# src/data_extract.py
import snowflake.connector
import pandas as pd
import logging
from pathlib import Path
from datetime import datetime, timedelta
from src.pipeline_state import get_arg
import re
import os
import sys

from src.config import (
    SNOWFLAKE_USER, SNOWFLAKE_PASSWORD, SNOWFLAKE_ACCOUNT,
    SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA,
    SNOWFLAKE_ROLE, SNOWFLAKE_AUTH
)

logger = logging.getLogger(__name__)

_VALID_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# ---------------------------
# S3 helpers
# ---------------------------

def _normalize_s3_uri(uri: str) -> str:
    if not uri:
        return uri
    s = str(uri).replace("\\", "/")
    return re.sub(r"^s3:/*", "s3://", s, flags=re.IGNORECASE)

def _load_s3_cfg():
    """
    Reads optional S3 config from connections.toml if present.
    Expected structure:
      [s3]
      s3_base="s3://bucket/prefix"
      aws_access_key_id="..."
      aws_secret_access_key="..."
      aws_session_token="..."    # optional
      region="us-east-1"         # optional
      profile="..."              # optional, for s3fs default chain
    """
    cfg_path = Path(__file__).parent.parent / "connections.toml"
    if not cfg_path.exists():
        return {}
    try:
        import toml
        return toml.load(cfg_path).get("s3", {}) or {}
    except Exception:
        return {}

def _s3_storage_options() -> tuple[str | None, dict]:
    """
    Returns (s3_base, storage_options) for pandas/fsspec.
    Precedence for s3_base: ENV S3_BASE_URI -> connections.toml [s3].s3_base.
    """
    s3_cfg = _load_s3_cfg()
    s3_base = os.getenv("S3_BASE_URI") or s3_cfg.get("s3_base")
    if s3_base:
        s3_base = _normalize_s3_uri(s3_base).rstrip("/")

    key = os.getenv("AWS_ACCESS_KEY_ID") or s3_cfg.get("aws_access_key_id")
    secret = os.getenv("AWS_SECRET_ACCESS_KEY") or s3_cfg.get("aws_secret_access_key")
    token = os.getenv("AWS_SESSION_TOKEN") or s3_cfg.get("aws_session_token")
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or s3_cfg.get("region")

    storage_options: dict = {}
    if key and secret:
        storage_options["key"] = key
        storage_options["secret"] = secret
        if token:
            storage_options["token"] = token
    if region:
        storage_options.setdefault("client_kwargs", {})["region_name"] = region

    # If a profile is configured and no static keys, let s3fs use the profile via env
    profile = s3_cfg.get("profile")
    if profile and not (key and secret):
        os.environ.setdefault("AWS_PROFILE", str(profile))

    return s3_base, storage_options

# ---------------------------
# General helpers
# ---------------------------

def validate_identifier(name: str) -> str:
    """
    Allow only simple SQL identifiers like DATE, BRAND_CODE, SOURCE.
    Returns a double-quoted identifier if valid; raises otherwise.
    """
    if not isinstance(name, str):
        raise ValueError("Identifier must be a string.")
    name = name.strip()
    if not _VALID_IDENT.match(name):
        raise ValueError(f"Unsafe identifier: {name!r}")
    return f'"{name.upper()}"'  # keep Snowflake style

def placeholders(n: int) -> str:
    """Return a comma-separated list of %s placeholders."""
    if n <= 0:
        return ""
    return ", ".join(["%s"] * n)

def fetch_df(conn, sql: str, params: tuple | list | None = None) -> pd.DataFrame:
    cur = conn.cursor()
    try:
        logger.info("Fetching data from Snowflake with parameterized query.")
        cur.execute(sql, params or [])
        cols = [c[0] for c in cur.description] if cur.description else []
        rows = cur.fetchall()
        df = pd.DataFrame.from_records(rows, columns=cols)
        logger.info(f"Successfully fetched {len(df)} rows.")
        return df
    finally:
        cur.close()

def run_sql_file(conn, sql_path: Path) -> None:
    """
    Execute a single-statement SQL file (e.g., CTAS) in Snowflake.
    Intended for your join_gsc_ads.sql which builds CORE.SANDBOX.JOINED_GSC_ADS.
    """
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL file not found: {sql_path}")

    sql_text = sql_path.read_text(encoding="utf-8").strip()
    if not sql_text:
        raise ValueError(f"SQL file is empty: {sql_path}")

    logger.info(f"Executing SQL file: {sql_path}")
    cur = conn.cursor()
    try:
        cur.execute(sql_text)
        logger.info("SQL file executed successfully.")
    finally:
        cur.close()

def get_snowflake_connection():
    required = {
        "SNOWFLAKE_USER": SNOWFLAKE_USER,
        "SNOWFLAKE_ACCOUNT": SNOWFLAKE_ACCOUNT,
        "SNOWFLAKE_WAREHOUSE": SNOWFLAKE_WAREHOUSE,
        "SNOWFLAKE_DATABASE": SNOWFLAKE_DATABASE,
        "SNOWFLAKE_SCHEMA": SNOWFLAKE_SCHEMA,
    }
    # If not using externalbrowser, require password too
    using_sso = (SNOWFLAKE_AUTH and SNOWFLAKE_AUTH.lower() == "externalbrowser")
    if not using_sso:
        required["SNOWFLAKE_PASSWORD"] = SNOWFLAKE_PASSWORD

    missing = [k for k, v in required.items() if not v]
    if missing:
        logger.error(f"Missing Snowflake settings: {', '.join(missing)}")
        return None

    conn_kwargs = {
        "user": SNOWFLAKE_USER,
        "account": SNOWFLAKE_ACCOUNT,
        "warehouse": SNOWFLAKE_WAREHOUSE,
        "database": SNOWFLAKE_DATABASE,
        "schema": SNOWFLAKE_SCHEMA,
        "application": "gsc_ads_llm_optimizer",
    }
    if SNOWFLAKE_ROLE:
        conn_kwargs["role"] = SNOWFLAKE_ROLE
    if using_sso:
        conn_kwargs["authenticator"] = SNOWFLAKE_AUTH
    else:
        conn_kwargs["password"] = SNOWFLAKE_PASSWORD

    logger.info("Connecting to GLOBAL Snowflake domain")
    try:
        conn = snowflake.connector.connect(**conn_kwargs)
        logger.info("Snowflake connection established.")
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to Snowflake: {e}", exc_info=True)
        return None

def fetch_data(conn, query: str, params: tuple | list | None = None) -> pd.DataFrame:
    """Fetches data as a DataFrame from Snowflake using an existing connection."""
    if conn is None:
        return pd.DataFrame()
    logger.info("Fetching data frame (parameterized).")
    try:
        with conn.cursor() as cur:
            cur.execute(query, params or [])
            df = cur.fetch_pandas_all()
            df.columns = df.columns.str.lower()
        logger.info(f"Successfully fetched {len(df)} rows.")
        return df
    except Exception as e:
        logger.error(f"Error fetching data: {e}")
        return pd.DataFrame()

# ---------------------------
# Main extraction
# ---------------------------

def extract_from_snowflake(args, conn=None, *, output_dir: Path = Path("output")):
    """
    Orchestrates the data extraction process.

    Steps:
      1) Build / refresh CORE.SANDBOX.JOINED_GSC_ADS by executing sql/join_gsc_ads.sql (CTAS).
      2) SELECT from the freshly built table with filters (date range, brands, sources).
      3) Save to Parquet (local), and if configured, also write to S3 under <S3_BASE>/output/.
         Returns the LOCAL parquet path for downstream compatibility.
    """
    # Ensure a connection
    conn = conn or get_snowflake_connection()
    if conn is None:
        return None

    # Locate the SQL file robustly relative to repo root
    repo_root = Path(__file__).resolve().parents[1]
    sql_file = repo_root / "sql" / "join_gsc_ads.sql"

    try:
        with conn:
            # (1) Execute SQL file to (re)build the table
            run_sql_file(conn, sql_file)

            # (2) Build the filtered SELECT
            since_days = get_arg(args, "since_days", 90)
            cutoff_dt = (datetime.now() - timedelta(days=since_days)).strftime("%Y-%m-%d")

            date_col_ident = validate_identifier(get_arg(args, "date_col", "DATE"))
            table_fqn = f'{SNOWFLAKE_DATABASE}.{SNOWFLAKE_SCHEMA}.JOINED_GSC_ADS'

            where_clauses = [f"{date_col_ident} >= %s"]
            params: list = [cutoff_dt]

            # Brands filter (IN)
            brands = get_arg(args, "brands", None)
            if brands:
                where_clauses.append(f'brand_code IN ({placeholders(len(brands))})')
                params.extend(brands)

            # Sources filter (IN)
            sources = get_arg(args, "sources", None)
            if sources:
                where_clauses.append(f'source IN ({placeholders(len(sources))})')
                params.extend(sources)

            where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"

            full_query = f"SELECT * FROM {table_fqn} WHERE {where_sql}"

            df = fetch_data(conn, full_query, params)

        if df.empty:
            logger.warning("No data was fetched from Snowflake after executing join_gsc_ads.sql.")
            return None

        # (3) Save locally
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = output_dir / "full_joined_ads_data.parquet"
        df.to_parquet(parquet_path, index=False)
        logger.info(f"Data saved locally to {parquet_path}")

        # (3b) Also write to S3 if configured
        s3_base, storage_options = _s3_storage_options()
        if s3_base:
            s3_uri = _normalize_s3_uri(f"{s3_base}/output/full_joined_ads_data.parquet")
            try:
                df.to_parquet(s3_uri, index=False, storage_options=storage_options)
                logger.info("Data mirrored to S3: %s", s3_uri)
            except Exception as e:
                logger.warning("Failed to write full_joined_ads_data.parquet to S3 (%s): %s", s3_uri, e)

        return parquet_path

    except Exception as e:
        logger.error(f"A fatal error occurred during data extraction: {e}", exc_info=True)
        return None

# ---------------------------
# Standalone test
# ---------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Running data_extract.py in standalone test mode.")

    class MockArgs:
        def __init__(self):
            self.since_days = 30
            self.date_col = "DATE"
            self.brands = ["1md", "lc"]
            self.sources = ["ads", "gsc"]

    mock_args = MockArgs()
    out_dir = Path("test_output")

    extracted_path = extract_from_snowflake(mock_args, output_dir=out_dir)
    if extracted_path:
        logger.info(f"Standalone test successful. Data saved to: {extracted_path}")
        test_df = pd.read_parquet(extracted_path)
        logger.info(f"Sample of extracted data:\n{test_df.head()}")
    else:
        logger.error("Standalone test failed. Check logs for details.")
