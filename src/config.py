# src/config.py
import toml
from pathlib import Path
import os
import logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

def _load_config_from_toml(config_path: Path):
    if not config_path.exists():
        logger.warning(f"Configuration file not found at {config_path}. Relying on environment variables.")
        return {}
    try:
        return toml.load(config_path)
    except Exception as e:
        logger.error(f"Error loading {config_path}: {e}")
        return {}

CONFIG_PATH = Path(__file__).parent.parent / "connections.toml"
toml_config = _load_config_from_toml(CONFIG_PATH)

def _first_nonempty(*vals):
    for v in vals:
        if v is not None and str(v).strip() != "":
            return v
    return None

# --- Snowflake ---
SNOWFLAKE_USER      = _first_nonempty(os.getenv("SNOWFLAKE_USER"),      toml_config.get("snowflake", {}).get("user"))
SNOWFLAKE_PASSWORD  = _first_nonempty(os.getenv("SNOWFLAKE_PASSWORD"),  toml_config.get("snowflake", {}).get("password"))
SNOWFLAKE_ACCOUNT   = _first_nonempty(os.getenv("SNOWFLAKE_ACCOUNT"),   toml_config.get("snowflake", {}).get("account"))
SNOWFLAKE_WAREHOUSE = _first_nonempty(os.getenv("SNOWFLAKE_WAREHOUSE"), toml_config.get("snowflake", {}).get("warehouse"))
SNOWFLAKE_DATABASE  = _first_nonempty(os.getenv("SNOWFLAKE_DATABASE"),  toml_config.get("snowflake", {}).get("database", "CORE"))
SNOWFLAKE_SCHEMA    = _first_nonempty(os.getenv("SNOWFLAKE_SCHEMA"),    toml_config.get("snowflake", {}).get("schema", "SANDBOX"))
SNOWFLAKE_ROLE      = _first_nonempty(os.getenv("SNOWFLAKE_ROLE"),      toml_config.get("snowflake", {}).get("role"))
SNOWFLAKE_AUTH      = _first_nonempty(os.getenv("SNOWFLAKE_AUTH"),      toml_config.get("snowflake", {}).get("authenticator"))

# --- LLMs (unchanged idea) ---
CLAUDE_API_KEY = _first_nonempty(os.getenv("CLAUDE_API_KEY"), toml_config.get("claude", {}).get("api_key"))
GEMINI_API_KEY = _first_nonempty(os.getenv("GEMINI_API_KEY"), toml_config.get("gemini", {}).get("api_key2"))

# --- Email (unchanged idea) ---
EMAIL_HOST = _first_nonempty(os.getenv("EMAIL_HOST"), toml_config.get("email", {}).get("host", "smtp.gmail.com"))
EMAIL_PORT = int(_first_nonempty(os.getenv("EMAIL_PORT"), toml_config.get("email", {}).get("port", 587)))
EMAIL_USER = _first_nonempty(os.getenv("EMAIL_USER"), toml_config.get("email", {}).get("user", ""))
EMAIL_PASSWORD = _first_nonempty(os.getenv("EMAIL_PASSWORD"), toml_config.get("email", {}).get("password", ""))
EMAIL_FROM = _first_nonempty(os.getenv("EMAIL_FROM"), toml_config.get("email", {}).get("from", EMAIL_USER))

REPORT_PUBLIC_URL = _first_nonempty(
    os.getenv("REPORT_PUBLIC_URL"),
    toml_config.get("email", {}).get("report_public_url")
)

recipients_from_env = os.getenv("EMAIL_RECIPIENTS")
EMAIL_RECIPIENTS = recipients_from_env.split(",") if (recipients_from_env and recipients_from_env.strip()) \
                  else toml_config.get("email", {}).get("recipients", [])

PIPELINE_CONFIG = toml_config.get("pipeline_config", {
    "goal": "balanced_performance",
    "reuse_existing": True,
    "max_iterations": 5,
    "report_format": "html",
    "include_plots": True,
    "data_retention_days": 90
})

def get_pipeline_config():
    return PIPELINE_CONFIG
