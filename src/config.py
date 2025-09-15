# src/config.py
from __future__ import annotations
import os
import logging
from pathlib import Path

import toml
from dotenv import load_dotenv

import os
from pathlib import Path
from typing import Dict, Any

_CFG_CACHE: Dict[str, Any] | None = None

load_dotenv()
logger = logging.getLogger(__name__)

_CFG_CACHE: Dict[str, Any] | None = None

# -----------------------------
# Helpers
# -----------------------------
def _load_config_from_toml(config_path: Path):
    if not config_path.exists():
        logger.warning(f"Configuration file not found at {config_path}. Relying on environment variables.")
        return {}
    try:
        return toml.load(config_path)
    except Exception as e:
        logger.error(f"Error loading {config_path}: {e}")
        return {}

def _first_nonempty(*vals):
    for v in vals:
        if v is not None and str(v).strip() != "":
            return v
    return None

def _to_bool(x, default=False):
    if x is None:
        return default
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    return default

def _strip_trailing_slash(uri: str | None) -> str | None:
    if not uri:
        return uri
    return uri[:-1] if uri.endswith("/") else uri

# -----------------------------
# Load TOML (path can be overridden via env)
# -----------------------------
CONFIG_PATH = Path(
    os.getenv("CONNECTIONS_TOML") or (Path(__file__).parent.parent / "connections.toml")
)
toml_config = _load_config_from_toml(CONFIG_PATH)

# -----------------------------
# Snowflake
# -----------------------------
sf = toml_config.get("snowflake", {})
SNOWFLAKE_USER      = _first_nonempty(os.getenv("SNOWFLAKE_USER"),      sf.get("user"))
SNOWFLAKE_PASSWORD  = _first_nonempty(os.getenv("SNOWFLAKE_PASSWORD"),  sf.get("password"))
SNOWFLAKE_ACCOUNT   = _first_nonempty(os.getenv("SNOWFLAKE_ACCOUNT"),   sf.get("account"))
SNOWFLAKE_WAREHOUSE = _first_nonempty(os.getenv("SNOWFLAKE_WAREHOUSE"), sf.get("warehouse"))
SNOWFLAKE_DATABASE  = _first_nonempty(os.getenv("SNOWFLAKE_DATABASE"),  sf.get("database", "CORE"))
SNOWFLAKE_SCHEMA    = _first_nonempty(os.getenv("SNOWFLAKE_SCHEMA"),    sf.get("schema", "SANDBOX"))
SNOWFLAKE_ROLE      = _first_nonempty(os.getenv("SNOWFLAKE_ROLE"),      sf.get("role"))
SNOWFLAKE_AUTH      = _first_nonempty(os.getenv("SNOWFLAKE_AUTH"),      sf.get("authenticator"))

# -----------------------------
# LLMs
# -----------------------------
CLAUDE_API_KEY = _first_nonempty(os.getenv("CLAUDE_API_KEY"), toml_config.get("claude", {}).get("api_key"))
GEMINI_API_KEY = _first_nonempty(os.getenv("GEMINI_API_KEY"), toml_config.get("gemini", {}).get("api_key2"))

# -----------------------------
# Email
# -----------------------------
email = toml_config.get("email", {})
EMAIL_HOST = _first_nonempty(os.getenv("EMAIL_HOST"), email.get("host", "smtp.gmail.com"))
EMAIL_PORT = int(_first_nonempty(os.getenv("EMAIL_PORT"), email.get("port", 587)))
EMAIL_USER = _first_nonempty(os.getenv("EMAIL_USER"), email.get("user", ""))
EMAIL_PASSWORD = _first_nonempty(os.getenv("EMAIL_PASSWORD"), email.get("password", ""))
EMAIL_FROM = _first_nonempty(os.getenv("EMAIL_FROM"), email.get("from", EMAIL_USER))

REPORT_PUBLIC_URL = _first_nonempty(os.getenv("REPORT_PUBLIC_URL"), email.get("report_public_url"))

recipients_from_env = os.getenv("EMAIL_RECIPIENTS")
EMAIL_RECIPIENTS = (
    [x.strip() for x in recipients_from_env.split(",") if x.strip()]
    if (recipients_from_env and recipients_from_env.strip())
    else email.get("recipients", [])
)

# -----------------------------
# Pipeline config (misc knobs)
# -----------------------------
PIPELINE_CONFIG = toml_config.get("pipeline_config", {
    "goal": "balanced_performance",
    "reuse_existing": True,
    "max_iterations": 5,
    "report_format": "html",
    "include_plots": True,
    "data_retention_days": 90,
})

def _read_toml(p: Path) -> Dict[str, Any]:
    try:
        import tomllib  # py311+
        return tomllib.loads(p.read_text(encoding="utf-8"))
    except Exception:
        import toml  # pip install toml
        return toml.loads(p.read_text(encoding="utf-8"))

def get_pipeline_config() -> Dict[str, Any]:
    """
    Load a single connections/config TOML from a sensible search order, once.
    Search order (first wins):
      1) env CONNECTIONS_TOML (file path)
      2) ./connections.toml
      3) repo root (walk up) file named connections.toml
      4) ./config.toml (fallback)
    Logs which file was used in env PIPELINE_CONFIG_DEBUG.
    """
    global _CFG_CACHE
    if _CFG_CACHE is not None:
        return _CFG_CACHE

    candidates: list[Path] = []
    env_path = os.getenv("CONNECTIONS_TOML")
    if env_path:
        candidates.append(Path(env_path))

    cwd = Path.cwd()
    candidates.append(cwd / "connections.toml")
    # Walk up to find a repo-root connections.toml
    for parent in [cwd, *cwd.parents]:
        p = parent / "connections.toml"
        if p not in candidates:
            candidates.append(p)

    # optionally a config.toml fallback
    candidates.append(cwd / "config.toml")

    used: Path | None = None
    data: Dict[str, Any] = {}

    for p in candidates:
        try:
            if p.exists() and p.is_file():
                data = _read_toml(p)
                used = p
                break
        except Exception:
            continue

    # Normalize a few common keys
    s3 = (data.get("s3") or {}) if isinstance(data, dict) else {}
    if "s3_base_uri" in s3 and "s3_base" not in s3:
        # allow either key name
        s3["s3_base"] = s3.get("s3_base_uri")
        data["s3"] = s3  # write back

    # Optional debug
    if os.getenv("PIPELINE_CONFIG_DEBUG", "0") in ("1", "true", "True"):
        import logging
        logging.getLogger(__name__).info("Config file used: %s", str(used) if used else "NONE")

    _CFG_CACHE = data or {}
    return _CFG_CACHE

# -----------------------------
# S3 / Storage helpers (back-compat for run_weekly_pipeline.py)
# -----------------------------

def _normalize_s3_section(s3: dict | None) -> dict:
    s3 = dict(s3 or {})
    # allow either key in TOML
    if "s3_base_uri" in s3 and "s3_base" not in s3:
        s3["s3_base"] = s3.get("s3_base_uri")
    # strip trailing slash for consistency
    base = s3.get("s3_base")
    if isinstance(base, str) and base.endswith("/"):
        s3["s3_base"] = base[:-1]
    return s3

def apply_aws_env(cfg: dict | None = None, *, overwrite: bool = False) -> None:
    """
    Set AWS env vars from [s3] in config if not already present (or if overwrite=True).
    This mirrors the behavior expected by older pipeline code.
    """
    cfg = cfg or get_pipeline_config()
    s3 = _normalize_s3_section((cfg or {}).get("s3"))
    if not s3:
        return

    def _set(k: str, v: str | None):
        if not v:
            return
        if overwrite or not os.getenv(k):
            os.environ[k] = str(v)

    _set("AWS_ACCESS_KEY_ID",     s3.get("aws_access_key_id"))
    _set("AWS_SECRET_ACCESS_KEY", s3.get("aws_secret_access_key"))
    _set("AWS_SESSION_TOKEN",     s3.get("aws_session_token"))
    _set("AWS_PROFILE",           s3.get("profile"))
    # Region: set both common names
    region = s3.get("region")
    _set("AWS_DEFAULT_REGION", region)
    _set("AWS_REGION",         region)

def get_storage_config(cfg: dict | None = None) -> dict:
    """
    Return a storage config dict compatible with fsspec/s3fs & pipeline nodes:
      {
        "s3_base": str | None,
        "region": str | None,
        "no_local_output": bool,
        "storage_options": { ... }   # pass to pandas/fsspec
      }
    """
    cfg = cfg or get_pipeline_config()
    s3 = _normalize_s3_section((cfg or {}).get("s3"))

    s3_base = s3.get("s3_base") or os.getenv("S3_BASE_URI")
    region  = s3.get("region")  or os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION")
    no_local_output = bool(
        s3.get("no_local_output") in (True, "1", "true", "True") or
        os.getenv("NO_LOCAL_OUTPUT") in ("1", "true", "True")
    )

    # Build storage_options for s3fs/fsspec
    storage_options: dict = {}
    key    = s3.get("aws_access_key_id")     or os.getenv("AWS_ACCESS_KEY_ID")
    secret = s3.get("aws_secret_access_key") or os.getenv("AWS_SECRET_ACCESS_KEY")
    token  = s3.get("aws_session_token")     or os.getenv("AWS_SESSION_TOKEN")
    profile = s3.get("profile")              or os.getenv("AWS_PROFILE")

    if key and secret:
        storage_options["key"] = key
        storage_options["secret"] = secret
        if token:
            storage_options["token"] = token
    # region via client kwargs
    if region:
        storage_options.setdefault("client_kwargs", {})["region_name"] = region
    # profile is honored via env by s3fs; set if no static keys
    if profile and not (key and secret):
        os.environ.setdefault("AWS_PROFILE", profile)

    return {
        "s3_base": s3_base,
        "region": region,
        "no_local_output": no_local_output,
        "storage_options": storage_options,
    }
