import toml
from pathlib import Path

# Path to your connections.toml
CONFIG_PATH = Path(__file__).parent.parent / "connections.toml"

# Load config
config = toml.load(CONFIG_PATH)

# Access Snowflake
SNOWFLAKE_USER = config["snowflake"]["user"]
SNOWFLAKE_PASSWORD = config["snowflake"]["password"]
SNOWFLAKE_ACCOUNT = config["snowflake"]["account"]
SNOWFLAKE_WAREHOUSE = config["snowflake"]["warehouse"]
SNOWFLAKE_DATABASE = config["snowflake"]["database"]
SNOWFLAKE_SCHEMA = config["snowflake"]["schema"]


# LLM API keys
CLAUDE_API_KEY = config["claude"]["api_key"]
GEMINI_API_KEY = config["gemini"]["api_key2"]