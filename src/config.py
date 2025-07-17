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

