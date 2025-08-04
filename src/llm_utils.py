import time
import anthropic
import google.generativeai as genai
from pathlib import Path
import toml
import sys
import pandas as pd
import os
from datetime import datetime

# --- Load API keys and providers ---
CONFIG_PATH = Path(__file__).resolve().parent.parent / "connections.toml"

try:
    config = toml.load(CONFIG_PATH)
except FileNotFoundError:
    print(f"[ERROR] connections.toml not found at: {CONFIG_PATH}")
    sys.exit(1)

primary_provider = config.get("llm", {}).get("provider")
secondary_provider = config.get("llm", {}).get("provider2")

claude_key = config.get("claude", {}).get("api_key")
gemini_key = config.get("gemini", {}).get("api_key2")

# --- Unified LLM Fallback Function ---
def analyze_trends(
    prompt: str,
    claude_model: str = "claude-3-haiku-20240307",
    gemini_model: str = "gemini-1.5-flash-latest",
    max_tokens: int = 1024
) -> str:
    """
    Send prompt to preferred LLM provider with fallback.
    Returns raw string output from Claude or Gemini.
    """
    providers_to_try = []
    if primary_provider:
        providers_to_try.append(primary_provider)
    if secondary_provider and secondary_provider != primary_provider:
        providers_to_try.append(secondary_provider)

    if not providers_to_try:
        raise ValueError("No LLM providers configured.")

    for provider in providers_to_try:
        print(f"[INFO] Trying LLM provider: {provider}")

        if provider == "claude" and claude_key:
            try:
                claude_client = anthropic.Anthropic(api_key=claude_key)
                for attempt in range(3):
                    try:
                        response = claude_client.messages.create(
                            model=claude_model,
                            max_tokens=max_tokens,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        return response.content[0].text.strip()
                    except Exception as e:
                        print(f"[WARNING] Claude retry {attempt+1} failed: {e}")
                        time.sleep(2 ** attempt)
                        continue
            except Exception as e:
                print(f"[ERROR] Claude failed: {e}")

        elif provider == "gemini" and gemini_key:
            try:
                genai.configure(api_key=gemini_key)
                gemini = genai.GenerativeModel(gemini_model)
                for attempt in range(3):
                    try:
                        response = gemini.generate_content(prompt)
                        return response.text.strip()
                    except Exception as e:
                        print(f"[WARNING] Gemini retry {attempt+1} failed: {e}")
                        if "quota" in str(e).lower() or "429" in str(e):
                            print("[INFO] Hit Gemini quota. Sleeping 30s...")
                            time.sleep(30)
                        else:
                            time.sleep(2 ** attempt)
            except Exception as e:
                print(f"[ERROR] Gemini failed: {e}")

        else:
            print(f"[WARNING] Provider {provider} not usable or not configured.")

    raise RuntimeError("All LLM providers failed.")

def load_query_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)

def save_final_ads(df: pd.DataFrame, path: str = "output/final_ads.parquet"):
    """Save final ad recommendations with safe overwrite and fallback."""
    Path("output").mkdir(exist_ok=True)

    csv_path = path.replace(".parquet", ".csv")

    try:
        if os.path.exists(path):
            os.remove(path)
        df.to_parquet(path, index=False)
    except Exception as e:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = f"output/final_ads_{timestamp}.parquet"
        print(f"[WARNING] Failed to write {path}. Saving as {fallback_path}")
        df.to_parquet(fallback_path, index=False)

    try:
        if os.path.exists(csv_path):
            os.remove(csv_path)
        df.to_csv(csv_path, index=False)
    except Exception as e:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_csv = f"output/final_ads_{timestamp}.csv"
        print(f"[WARNING] Failed to write {csv_path}. Saving as {fallback_csv}")
        df.to_csv(fallback_csv, index=False)