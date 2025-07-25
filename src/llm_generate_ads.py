import os
import json
import re
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# --------------------------
# Load API keys from connections.toml
# --------------------------
def load_api_keys():
    import toml
    config_path = Path(__file__).parent.parent / "connections.toml"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found.")
    config = toml.load(config_path)
    return (
        config.get("claude", {}).get("api_key"),     # match your key name
        config.get("gemini", {}).get("api_key2")     # match your key name
    )

claude_key, gemini_key = load_api_keys()

# --------------------------
# Load clustered queries (actual text, not counts!)
# --------------------------
df = pd.read_parquet("output/query_clusters.parquet")
clusters = df.groupby("cluster_id")["normalized_query"].apply(lambda x: x.tolist())

# --------------------------
# Clean and limit queries per cluster
# --------------------------
def clean_queries(queries, max_queries=25):
    unique_cleaned = list(dict.fromkeys(q.strip().lower() for q in queries if q.strip()))
    return unique_cleaned[:max_queries]

# --------------------------
# Prompt Builder
# --------------------------
def build_prompt(queries):
    formatted_queries = "\n".join(f"- {q}" for q in queries)
    return f"""You are a paid search marketing expert.

Your job is to group the following related search queries into a Google Ads ad group. 
Return ONLY a valid JSON object and nothing else.

Search Queries:
{formatted_queries}

Respond ONLY with a JSON object in this exact format:
{{
  "ad_group_name": "string",
  "headlines": ["string1", "string2"],
  "description": "string",
  "negatives": ["string1", "string2"]
}}

Do NOT return placeholder or filler content. 
If the search queries are low quality, spammy, or irrelevant, return:

{{
  "ad_group_name": null,
  "headlines": [],
  "description": "",
  "negatives": []
}}"""

# --------------------------
# JSON Extractor
# --------------------------
def extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            print("JSON decode error:", e)
    return None

# --------------------------
# Initialize Claude + Gemini models
# --------------------------
claude_model = ChatAnthropic(
    model="claude-3-haiku-20240307",
    anthropic_api_key=claude_key
) if claude_key else None

gemini_model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=gemini_key
) if gemini_key else None

# --------------------------
# Model Call Logic (Claude primary, Gemini fallback)
# --------------------------
def call_model(prompt: str):
    message = HumanMessage(content=prompt)

    if claude_model:
        try:
            response = claude_model.invoke([message])
            return extract_json(response.content)
        except Exception as e:
            print("Claude failed:", e)

    if gemini_model:
        try:
            response = gemini_model.invoke([message])
            return extract_json(response.content)
        except Exception as e:
            print("Gemini failed:", e)

    return None

# --------------------------
# Generate and Save Outputs
# --------------------------
outputs = []
for cluster_id, queries in tqdm(clusters.items(), desc="Generating ad copy"):
    prompt = build_prompt(clean_queries(queries))
    result = call_model(prompt)
    if result and isinstance(result, dict) and result.get("ad_group_name"):
        result["cluster_id"] = cluster_id
        outputs.append(result)
    else:
        print(f"Skipped empty or invalid result for cluster {cluster_id}")

# --------------------------
# Save results to file
# --------------------------
if outputs:
    output_df = pd.DataFrame(outputs)
    output_df.to_parquet("output/llm_ad_recommendations.parquet", index=False)
    output_df.to_csv("output/llm_ad_recommendations.csv", index=False)
    print("Ad recommendations saved and exported.")
else:
    print("No valid recommendations generated.")
