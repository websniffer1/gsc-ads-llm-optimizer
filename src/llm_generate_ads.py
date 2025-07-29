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
        config.get("claude", {}).get("api_key"),
        config.get("gemini", {}).get("api_key2")
    )

claude_key, gemini_key = load_api_keys()

# --------------------------
# Load data with performance metrics
# --------------------------
df = pd.read_parquet("output/query_clusters_enriched.parquet")

# Optional: Load performance data (CTR, ROAS) per cluster_id if not already in df
# performance_df = pd.read_parquet("output/performance_metrics.parquet")
# df = df.merge(performance_df, on=["cluster_id"], how="left")

# Rename performance metric columns if needed
if "ADS_CTR" in df.columns and "ADS_ROAS" in df.columns:
    df = df.rename(columns={"ADS_CTR": "ctr", "ADS_ROAS": "roas"})

# Validate required columns
required = {"cluster_id", "normalized_query", "brand_code", "ctr", "roas"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}")


clusters = df.groupby("cluster_id")

# --------------------------
# Clean and limit queries
# --------------------------
def clean_queries(queries, max_queries=25):
    unique_cleaned = list(dict.fromkeys(q.strip().lower() for q in queries if q.strip()))
    return unique_cleaned[:max_queries]

# --------------------------
# Brand Voice Helper
# --------------------------
def get_brand_tone(brand_code):
    return {
        "1md": "scientific, trustworthy, benefit-oriented",
        "lc": "holistic, gentle, approachable",
        "tru": "luxurious, empowering, self-care focused",
        "ee": "direct, energetic, results-driven"
    }.get(brand_code.lower(), "professional and clear")

# --------------------------
# Prompt Builder
# --------------------------
def build_prompt(queries, brand_code, ctr, roas):
    formatted_queries = "\n".join(f"- {q}" for q in queries)
    tone = get_brand_tone(brand_code)
    return f"""
You are a Google Ads expert creating ad copy for a health & wellness brand. Use past ad performance to improve results.

Focus on queries related to the brand "{brand_code.upper()}".

Historical Performance:
- CTR: {ctr:.2f}%
- ROAS: {roas:.2f}

Brand Voice: {tone}

Search Queries:
{formatted_queries}

Respond ONLY with a JSON object:
{{
  "ad_group_name": "string",
  "headlines": ["string1", "string2"],
  "description": "string",
  "negatives": ["string1", "string2"]
}}

If the queries are poor, return:
{{
  "ad_group_name": null,
  "headlines": [],
  "description": "",
  "negatives": []
}}""".strip()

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
# LLM Setup
# --------------------------
claude_model = ChatAnthropic(
    model="claude-3-haiku-20240307",
    anthropic_api_key=claude_key
) if claude_key else None

gemini_model = ChatGoogleGenerativeAI(
    model="gemini-pro",
    google_api_key=gemini_key
) if gemini_key else None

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
# Generate Recommendations
# --------------------------
outputs = []

for cluster_id, group in tqdm(clusters, desc="Generating ad copy"):
    queries = clean_queries(group["normalized_query"].tolist())
    brand_code = group["brand_code"].iloc[0]
    ctr = group["ctr"].mean()
    roas = group["roas"].mean()

    prompt = build_prompt(queries, brand_code, ctr, roas)
    result = call_model(prompt)

    if result and isinstance(result, dict) and result.get("ad_group_name"):
        result["cluster_id"] = cluster_id
        result["brand_code"] = brand_code
        result["ctr"] = ctr
        result["roas"] = roas
        outputs.append(result)
    else:
        print(f"Skipped cluster {cluster_id}: Invalid response")

# --------------------------
# Save Results
# --------------------------
if outputs:
    output_df = pd.DataFrame(outputs)
    output_df.to_parquet("output/llm_ad_recommendations.parquet", index=False)
    output_df.to_csv("output/llm_ad_recommendations.csv", index=False)
    print("Ad recommendations saved.")
else:
    print("No valid recommendations generated.")
