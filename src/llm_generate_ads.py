import os
import json
import re
import pandas as pd
from tqdm import tqdm
import google.generativeai as genai
import anthropic

# --------------------------
# Load API keys
# --------------------------
try:
    from config import GEMINI_API_KEY, CLAUDE_API_KEY
except ImportError:
    GEMINI_API_KEY = None
    CLAUDE_API_KEY = None

gemini_key = os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY
claude_key = os.getenv("CLAUDE_API_KEY") or CLAUDE_API_KEY

if not gemini_key and not claude_key:
    raise RuntimeError(
        "No Gemini or Claude API key found. "
        "Set GOOGLE_API_KEY / CLAUDE_API_KEY env vars or define them in config.py."
    )

# --------------------------
# Configure APIs
# --------------------------
gemini_model = None
if gemini_key:
    genai.configure(api_key=gemini_key)
    gemini_model = genai.GenerativeModel(
        "models/gemini-1.5-flash",
        generation_config={
            "temperature": 0.7,
            "response_mime_type": "application/json"
        }
    )

claude_client = None
if claude_key:
    claude_client = anthropic.Anthropic(api_key=claude_key)

# --------------------------
# Load cluster summaries
# --------------------------
df = pd.read_parquet("output/query_clusters.parquet")
clusters = df.groupby("cluster_id")["normalized_query"].apply(lambda x: x.value_counts().tolist())

# --------------------------
# Prompt Builder
# --------------------------
def build_prompt(queries, max_queries=25):
    limited_queries = queries[:max_queries]
    formatted_queries = "\n".join(f"- {q}" for q in limited_queries)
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
# Extract JSON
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
# Claude call
# --------------------------
def call_claude(prompt: str):
    if not claude_client:
        return None
    try:
        response = claude_client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=1024,
            temperature=0.7,
            messages=[{"role": "user", "content": prompt}]
        )
        text_out = response.content[0].text if response.content else ""
        return extract_json(text_out)
    except Exception as e:
        print("Claude failed:", e)
        return None

# --------------------------
# Gemini call
# --------------------------
def call_gemini(prompt: str):
    if not gemini_model:
        return None
    try:
        response = gemini_model.generate_content(prompt)
        return extract_json(response.text.strip())
    except Exception as e:
        print("Gemini failed:", e)
        return None

# --------------------------
# Generate LLM outputs
# --------------------------
outputs = []
for cluster_id, queries in tqdm(clusters.items(), desc="Generating ad copy"):
    prompt = build_prompt(queries)

    result = call_claude(prompt) or call_gemini(prompt)

    # Validate meaningful output
    if result and isinstance(result, dict) and result.get("ad_group_name"):
        result["cluster_id"] = cluster_id
        outputs.append(result)
    else:
        print(f"Skipped empty or invalid result for cluster {cluster_id}")

# --------------------------
# Save outputs
# --------------------------
if outputs:
    output_df = pd.DataFrame(outputs)
    output_df.to_parquet("output/llm_ad_recommendations.parquet", index=False)
    output_df.to_csv("output/llm_ad_recommendations.csv", index=False)
    print("Ad recommendations saved and exported.")
else:
    print("No valid recommendations generated.")
