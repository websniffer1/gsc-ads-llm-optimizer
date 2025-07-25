import pandas as pd
from pathlib import Path
from tqdm import tqdm
import os
import re
import json
import toml  # <-- Added to read connections.toml

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import JsonOutputParser

from langchain_anthropic import ChatAnthropic # Claude
from langchain_community.chat_models import ChatGooglePalm  # Gemini

# === Load Data ===
df = pd.read_parquet("output/query_clusters.parquet")
clusters = df.groupby("cluster_id")["normalized_query"].apply(list).to_dict()

# === Load API Keys ===
config = toml.load("connections.toml")

claude_key = (
    os.getenv("CLAUDE_API_KEY")
    or config.get("claude", {}).get("api_key")
)

gemini_key = (
    os.getenv("GOOGLE_API_KEY")
    or config.get("gemini", {}).get("api_key2")
)

claude_model = ChatAnthropic(model="claude-3-haiku-20240307", anthropic_api_key=claude_key) if claude_key else None
gemini_model = ChatGooglePalm(model="models/chat-bison-001", google_api_key=gemini_key) if gemini_key else None

# === Prompt Template ===
prompt_template = ChatPromptTemplate.from_template("""
You are a paid search marketing expert.

Given a set of search queries, summarize their shared intent.
Return ONLY a valid JSON object with the following keys:
- cluster_name: short label for the group
- summary: short explanation of what these queries are about
- sample_queries: 2-3 example queries
- ad_group_name: suggested name
- headlines: 1-2 promotional headlines

Queries:
{query_preview}

Output:
{{
  "cluster_name": "...",
  "summary": "...",
  "sample_queries": ["..."],
  "ad_group_name": "...",
  "headlines": ["...", "..."]
}}
""")

# === JSON Parser + Fallback ===
parser = JsonOutputParser()

def extract_json_fallback(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as e:
            print("Fallback JSON decode error:", e)
    return None

# === LLM Call with Resilient Parsing ===
def get_llm_response(prompt_text):
    message = [HumanMessage(content=prompt_text)]
    try:
        if claude_model:
            response = claude_model.invoke(message)
            raw_text = response.content
            try:
                return parser.parse(raw_text)
            except Exception:
                print("LangChain JSON parser failed — trying regex fallback for Claude")
                return extract_json_fallback(raw_text)
    except Exception as e:
        print("Claude failed:", e)

    try:
        if gemini_model:
            response = gemini_model.invoke(message)
            raw_text = response.content
            try:
                return parser.parse(raw_text)
            except Exception:
                print("LangChain JSON parser failed — trying regex fallback for Gemini")
                return extract_json_fallback(raw_text)
    except Exception as e:
        print("Gemini failed:", e)

    return None

# === Quick Smoke Test ===
if __name__ == "__main__":
    print("Testing LLM with sample query preview...\n")
    test_prompt = prompt_template.format(query_preview="- shoes for running\n- best trail running shoes")
    test_output = get_llm_response(test_prompt)
    print("Sample Output:\n", test_output)

    # === Run Full Summary Generation ===
    outputs = []
    for cluster_id, queries in tqdm(clusters.items(), desc="Summarizing clusters"):
        preview = "\n".join(f"- {q}" for q in queries[:10])
        prompt = prompt_template.format(query_preview=preview)
        result = get_llm_response(prompt)
        if result:
            result["cluster_id"] = cluster_id
            outputs.append(result)
        else:
            print(f"Failed to summarize cluster {cluster_id}")

    if outputs:
        out_df = pd.DataFrame(outputs)
        out_df.to_parquet("output/cluster_summaries_langchain.parquet", index=False)
        out_df.to_csv("output/cluster_summaries_langchain.csv", index=False)
        print("\nCluster summaries saved to output/")
    else:
        print("\nNo summaries generated.")
