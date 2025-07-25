import pandas as pd
from pathlib import Path
from tqdm import tqdm
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))


from src.llm_utils import analyze_trends  # Make sure this is the new fallback function
#from src.utils import load_configured_dataframe  # Optional helper for flexible input

# -------------------------------
# Configurations
# -------------------------------
INPUT_PATH = Path("output/cluster_query_lists.parquet")  # Replace if needed
OUTPUT_PATH = Path("output/cluster_trend_summaries.csv")

SUMMARY_PROMPT_TEMPLATE = """You are a search marketing strategist. Given the following grouped search queries, summarize the overall user intent, trends, and opportunities in 1-2 sentences. Avoid repeating the raw queries.

Queries:
{queries}
"""

# -------------------------------
# Load Data
# -------------------------------
df = pd.read_parquet(INPUT_PATH)
if 'cluster_id' not in df.columns or 'queries' not in df.columns:
    raise ValueError("Input file must contain 'cluster_id' and 'queries' columns.")

# -------------------------------
# Summarize Each Cluster
# -------------------------------
summaries = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Summarizing clusters"):
    cluster_id = row['cluster_id']
    raw_queries = row['queries']

    prompt = SUMMARY_PROMPT_TEMPLATE.format(queries="\n".join(raw_queries).strip())

    try:
        summary = analyze_trends(prompt)
        summaries.append({"cluster_id": cluster_id, "summary": summary})
    except Exception as e:
        print(f"[ERROR] Cluster {cluster_id} failed: {e}")
        summaries.append({"cluster_id": cluster_id, "summary": ""})

# -------------------------------
# Save Output
# -------------------------------
summary_df = pd.DataFrame(summaries)
summary_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nCluster summaries saved to {OUTPUT_PATH}")
