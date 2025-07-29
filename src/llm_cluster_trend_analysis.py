import pandas as pd
from pathlib import Path
from llm_utils import analyze_trends
from retry import retry
from tqdm import tqdm

# Load clustered query data
df = pd.read_parquet("output/query_clusters.parquet")

# Ensure required columns
required_cols = {"cluster_id", "normalized_query", "date", "brand_code", "source"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Group by (cluster_id, brand_code, source)
groups = df.groupby(["cluster_id", "brand_code", "source"])

# Container for trend summaries
results = []

@retry(tries=3, delay=1, backoff=2)
def generate_summary(queries, date_range, cluster_id, brand_code, source):
    # Limit number of queries included in prompt
    max_queries = 50
    if len(queries) > max_queries:
        queries = queries[:max_queries]

    prompt = f"""
You are a marketing analyst. Summarize recent search trends for a cluster of queries related to the brand '{brand_code}' from {source.upper()}.

Date Range: {date_range[0]} to {date_range[1]}
Query Cluster (showing up to {max_queries}):
{chr(10).join(f"- {q}" for q in queries)}

Focus on shifts in intent, search patterns, or new themes over time. Be concise, actionable, and avoid generic advice.
"""

    return analyze_trends(prompt)

# Generate summaries per cluster group with progress bar
print(f"Generating summaries for {len(groups)} cluster-brand-source combinations...\n")
for (cluster_id, brand_code, source), group_df in tqdm(groups, desc="Summarizing clusters", unit="cluster"):
    queries = group_df["normalized_query"].dropna().unique().tolist()
    if not queries:
        continue

    date_range = (
        group_df["date"].min().strftime("%Y-%m-%d"),
        group_df["date"].max().strftime("%Y-%m-%d")
    )



    try:
        summary = generate_summary(queries, date_range, cluster_id, brand_code, source)
    except Exception as e:
        print(f"[ERROR] Cluster {cluster_id}, Brand '{brand_code}', Source '{source}': {e}")
        summary = "SUMMARY_FAILED"

    results.append({
        "cluster_id": cluster_id,
        "brand_code": brand_code,
        "source": source,
        "date_start": date_range[0],
        "date_end": date_range[1],
        "num_queries": len(queries),
        "summary": summary
    })

# Save results to Parquet and CSV
output_path_parquet = Path("output/trend_summaries.parquet")
output_path_csv = Path("output/trend_summaries.csv")

result_df = pd.DataFrame(results)

print(f"\nSaving {len(results)} summaries to:")
print(f"- {output_path_parquet}")
print(f"- {output_path_csv}")

result_df.to_parquet(output_path_parquet, index=False)
result_df.to_csv(output_path_csv, index=False)

