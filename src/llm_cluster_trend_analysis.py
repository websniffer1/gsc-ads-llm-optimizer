import pandas as pd
from pathlib import Path
from llm_utils import analyze_trends
from retry import retry
from tqdm import tqdm

@retry(tries=3, delay=1, backoff=2)
def generate_summary(queries, date_range, cluster_id, brand_code, source):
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

def summarize_trends(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"cluster_id", "normalized_query", "date", "brand_code", "source"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Missing columns: {required_cols - set(df.columns)}")

    groups = df.groupby(["cluster_id", "brand_code", "source"])
    results = []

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
            "queries": queries,
            "summary": summary
        })

    result_df = pd.DataFrame(results)
    result_df.to_parquet("output/trend_summaries.parquet", index=False)
    result_df.to_csv("output/trend_summaries.csv", index=False)

    return result_df
