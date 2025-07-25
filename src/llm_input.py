import pandas as pd

# Load clustered queries
df = pd.read_parquet("output/query_clusters.parquet")

# Optional: bring in performance metrics if available
summary = []

for cluster_id, group in df.groupby("cluster_id"):
    top_queries = group["normalized_query"].value_counts().head(10).tolist()
    summary.append({
        "cluster_id": cluster_id,
        "num_queries": len(group),
        "top_queries": top_queries
    })

summary_df = pd.DataFrame(summary)
summary_df.to_json("output/cluster_summaries.json", orient="records", indent=2)
summary_df.to_csv("output/cluster_summaries.csv", orient="records", indent=2)

print("Cluster summaries exported for LLM input.")
