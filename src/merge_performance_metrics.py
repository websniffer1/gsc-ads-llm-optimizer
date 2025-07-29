import pandas as pd
from pathlib import Path

# Load clustered query assignments
query_clusters = pd.read_parquet("output/query_clusters.parquet")

# Load performance data from joined SQL result
perf_df = pd.read_parquet("output/full_joined_ads_data.parquet")

perf_df.columns = [col.lower() for col in perf_df.columns]
perf_df["date"] = pd.to_datetime(perf_df["date"])

# Ensure date is datetime
query_clusters["date"] = pd.to_datetime(query_clusters["date"])


# Merge on (normalized_query, brand_code, source, date)
merged = query_clusters.merge(
    perf_df[["normalized_query", "brand_code", "source", "date", "cvr_30d_avg", "roas_90d_avg"]],
    on=["normalized_query", "brand_code", "source", "date"],
    how="left"
)

# Fill missing CTR/ROAS with fallback values
merged["ctr"] = merged["cvr_30d_avg"].fillna(2.5)
merged["roas"] = merged["roas_90d_avg"].fillna(3.0)
merged = merged.drop(columns=["cvr_30d_avg", "roas_90d_avg"])

# Save updated file
merged.to_parquet("output/query_clusters_enriched.parquet", index=False)
merged.to_csv("output/query_clusters_enriched.csv", index=False)

print(f"Enriched file saved with CTR/ROAS: {merged.shape}")
