import pandas as pd
import os
from pathlib import Path

def generate_cluster_lookup():
    # Load enriched summaries
    input_path = "output/enriched_trend_summaries.parquet"
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Missing file: {input_path}")

    df = pd.read_parquet(input_path)

    # Check that required columns exist
    required_cols = {"queries", "cluster_id", "brand_code", "source"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing columns in enriched summary file: {missing}")

    # Normalize and explode queries
    df["queries"] = df["queries"].apply(eval if isinstance(df["queries"].iloc[0], str) else lambda x: x)
    df_exploded = df.explode("queries").copy()

    df_exploded["normalized_query"] = (
        df_exploded["queries"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    cluster_lookup = df_exploded[["normalized_query", "cluster_id", "brand_code", "source"]].drop_duplicates()

    # Save
    Path("output").mkdir(exist_ok=True)
    cluster_lookup.to_csv("output/cluster_lookup.csv", index=False)
    cluster_lookup.to_parquet("output/cluster_lookup.parquet", index=False)

    print("Cluster lookup generated.")
    print(cluster_lookup.sample(5))

if __name__ == "__main__":
    generate_cluster_lookup()
