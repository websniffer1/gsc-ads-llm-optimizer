import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from pathlib import Path
from collections import Counter

def cluster_queries(df: pd.DataFrame, n_clusters: int = 6) -> pd.DataFrame:
    assert "emb_0" in df.columns, "Expected precomputed embeddings. Did you forget to run generate_embeddings.py?"
    """Cluster search queries based on embedding columns and return labeled DataFrame."""

    embedding_cols = [col for col in df.columns if col.startswith("emb_")]
    if not embedding_cols:
        raise ValueError("No embedding columns found (expected columns starting with 'emb_').")

    X = df[embedding_cols].values

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X)

    df = df.copy()
    df["cluster_id"] = cluster_labels

    # Save centroids for inspection
    centroid_df = pd.DataFrame(kmeans.cluster_centers_, columns=embedding_cols)
    centroid_df["cluster_id"] = range(n_clusters)
    centroid_df.to_parquet("output/cluster_centroids.parquet", index=False)

    # Log cluster sizes
    cluster_counts = Counter(cluster_labels)
    print(f"\nCluster sizes: {dict(cluster_counts)}")
    if set(range(n_clusters)) - set(cluster_counts.keys()):
        print("Warning: Some clusters are empty.")
    else:
        print("All clusters populated.")

    return df

# Optional: Keep script runnable standalone
if __name__ == "__main__":
    input_path = Path("output/query_embeddings_with_source.parquet")
    df = pd.read_parquet(input_path)
    clustered_df = cluster_queries(df)
    clustered_df.to_parquet("output/query_clusters.parquet", index=False)
