import pandas as pd
from sklearn.cluster import KMeans
from pathlib import Path
import numpy as np

# === Load Embeddings ===
embedding_file = Path("output/query_embeddings.parquet")
df = pd.read_parquet(embedding_file)

# === Extract embedding columns ===
embedding_cols = [col for col in df.columns if col.startswith("emb_")]
X = df[embedding_cols].values

# === Run KMeans ===
n_clusters = 10  # Tune this value later
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
cluster_labels = kmeans.fit_predict(X)

# === Attach cluster info ===
df["cluster_id"] = cluster_labels
centroids = kmeans.cluster_centers_

# === Optional: Save centroids ===
centroid_df = pd.DataFrame(centroids, columns=embedding_cols)
centroid_df["cluster_id"] = range(n_clusters)
centroid_df.to_parquet("output/cluster_centroids.parquet", index=False)

# === Save clustered queries ===
df.to_parquet("output/query_clusters.parquet", index=False)

# === Preview ===
print(df[["normalized_query", "cluster_id"]].head())
print("\nCluster sizes:\n", df["cluster_id"].value_counts())
