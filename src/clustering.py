import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from pathlib import Path
from collections import Counter

# === Load Embeddings ===
embedding_file = Path("output/query_embeddings.parquet")
df = pd.read_parquet(embedding_file)

# === Extract embedding columns ===
embedding_cols = [col for col in df.columns if col.startswith("emb_")]
X = df[embedding_cols].values

# === Run KMeans ===
n_clusters = 10
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
cluster_labels = kmeans.fit_predict(X)

# === Attach cluster info ===
df["cluster_id"] = cluster_labels
centroids = kmeans.cluster_centers_

# === Save cluster centroids ===
centroid_df = pd.DataFrame(centroids, columns=embedding_cols)
centroid_df["cluster_id"] = range(n_clusters)
centroid_df.to_parquet("output/cluster_centroids.parquet", index=False)

# === Save clustered queries ===
df.to_parquet("output/query_clusters.parquet", index=False)

# === Log cluster distribution
cluster_counts = Counter(cluster_labels)
print(f"\nCluster sizes: {dict(cluster_counts)}")

# Check for any missing cluster IDs
missing_clusters = set(range(n_clusters)) - set(cluster_counts.keys())
if missing_clusters:
    print(f"\nWarning: The following clusters are empty: {missing_clusters}")
else:
    print("\nAll clusters populated.")
