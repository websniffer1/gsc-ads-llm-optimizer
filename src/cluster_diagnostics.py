import pandas as pd
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# === Load Embeddings ===
embedding_file = Path("output/query_embeddings.parquet")
df = pd.read_parquet(embedding_file)

# === Extract embedding columns ===
embedding_cols = [col for col in df.columns if col.startswith("emb_")]
X_full = df[embedding_cols].values

# === Optional: Downsample for speed ===
SAMPLE_SIZE = 5000
if len(X_full) > SAMPLE_SIZE:
    df_sampled = df.sample(n=SAMPLE_SIZE, random_state=42)
    X = df_sampled[embedding_cols].values
else:
    X = X_full

# === Range of k values to evaluate ===
k_values = range(2, 11)  # Faster range

# === Track metrics ===
inertias = []
silhouette_scores = []

# === Evaluate MiniBatchKMeans for different values of k ===
print("Running KMeans diagnostics on sample...")
for k in tqdm(k_values, desc="Clustering with different k"):
    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=1024, random_state=42)
    cluster_labels = kmeans.fit_predict(X)
    inertias.append(kmeans.inertia_)

    try:
        silhouette = silhouette_score(X, cluster_labels)
    except Exception as e:
        silhouette = np.nan
        print(f"Silhouette failed for k={k}: {e}")
    silhouette_scores.append(silhouette)

# === Plot Results ===
output_dir = Path("output")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_values, inertias, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(k_values, silhouette_scores, marker='o')
plt.title("Silhouette Score")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Score")

plt.tight_layout()
diagnostic_path = output_dir / "cluster_diagnostics.png"
plt.savefig(diagnostic_path)
plt.show()

print(f"\nCluster diagnostics complete. Plot saved to {diagnostic_path}")
