import json
import logging
import warnings
from collections import Counter
from pathlib import Path
from typing import Tuple, Optional, Union

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


def _get_kmeans(n_clusters: int, seed: int = 42, n_init: str | int = "auto"):
    try:
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init)
    except TypeError:
        # Older sklearn versions
        return KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)


def _read_any(p: Union[str, Path]) -> pd.DataFrame:
    p_str = str(p)
    if p_str.lower().endswith(".parquet"):
        return pd.read_parquet(p_str)
    return pd.read_csv(p_str)


def _embedding_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, list[str]]:
    emb_cols = [c for c in df.columns if str(c).startswith("emb_")]
    if not emb_cols:
        raise KeyError("No embedding columns (prefix 'emb_') found in embeddings file.")
    X = df[emb_cols].values
    return X, emb_cols


def run_cluster_diagnostics(X_full: np.ndarray, seed: int, save_plots_dir: Optional[Path]) -> Tuple[Optional[int], Optional[Path]]:
    """
    Lightweight diagnostics: elbow via 2nd diff of inertia + silhouette.
    Saves JSON (no plotting here).
    """
    logger.info("Running cluster diagnostics to find optimal 'k'...")
    n = X_full.shape[0]
    if n < 3:
        logger.warning("Too few rows for diagnostics.")
        return None, None

    SAMPLE_SIZE = 5000
    rng = np.random.default_rng(seed)
    if n > SAMPLE_SIZE:
        logger.info("Downsampling for diagnostics: %s -> %s", n, SAMPLE_SIZE)
        idx = rng.choice(n, size=SAMPLE_SIZE, replace=False)
        X = X_full[idx]
    else:
        X = X_full

    max_k = int(min(16, max(3, X.shape[0] - 1)))
    k_values = list(range(2, max_k))
    inertias, silhouettes = [], []

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for k in k_values:
            km = MiniBatchKMeans(n_clusters=k, batch_size=1024, random_state=seed, n_init="auto")
            labels = km.fit_predict(X)
            inertias.append(float(km.inertia_))
            try:
                silhouettes.append(float(silhouette_score(X, labels)))
            except Exception:
                silhouettes.append(np.nan)

    # Elbow via second derivative
    optimal_k_by_elbow = None
    if len(inertias) > 2:
        diffs2 = np.diff(inertias, 2)
        if len(diffs2) > 0:
            elbow_idx = int(np.argmax(diffs2))
            optimal_k_by_elbow = k_values[elbow_idx]

    # Best silhouette
    optimal_k_by_sil = None
    valid = [(i, s) for i, s in enumerate(silhouettes) if s == s]
    if valid:
        best_idx = max(valid, key=lambda t: t[1])[0]
        optimal_k_by_sil = k_values[best_idx]

    optimal_k = optimal_k_by_sil or optimal_k_by_elbow

    diag_path = None
    if save_plots_dir:
        save_plots_dir.mkdir(parents=True, exist_ok=True)
        diag = {
            "k_values": k_values,
            "inertias": inertias,
            "silhouette_scores": [None if np.isnan(s) else s for s in silhouettes],
            "optimal_k": int(optimal_k) if optimal_k else None,
        }
        diag_path = Path(save_plots_dir) / "cluster_diagnostics.json"
        diag_path.write_text(json.dumps(diag, indent=2), encoding="utf-8")

    logger.info("Diagnostics complete. optimal_k=%s", optimal_k)
    return (int(optimal_k) if optimal_k else None), diag_path


def _cluster_queries(df: pd.DataFrame, n_clusters: int, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X, emb_cols = _embedding_matrix(df)
    if len(X) < n_clusters:
        raise ValueError(f"Not enough rows ({len(X)}) for n_clusters={n_clusters}")

    km = _get_kmeans(n_clusters=n_clusters, seed=seed, n_init="auto")
    labels = km.fit_predict(X)

    out = df.copy()
    out["cluster_id"] = labels

    centroids = pd.DataFrame(km.cluster_centers_, columns=emb_cols)
    centroids["cluster_id"] = range(n_clusters)
    return out, centroids


def run_clustering_pipeline(
    *,
    embeddings_path: Union[str, Path],
    force_k: Optional[int] = None,
    seed: int = 42,
    save_plots_dir: Optional[str] = None,
    dest_uri_base: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[int]]:
    """
    Orchestrated clustering entrypoint expected by pipeline_nodes.py.

    Returns:
        clusters_df, optimal_k
    """
    if not embeddings_path:
        raise FileNotFoundError(f"embeddings_path not provided")

    df = _read_any(embeddings_path)
    X, _ = _embedding_matrix(df)

    if force_k:
        optimal_k = int(force_k)
        logger.info("Clustering forced to k=%s", optimal_k)
    else:
        optimal_k, _ = run_cluster_diagnostics(X, seed=seed, save_plots_dir=Path(save_plots_dir) if save_plots_dir else None)
        if not optimal_k:
            # Fallback heuristic if diagnostics fail
            optimal_k = max(2, min(8, int(np.sqrt(len(df)))))  # simple heuristic
            logger.warning("Diagnostics failed; using heuristic k=%s", optimal_k)

    clusters_df, centroids_df = _cluster_queries(df, optimal_k, seed=seed)

    # Persist artifacts to S3 if requested
    if dest_uri_base:
        base = dest_uri_base.rstrip("/")
        assign_uri    = f"{base}/output/clusters.parquet"
        centroids_uri = f"{base}/output/cluster_centroids.parquet"
        try:
            clusters_df.to_parquet(assign_uri, index=False)
            centroids_df.to_parquet(centroids_uri, index=False)
            logger.info("Cluster artifacts saved to S3: %s , %s", assign_uri, centroids_uri)
        except Exception as e:
            logger.warning("Failed to save cluster artifacts to S3: %s", e)

    # Log cluster sizes
    counts = dict(Counter(clusters_df["cluster_id"]))
    logger.info("Cluster sizes: %s", counts)

    return clusters_df, optimal_k


# ----------------------------
# Standalone test
# ----------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    # quick synthetic test
    n = 1000
    d = pd.DataFrame(np.random.rand(n, 384), columns=[f"emb_{i}" for i in range(384)])
    d["normalized_query"] = [f"query_{i}" for i in range(n)]
    tmp = Path("./output/embeddings_test.parquet")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(tmp, index=False)

    clusters, k = run_clustering_pipeline(embeddings_path=tmp, seed=42)
    print("Done. k=", k, "rows=", len(clusters))
