# src/pipeline_state.py
from __future__ import annotations
from typing import TypedDict, Any, Dict, Optional, List
from argparse import Namespace
from types import SimpleNamespace
import pandas as pd  # Optional: avoid putting actual DataFrames into state at runtime

def get_arg(args, key, default=None):
    if isinstance(args, dict):
        return args.get(key, default)
    if isinstance(args, (Namespace, SimpleNamespace)):
        return getattr(args, key, default)
    raise TypeError(f"Unsupported args type: {type(args)}")

class PipelineState(TypedDict, total=False):
    # CLI + config
    args: Dict[str, Any]
    cfg: Dict[str, Any]

    # Run metadata
    week_id: str
    timestamp: str

    # Paths (string-serialized for checkpoint safety)
    root_dir: str
    output_dir: str
    reports_dir: str
    plots_dir: str
    logs_dir: str
    run_dir: str

        # Storage
    s3_base_uri: Optional[str]     
    no_local_output: Optional[bool]  # (optional toggle)

    # Artifacts: prefer file paths over DataFrames to keep state serializable
    raw_path: Optional[str]                 # <-- add (used by nodes)
    df_raw_path: Optional[str]              # legacy; still allowed
    embedding_path: Optional[str]
    cluster_path: Optional[str]
    perf_summary_path: Optional[str]
    report_path: Optional[str]
    ads_path: Optional[str]

    # (Avoid putting DataFrames into state; but keep optional keys for legacy compatibility)
    df_raw: Optional[pd.DataFrame]
    embedding_df: Optional[pd.DataFrame]
    clustered_df: Optional[pd.DataFrame]
    performance_df: Optional[pd.DataFrame]
    ads_df: Optional[pd.DataFrame]

    # Models / services / misc
    vector_store: Any
    optimal_k: Optional[int]

    # KPI counters surfaced in email/report
    n_queries_total: Optional[int]
    n_queries_filtered_low_volume: Optional[int]
    n_clusters: Optional[int]
    n_clusters_above_threshold: Optional[int]
    n_ads_generated: Optional[int]
    n_ads_rejected: Optional[int]

    # External connections
    conn: Any  # e.g., Snowflake connection or None

    # Errors
    errors: List[str]
