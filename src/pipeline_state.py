# src/pipeline_state.py
from __future__ import annotations
from typing import TypedDict, Any, Dict, Optional, List, Annotated
from argparse import Namespace
from types import SimpleNamespace
from operator import add  # <-- ADD THIS for list reducers
import pandas as pd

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
    no_local_output: Optional[bool]
    s3_base: Optional[str]  # <-- ADD THIS (used in your nodes)
    s3_latest: Optional[str]  # <-- ADD THIS (used in your nodes)

    # Artifacts: prefer file paths over DataFrames to keep state serializable
    raw_path: Optional[str]
    df_raw_path: Optional[str]
    embedding_path: Optional[str]
    cluster_path: Optional[str]
    perf_summary_path: Optional[str]
    report_path: Optional[str]
    ads_path: Optional[str]
    ads_csv_path: Optional[str]  # <-- ADD THIS (used in reporting_node)
    vector_store_path: Optional[str]  # <-- ADD THIS (used in reporting_node)
    business_rules_path: Optional[str]  # <-- ADD THIS (used in main)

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
    conn: Any

    # Errors (use Annotated with add to append instead of replace)
    errors: Annotated[List[str], add]

    # ===== EMAIL & ATTACHMENTS ===== 
    # These are CRITICAL for email functionality
    email_attachments: Annotated[List[str], add]  # <-- ADD THIS (list of file paths)
    email: Optional[Dict[str, Any]]  # <-- ADD THIS (email metadata/config)
    
    # Clustering decision metadata (used in auto-skip logic)
    clustering_decision: Optional[Dict[str, Any]]  # <-- ADD THIS