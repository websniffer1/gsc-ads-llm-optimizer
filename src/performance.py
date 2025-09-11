import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# -----------------------------------------------------------
# Helpers
# -----------------------------------------------------------

def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _lower_str_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].astype("string").str.lower()
    return df

def _z_test_two_proportions(x1: float, n1: float, x2: float, n2: float) -> Tuple[float, float]:
    """
    Two-proportion z-test (pooled). Returns (z, p_two_tailed).
    Guarded for zeros/NaNs.
    """
    try:
        if any(v is None for v in [x1, n1, x2, n2]):
            return np.nan, np.nan
        if min(n1, n2) <= 0:
            return np.nan, np.nan
        p1 = x1 / n1
        p2 = x2 / n2
        p_pool = (x1 + x2) / (n1 + n2) if (n1 + n2) > 0 else np.nan
        se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) if p_pool == p_pool else np.nan
        if se and se > 0:
            z = (p1 - p2) / se
            # two-tailed p from normal(0,1)
            from math import erf, sqrt
            Phi = 0.5 * (1 + erf(abs(z) / sqrt(2)))
            p = 2 * (1 - Phi)
            return float(z), float(p)
    except Exception:
        pass
    return np.nan, np.nan

def _safe_rate(num: float, den: float) -> float:
    if den is None or den == 0:
        return np.nan
    return num / den

# -----------------------------------------------------------
# Core computations (memory-safe)
# -----------------------------------------------------------

def _pre_aggregate_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-aggregate at (normalized_query, brand_code, source)
    """
    raw_df = raw_df.copy()
    raw_df.columns = raw_df.columns.str.lower()
    _lower_str_cols(raw_df, ["normalized_query", "brand_code", "source"])
    # CHANGED: include ads_conversions_value
    _coerce_numeric(
        raw_df,
        ["ads_impressions", "ads_clicks", "ads_conversions", "ads_conversions_value", "ads_cost_usd"]
    )

    required = [
        "normalized_query", "brand_code", "source",
        "ads_impressions", "ads_clicks", "ads_conversions", "ads_conversions_value", "ads_cost_usd"
    ]
    miss = [c for c in required if c not in raw_df.columns]
    if miss:
        raise KeyError(f"raw_df missing required columns: {miss}")

    small = (
        raw_df[required]
        .groupby(["normalized_query", "brand_code", "source"], as_index=False)
        .sum()
    )

    # Downcast for memory
    for c in ["ads_impressions", "ads_clicks", "ads_conversions"]:
        small[c] = pd.to_numeric(small[c], downcast="integer")
    # CHANGED: downcast conversions_value & cost to float
    for c in ["ads_conversions_value", "ads_cost_usd"]:
        small[c] = pd.to_numeric(small[c], downcast="float")

    return small


def _join_clusters(agg_query_df: pd.DataFrame, cluster_df: pd.DataFrame) -> pd.DataFrame:
    cluster_df = cluster_df.copy()
    cluster_df.columns = cluster_df.columns.str.lower()
    if "normalized_query" not in cluster_df.columns or "cluster_id" not in cluster_df.columns:
        raise KeyError("cluster_df must contain ['cluster_id', 'normalized_query'].")

    cluster_map = cluster_df[["cluster_id", "normalized_query"]].drop_duplicates()
    merged = cluster_map.merge(agg_query_df, on="normalized_query", how="inner")
    return merged


def _aggregate_to_cluster(merged: pd.DataFrame) -> pd.DataFrame:
    agg_df = (
        merged
        .groupby(["cluster_id", "brand_code", "source"], dropna=False)
        .agg(
            ads_impressions=("ads_impressions", "sum"),
            ads_clicks=("ads_clicks", "sum"),
            ads_conversions=("ads_conversions", "sum"),
            ads_conversions_value=("ads_conversions_value", "sum"),  # CHANGED
            ads_cost_usd=("ads_cost_usd", "sum"),
        )
        .reset_index()
    )
    _lower_str_cols(agg_df, ["source", "brand_code"])
    _coerce_numeric(
        agg_df,
        ["ads_impressions", "ads_clicks", "ads_conversions", "ads_conversions_value", "ads_cost_usd"]
    )

    # Compute metrics (ads only)
    ads_mask = agg_df["source"].eq("ads")
    agg_df["ctr"] = np.where(
        ads_mask, agg_df["ads_clicks"] / agg_df["ads_impressions"].replace(0, np.nan), np.nan
    )
    # CVR stays based on conversion COUNT
    agg_df["cvr"] = np.where(
        ads_mask, agg_df["ads_conversions"] / agg_df["ads_clicks"].replace(0, np.nan), np.nan
    )
    # CHANGED: ROAS uses conversions VALUE (revenue)
    agg_df["roas"] = np.where(
        ads_mask, agg_df["ads_conversions_value"] / agg_df["ads_cost_usd"].replace(0, np.nan), np.nan
    )
    return agg_df


def _brand_global_baselines(agg_df: pd.DataFrame, brand_weight: float) -> pd.DataFrame:
    """
    Build brand and global baselines (ads only), then a weighted baseline.
    ROAS baseline uses conversions VALUE / cost.
    """
    ads = agg_df[agg_df["source"] == "ads"].copy()
    if ads.empty:
        out = agg_df.copy()
        out["ctr_baseline"] = np.nan
        out["cvr_baseline"] = np.nan
        out["roas_baseline"] = np.nan
        return out

    # Brand-level baseline
    brand_base = (
        ads
        .groupby("brand_code", as_index=False)
        .agg(
            bc_clicks=("ads_clicks", "sum"),
            bc_impr=("ads_impressions", "sum"),
            bc_conv=("ads_conversions", "sum"),
            bc_value=("ads_conversions_value", "sum"),   # CHANGED
            bc_cost=("ads_cost_usd", "sum"),
        )
    )
    brand_base["bc_ctr"] = brand_base.apply(lambda r: _safe_rate(r["bc_clicks"], r["bc_impr"]), axis=1)
    brand_base["bc_cvr"] = brand_base.apply(lambda r: _safe_rate(r["bc_conv"], r["bc_clicks"]), axis=1)
    brand_base["bc_roas"] = brand_base.apply(lambda r: _safe_rate(r["bc_value"], r["bc_cost"]), axis=1)  # CHANGED

    # Global baseline
    g_clicks = ads["ads_clicks"].sum()
    g_impr = ads["ads_impressions"].sum()
    g_conv = ads["ads_conversions"].sum()
    g_value = ads["ads_conversions_value"].sum()   # CHANGED
    g_cost = ads["ads_cost_usd"].sum()
    g_ctr = _safe_rate(g_clicks, g_impr)
    g_cvr = _safe_rate(g_conv, g_clicks)
    g_roas = _safe_rate(g_value, g_cost)           # CHANGED

    out = agg_df.merge(brand_base[["brand_code", "bc_ctr", "bc_cvr", "bc_roas"]], on="brand_code", how="left")
    out["ctr_baseline"] = brand_weight * out["bc_ctr"] + (1 - brand_weight) * g_ctr
    out["cvr_baseline"] = brand_weight * out["bc_cvr"] + (1 - brand_weight) * g_cvr
    out["roas_baseline"] = brand_weight * out["bc_roas"] + (1 - brand_weight) * g_roas
    return out.drop(columns=["bc_ctr", "bc_cvr", "bc_roas"], errors="ignore")


def _apply_low_volume_flags(df: pd.DataFrame, min_impr: int, min_clicks: int, min_conv: int) -> pd.DataFrame:
    """
    Low-volume remains based on counts, not value.
    """
    df = df.copy()
    df["low_volume"] = (
        (df["ads_impressions"].fillna(0) < min_impr) |
        (df["ads_clicks"].fillna(0) < min_clicks) |
        (df["ads_conversions"].fillna(0) < min_conv)
    )
    return df


def _cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize at (cluster_id, brand_code, source) with flags for above/below.
    """
    keep_cols = [
        "cluster_id", "brand_code", "source",
        "ads_impressions", "ads_clicks", "ads_conversions", "ads_conversions_value", "ads_cost_usd",  # CHANGED
        "ctr", "cvr", "roas",
        "ctr_baseline", "cvr_baseline", "roas_baseline",
        "low_volume", "ctr_sig", "cvr_sig", "roas_above"
    ]
    d = df[keep_cols].copy()

    # Core performance score (simple, adjust as you wish)
    d["perf_score"] = (
        (d["ctr_sig"].fillna(False).astype(int) * 1.0) +
        (d["cvr_sig"].fillna(False).astype(int) * 1.0) +
        (d["roas_above"].fillna(False).astype(int) * 0.5)
    )

    d["is_above_avg"] = (~d["low_volume"]) & (
        d["ctr_sig"].fillna(False) | d["cvr_sig"].fillna(False) | d["roas_above"].fillna(False)
    )

    return d


# -----------------------------------------------------------
# Public API expected by pipeline_nodes.py
# -----------------------------------------------------------

def run_performance_analysis(
    *,
    raw_path: Path,
    clusters_path: Path,
    hist_days: int = 90,
    brand_weight: float = 0.5,
    alpha: float = 0.05,
    test_type: str = "prop",
    min_impr: int = 200,
    min_clicks: int = 20,
    min_conv: int = 1,
    exclude_branded: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Reads parquet/CSV inputs, computes per-(cluster,brand,source) metrics vs. baselines,
    returns (perf_df, flags_df, summary_df).

    ROAS is computed from ads_conversions_value / ads_cost_usd.
    CVR remains ads_conversions / ads_clicks.
    """
    if not raw_path or not Path(raw_path).exists():
        raise FileNotFoundError(f"raw_path not found: {raw_path}")
    if not clusters_path or not Path(clusters_path).exists():
        raise FileNotFoundError(f"clusters_path not found: {clusters_path}")

    # Load inputs
    def _read_any(p: Path) -> pd.DataFrame:
        p = Path(p)
        if p.suffix.lower() == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)

    raw_df = _read_any(Path(raw_path))
    cluster_df = _read_any(Path(clusters_path))

    # Aggregate & compute
    agg_query = _pre_aggregate_raw(raw_df)
    merged = _join_clusters(agg_query, cluster_df)
    agg_df = _aggregate_to_cluster(merged)

    # Only evaluate for ADS rows; keep others for completeness
    ads_mask = agg_df["source"].eq("ads")
    base_df = agg_df.copy()
    base_df = _brand_global_baselines(base_df, brand_weight=brand_weight)

    # Low volume flags
    base_df = _apply_low_volume_flags(base_df, min_impr=min_impr, min_clicks=min_clicks, min_conv=min_conv)

    # Prepare empty columns for flags to ensure they exist
    for col in ['ctr_z', 'ctr_p', 'ctr_sig', 'cvr_z', 'cvr_p', 'cvr_sig', 'roas_diff', 'roas_above']:
        if col in ['ctr_sig', 'cvr_sig', 'roas_above']:
            base_df[col] = False
        else:
            base_df[col] = np.nan

    # For ads rows only, calculate statistics
    if ads_mask.any():
        ads_df = base_df[ads_mask].copy()
        
        # CTR stats
        ctr_z_list, ctr_p_list = [], []
        for _, r in ads_df.iterrows():
            z, p = _z_test_two_proportions(
                r.get("ads_clicks", 0.0), r.get("ads_impressions", 0.0),
                r.get("ctr_baseline", np.nan) * r.get("ads_impressions", 0.0), r.get("ads_impressions", 0.0)
            )
            ctr_z_list.append(z)
            ctr_p_list.append(p)
        
        ads_df['ctr_z'] = ctr_z_list
        ads_df['ctr_p'] = ctr_p_list
        ads_df['ctr_sig'] = ads_df['ctr_p'] <= alpha
        
        # CVR stats (still based on conversion counts)
        cvr_z_list, cvr_p_list = [], []
        for _, r in ads_df.iterrows():
            z, p = _z_test_two_proportions(
                r.get("ads_conversions", 0.0), r.get("ads_clicks", 0.0),
                r.get("cvr_baseline", np.nan) * r.get("ads_clicks", 0.0), r.get("ads_clicks", 0.0)
            )
            cvr_z_list.append(z)
            cvr_p_list.append(p)
        
        ads_df['cvr_z'] = cvr_z_list
        ads_df['cvr_p'] = cvr_p_list
        ads_df['cvr_sig'] = ads_df['cvr_p'] <= alpha
        
        # ROAS comparison (value-based)
        ads_df['roas_diff'] = ads_df['roas'] - ads_df['roas_baseline']
        ads_df['roas_above'] = ads_df['roas_diff'] > 0
        
        # Keep dtypes aligned before update
        for col in ads_df.columns:
            if col in base_df.columns:
                try:
                    ads_df[col] = ads_df[col].astype(base_df[col].dtype)
                except Exception:
                    pass
        
        base_df.update(ads_df)

    # flags_df: only flags/diagnostics
    flags_cols = [
        "cluster_id", "brand_code", "source",
        "low_volume", "ctr_z", "ctr_p", "ctr_sig",
        "cvr_z", "cvr_p", "cvr_sig",
        "roas_diff", "roas_above"
    ]
    flags_df = base_df[flags_cols].copy()

    # perf_df: full metrics + baselines
    perf_cols = [
        "cluster_id", "brand_code", "source",
        "ads_impressions", "ads_clicks", "ads_conversions", "ads_conversions_value", "ads_cost_usd",  # CHANGED
        "ctr", "cvr", "roas",
        "ctr_baseline", "cvr_baseline", "roas_baseline",
    ]
    perf_df = base_df[perf_cols].copy()

    # summary_df: compact driver for downstream selection/scoring
    summary_df = _cluster_summary(base_df)

    return perf_df, flags_df, summary_df
