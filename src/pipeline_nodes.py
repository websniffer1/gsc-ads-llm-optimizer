# src/pipeline_nodes.py
from __future__ import annotations
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import shutil
import pandas as pd
import numpy as np
import csv

from src.pipeline_state import PipelineState
from src.config import get_pipeline_config
from src.data_extract import get_snowflake_connection, extract_from_snowflake
from src.embeddings import generate_embeddings
from src.clustering import run_clustering_pipeline
from src.performance import run_performance_analysis
from src.reporting import (
    generate_report,
    create_cluster_summary_data,
)
from src.llm_generate_ads import generate_ads_for_clusters

logger = logging.getLogger(__name__)

# -----------------------------
# Helpers (IO / compat / utils)
# -----------------------------

def _ensure_df(x) -> pd.DataFrame:
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame()

def _parquet_rowcount(p: Path | str) -> int:
    """Rowcount via metadata (fast); falls back to pandas."""
    try:
        import pyarrow.parquet as pq
        m = pq.ParquetFile(str(p)).metadata
        return int(m.num_rows) if m else 0
    except Exception:
        try:
            return int(len(pd.read_parquet(p)))
        except Exception:
            return 0


def _read_df_any(p: Path | str | None) -> pd.DataFrame | None:
    if not p:
        return None
    p = Path(p)
    if not p.exists():
        return None
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _get_run_dir(state) -> Path:
    # Safe fallback: logs/run_fallback if run_dir wasn't passed
    try:
        rd = state.get("run_dir")
        if rd:
            return Path(rd)
        ld = state.get("logs_dir")
        if ld:
            return Path(ld) / "run_fallback"
    except Exception:
        pass
    return Path("./logs/run_fallback")

def _safe_write(df: pd.DataFrame | None, path: Path) -> Path | None:
    try:
        if df is None or df.empty:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".parquet":
            df.to_parquet(path, index=False)
        elif path.suffix.lower() == ".csv":
            # No truncation with proper quoting
            df.to_csv(path, index=False, quoting=csv.QUOTE_ALL)
        else:
            # default to parquet if odd suffix
            path = path.with_suffix(".parquet")
            df.to_parquet(path, index=False)
        return path
    except Exception as e:
        logger.error(f"Failed to write {path}: {e}")
        return None


def _mirror(src: Path | None, dest_folder: Path) -> Path | None:
    if not src or not src.exists():
        return None
    dest_folder.mkdir(parents=True, exist_ok=True)
    dest = dest_folder / src.name
    try:
        shutil.copy2(src, dest)
        return dest
    except Exception as e:
        logger.error(f"Failed to mirror {src} -> {dest}: {e}")
        return None


def _count(df: pd.DataFrame | None) -> int:
    try:
        return 0 if df is None else len(df)
    except Exception:
        return 0


# --- signature-safe call helpers ---

def _call_extract_compat(func, state_args: dict, **kwargs):
    """
    Some extract functions require a positional 'args' (Namespace-like).
    Others accept only specific kwargs. This adapter handles both.
    """
    import inspect
    from types import SimpleNamespace

    try:
        sig = inspect.signature(func)
    except Exception:
        # last resort: try raw kwargs only
        return func(**kwargs)

    call_kwargs = {}
    if "args" in sig.parameters:
        ns = state_args
        if not isinstance(ns, SimpleNamespace):
            ns = SimpleNamespace(**(state_args or {}))
        call_kwargs["args"] = ns

    for k, v in kwargs.items():
        if k in sig.parameters:
            call_kwargs[k] = v

    return func(**call_kwargs)


def _call_generate_report_flex(
    func,
    *,
    title: str,
    cluster_summary_df: pd.DataFrame | None,
    performance_df: pd.DataFrame | None,
    ads_df: pd.DataFrame | None,
    cluster_df: pd.DataFrame | None,
    plots_dir: str,
    output_dir: str,
    download_csv_relative: str,
    skip_pdf: bool,
):
    """
    Try several plausible signatures for generate_report, returning (html_path, pdf_path|None).
    """
    import inspect

    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())

    # Normalize paths
    plots_dir_path = Path(plots_dir) if isinstance(plots_dir, str) else plots_dir
    output_dir_path = Path(output_dir) if isinstance(output_dir, str) else output_dir

    # Build kwargs by available names
    kwargs = {}
    name_map = {
        "reports_dir": output_dir_path,
        "output_dir": output_dir_path,
        "plots_dir": plots_dir_path,
        "title": title,
        "report_title": title,
        "week_id": title,
        "report_data": cluster_summary_df,
        "cluster_summary_df": cluster_summary_df,
        "performance_df": performance_df,
        "ads_df": ads_df,
        "cluster_data": cluster_df,
        "download_csv_relative": download_csv_relative,
        "csv_download_relpath": download_csv_relative,
        "csv_relpath": download_csv_relative,
        "download_csv_path": download_csv_relative,
        "skip_pdf": skip_pdf,
        "vector_store": None,
    }
    for k in param_names:
        if k in name_map and name_map[k] is not None:
            kwargs[k] = name_map[k]

    # Try kwargs call
    try:
        ret = func(**kwargs)
        if isinstance(ret, tuple) and len(ret) >= 1:
            return str(ret[0]) if ret[0] else None, (str(ret[1]) if len(ret) > 1 and ret[1] else None)
        if isinstance(ret, dict):
            html = ret.get("html") or ret.get("report_html_path") or ret.get("path")
            pdf  = ret.get("pdf") or ret.get("report_pdf_path")
            return (str(html) if html else None), (str(pdf) if pdf else None)
        if isinstance(ret, str):
            return ret, None
    except Exception:
        pass

    # Fallback: scan for generated file
    report_files = list(output_dir_path.glob("*.html"))
    if report_files:
        latest_report = max(report_files, key=lambda p: p.stat().st_mtime)
        pdf_path = latest_report.with_suffix(".pdf")
        return str(latest_report), (str(pdf_path) if pdf_path.exists() else None)

    # Last-ditch: build expected name
    expected_html = output_dir_path / f"weekly_report_{datetime.now().strftime('%Y%m%d')}.html"
    if expected_html.exists():
        pdf_path = expected_html.with_suffix(".pdf")
        return str(expected_html), (str(pdf_path) if pdf_path.exists() else None)

    raise TypeError(f"Unable to call generate_report with signature {param_names} and no report files found")


# -----------------------------
# Nodes
# -----------------------------

def setup_node(state: PipelineState) -> Dict[str, Any]:
    """
    Create folders, attach config, timestamp, and Snowflake connectivity flags.
    """
    args = state.get("args", {})
    run_dir = Path(state.get("run_dir", Path(state["logs_dir"]) / "run_unknown"))

    # Per-run subdirs already created by orchestrator, but enforce anyway
    (run_dir / "output").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    cfg = get_pipeline_config()
    state["cfg"] = cfg
    state["week_id"] = datetime.now().strftime("%G-W%V")

    if not args.get("skip_extraction", False):
        try:
            conn = get_snowflake_connection()
            if hasattr(conn, "close"):
                conn.close()
            state["sf_ok"] = True
        except Exception as e:
            state["sf_ok"] = False
            state.setdefault("errors", []).append(f"Snowflake connection failed: {e}")

    logger.info("Setup complete. week_id=%s", state["week_id"])
    return state


def extract_node(state: PipelineState) -> Dict[str, Any]:
    """
    Pull raw data from Snowflake according to filters. Save to run_dir/output.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"

    if args.get("skip_extraction", False):
        logger.info("Skipping extraction per CLI.")
        return state

    params = dict(
        brands=args.get("brands"),
        sources=args.get("sources"),
        since_days=int(args.get("since_days", 90)),
        date_col=args.get("date_col", "DATE"),
    )

    try:
        res = _call_extract_compat(extract_from_snowflake, state_args=args, **params)

        raw_path: Path | None = None
        if isinstance(res, (str, Path)):
            src = Path(res)
            if src.exists():
                raw_path = (out_dir / "raw_joined.parquet")
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(src, raw_path)
                except Exception:
                    raw_path = src
                state["n_queries_total"] = _parquet_rowcount(src)
            else:
                raise FileNotFoundError(f"Extractor returned path that doesn't exist: {src}")

        elif isinstance(res, pd.DataFrame):
            state["n_queries_total"] = int(_count(res))
            raw_path = _safe_write(res, out_dir / "raw_joined.parquet")

        else:
            raise TypeError(f"Unexpected extract_from_snowflake return type: {type(res)}")

        if raw_path and raw_path.exists():
            _mirror(raw_path, Path(state["output_dir"]))
            state["raw_path"] = str(raw_path)
        else:
            raise FileNotFoundError("Extractor did not return a valid path or DataFrame")

        logger.info("Extraction done. rows=%s", state.get("n_queries_total"))
    except Exception as e:
        state.setdefault("errors", []).append(f"Extraction failed: {e}")
        logger.exception("Extraction failed")
    return state


def embed_node(state: PipelineState) -> Dict[str, Any]:
    """
    Hard stop: if output/query_embeddings.parquet exists, reuse it and DO NOT regenerate.
    Only generate if it does not exist (or when --force-rebuild-embeddings is set).
    """
    from types import SimpleNamespace

    args = state.get("args", {}) or {}
    force = bool(args.get("force_rebuild_embeddings", False))

    # Canonical embeddings location (shared across runs)
    out_dir = Path(state.get("output_dir") or "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "query_embeddings.parquet"

    try:
        if emb_path.exists() and not force:
            logger.info("Reusing existing embeddings at %s (no regeneration).", emb_path)
            state["embedding_path"] = str(emb_path)
            return state

        if force:
            logger.info("--force-rebuild-embeddings provided: regenerating embeddings.")
        else:
            logger.info("Embeddings not found at %s: generating.", emb_path)

        # Generate embeddings only when needed
        conn = get_snowflake_connection()
        try:
            ns = SimpleNamespace(**args)
            new_path = generate_embeddings(out_dir, conn, args=ns)
        finally:
            try:
                if hasattr(conn, "close"):
                    conn.close()
            except Exception:
                pass

        if not new_path:
            raise RuntimeError("Embeddings generation returned no path.")
        new_path = Path(new_path)
        if not new_path.exists():
            raise FileNotFoundError(f"Embeddings file not written: {new_path}")

        # Ensure canonical name is output/query_embeddings.parquet
        if new_path.resolve() != emb_path.resolve():
            try:
                shutil.copy2(new_path, emb_path)
            except Exception:
                emb_path = new_path  # fall back to the generated path

        state["embedding_path"] = str(emb_path)
        logger.info("Embeddings ready at %s", emb_path)
    except Exception as e:
        state.setdefault("errors", []).append(f"Embedding failed: {e}")
        logger.exception("Embedding failed")
    return state


def cluster_node(state: PipelineState) -> Dict[str, Any]:
    """
    Run clustering on embeddings.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"
    
    logger.info(f"Starting cluster_node with state keys: {list(state.keys())}")

    try:
        emb_path = Path(state.get("embedding_path")) if state.get("embedding_path") else None
        if not (emb_path and emb_path.exists()):
            raise FileNotFoundError("embedding_path missing for clustering stage")

        clusters_df, optimal_k = run_clustering_pipeline(
            embeddings_path=emb_path,
            force_k=args.get("force_clusters"),
            seed=int(args.get("seed", 42)),
            save_plots_dir=str(run_dir / "plots") if not args.get("skip_diagnostics", False) else None,
        )
        
        logger.info(f"Clustering complete. optimal_k={optimal_k}, clusters_df shape={clusters_df.shape if clusters_df is not None else None}")
        
        # Handle case where optimal_k is None
        if optimal_k is None:
            # Try to estimate k from the data or set a default value
            if clusters_df is not None and "cluster_id" in clusters_df.columns:
                unique_clusters = clusters_df["cluster_id"].unique()
                if len(unique_clusters) > 0:
                    optimal_k = len(unique_clusters)
                    logger.info(f"Set optimal_k to cluster count: {optimal_k}")
                else:
                    optimal_k = 10  # Default value
                    logger.info("Set default optimal_k=10")
            else:
                optimal_k = 10  # Default value
                logger.info("Set default optimal_k=10")

        # Explicitly check for None vs. zero for n_clusters
        if clusters_df is not None and "cluster_id" in clusters_df.columns:
            unique_clusters = clusters_df["cluster_id"].unique()
            n_clusters = len(unique_clusters)
            state["n_clusters"] = n_clusters if n_clusters > 0 else 0
            logger.info(f"Set n_clusters={n_clusters} from {len(unique_clusters)} unique clusters")
        else:
            state["n_clusters"] = 0
            logger.warning("No clusters found in DataFrame")

        state["optimal_k"] = int(optimal_k) if optimal_k is not None else 10
        logger.info(f"Final optimal_k value: {state['optimal_k']}")

        # Log sample of clusters DataFrame
        if clusters_df is not None and len(clusters_df) > 0:
            logger.info(f"Clusters DataFrame columns: {list(clusters_df.columns)}")
            
            # Check for query columns
            query_cols = [c for c in clusters_df.columns if 'query' in c.lower()]
            logger.info(f"Query columns found: {query_cols}")
            
            if query_cols and len(clusters_df) > 0:
                col = query_cols[0]
                logger.info(f"Sample from {col}: {clusters_df[col].dropna().head(3).tolist()}")
        
        cluster_path = _safe_write(clusters_df, out_dir / "clusters.parquet")
        _mirror(cluster_path, Path(state["output_dir"]))
        state["cluster_path"] = str(cluster_path) if cluster_path else None

        logger.info(f"Clustering saved. state keys now: {list(state.keys())}")
    except Exception as e:
        state.setdefault("errors", []).append(f"Clustering failed: {e}")
        logger.exception("Clustering failed")
    
    return state


def performance_node(state: PipelineState) -> Dict[str, Any]:
    """
    Compute performance vs. baselines + flags with stat-sig & low-volume rules.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"

    try:
        raw_path = Path(state.get("raw_path")) if state.get("raw_path") else None
        cluster_path = Path(state.get("cluster_path")) if state.get("cluster_path") else None

        if not (raw_path and raw_path.exists()):
            raise FileNotFoundError("performance_node: raw_path missing; extraction failed upstream")
        if not (cluster_path and cluster_path.exists()):
            logger.warning("performance_node: cluster_path missing; skipping performance")
            return state

        perf_df, flags_df, summary_df = run_performance_analysis(
            raw_path=raw_path,
            clusters_path=cluster_path,
            hist_days=int(args.get("hist_days", 90)),
            brand_weight=float(args.get("brand_weight", 0.5)),
            alpha=float(args.get("alpha", 0.05)),
            test_type=str(args.get("test_type", "prop")),
            min_impr=int(args.get("min_impr", 200)),
            min_clicks=int(args.get("min_clicks", 20)),
            min_conv=int(args.get("min_conv", 5)),
            exclude_branded=bool(args.get("exclude_branded", False)),
        )

        # KPI counters
        state["n_queries_filtered_low_volume"] = int(flags_df["low_volume"].sum()) if "low_volume" in flags_df.columns else None
        state["n_clusters_above_threshold"] = int((summary_df["is_above_avg"] == True).sum()) if "is_above_avg" in summary_df.columns else None

        perf_path = _safe_write(perf_df, out_dir / "performance.parquet")
        flags_path = _safe_write(flags_df, out_dir / "performance_flags.csv")
        summary_path = _safe_write(summary_df, out_dir / "cluster_performance_summary.parquet")

        _mirror(perf_path, Path(state["output_dir"]))
        _mirror(flags_path, Path(state["output_dir"]))
        _mirror(summary_path, Path(state["output_dir"]))

        state["perf_summary_path"] = str(summary_path) if summary_path else None

        logger.info(
            "Performance done. perf_rows=%s, clusters_above=%s",
            _count(perf_df), state.get("n_clusters_above_threshold")
        )
    except Exception as e:
        state.setdefault("errors", []).append(f"Performance analysis failed: {e}")
        logger.exception("Performance analysis failed")
    return state


def ad_generation_node(state: PipelineState) -> Dict[str, Any]:
    """
    Generate ads for top clusters using CTR/ROAS tiers and filters.
    Robust to missing/renamed performance columns.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"

    try:
        cluster_summary_path = Path(state.get("perf_summary_path")) if state.get("perf_summary_path") else None
        clusters_path = Path(state.get("cluster_path")) if state.get("cluster_path") else None

        if not (cluster_summary_path and cluster_summary_path.exists()):
            raise FileNotFoundError("perf_summary_path missing for ad generation")
        if not (clusters_path and clusters_path.exists()):
            raise FileNotFoundError("cluster_path missing for ad generation")

        # --- Load inputs ---
        clusters_df = _read_df_any(clusters_path)
        summary_df  = _read_df_any(cluster_summary_path)

        logger.info("AdGen: clusters_df columns: %s", list(clusters_df.columns) if clusters_df is not None else None)
        logger.info("AdGen: summary_df columns: %s", list(summary_df.columns) if summary_df is not None else None)

        # Helper: find first present column from candidates
        def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
            if df is None:
                return None
            for c in candidates:
                if c in df.columns:
                    return c
            lower_map = {c.lower(): c for c in (df.columns if df is not None else [])}
            for c in candidates:
                if c.lower() in lower_map:
                    return lower_map[c.lower()]
            return None

        # Normalize perf columns: choose best-guess names and rename to canonical
        ctr_col  = _pick_col(summary_df, ["ctr", "ctr_rate", "ctr_pct", "click_through_rate"])
        roas_col = _pick_col(summary_df, ["roas", "avg_roas", "roas_value", "return_on_ad_spend"])
        ctr_sig_col  = _pick_col(summary_df, ["ctr_sig", "ctr_significant", "ctr_signif"])
        roas_above_col = _pick_col(summary_df, ["roas_above", "roas_sig", "roas_significant", "roas_is_above"])

        # Required keys to join back to ads
        brand_col   = _pick_col(summary_df, ["brand_code", "brand", "brand_id"])
        cluster_col = _pick_col(summary_df, ["cluster_id", "cluster"])
        source_col  = _pick_col(summary_df, ["source", "traffic_source"])

        if summary_df is None or summary_df.empty:
            logger.warning("AdGen: performance summary is empty; proceeding without perf merge.")
        else:
            logger.info(
                "AdGen: using columns => brand=%s, cluster=%s, source=%s, ctr=%s, roas=%s, ctr_sig=%s, roas_above=%s",
                brand_col, cluster_col, source_col, ctr_col, roas_col, ctr_sig_col, roas_above_col
            )

        # --- Generate ads from clusters/summary ---
        ads_df, rejected_df = generate_ads_for_clusters(
            cluster_summary_path=cluster_summary_path,
            clusters_path=clusters_path,
            top_n=int(args.get("cluster_top_n", args.get("top_k_clusters", 50))),
            max_queries_per_cluster=int(args.get("max_queries_per_cluster", 100)),
            exclude_branded=bool(args.get("exclude_branded", False)),
            brands=args.get("brands"),
            sources=args.get("sources"),
        )

        # Early counters
        state["n_ads_generated"] = _count(ads_df)
        state["n_ads_rejected"] = _count(rejected_df)

        if ads_df is not None and not ads_df.empty:
            # Collapse 'headlines' list -> single comma-separated string
            if "headlines" in ads_df.columns and len(ads_df) > 0 and isinstance(ads_df.iloc[0]["headlines"], (list, tuple)):
                ads_df["headlines"] = ads_df["headlines"].apply(
                    lambda v: ", ".join([str(x).strip() for x in (v or []) if pd.notna(x) and str(x).strip()])
                )

            # Or collapse headline_# columns -> 'headlines'
            headline_cols = [c for c in ads_df.columns if c.lower().startswith("headline_")]
            if headline_cols:
                ads_df["headlines"] = ads_df.apply(
                    lambda row: ", ".join([
                        str(row[c]).strip()
                        for c in sorted(headline_cols, key=lambda x: int("".join([ch for ch in x if ch.isdigit()]) or "999"))
                        if c in ads_df.columns and pd.notna(row[c]) and str(row[c]).strip()
                    ]),
                    axis=1
                )
                ads_df.drop(columns=headline_cols, inplace=True, errors="ignore")

            # Standardize description column: keep only 'descriptions_full'
            # 1) If 'descriptions_full' missing but 'description_full' exists, rename it
            if "descriptions_full" not in ads_df.columns and "description_full" in ads_df.columns:
                ads_df.rename(columns={"description_full": "descriptions_full"}, inplace=True)
            # 2) If neither full column exists but 'description' does, preserve it as 'descriptions_full'
            if "descriptions_full" not in ads_df.columns and "description" in ads_df.columns:
                ads_df["descriptions_full"] = ads_df["description"]
            # 3) Drop the short 'description' column
            if "description" in ads_df.columns:
                ads_df.drop(columns=["description"], inplace=True, errors="ignore")

            # Add sample queries by cluster (best effort)
            try:
                if clusters_df is not None and "cluster_id" in ads_df.columns:
                    qcol = _pick_col(clusters_df, ["normalized_query", "query", "search_query", "search_term", "keyword", "query_text", "q"])
                    if qcol:
                        sample_map = (
                            clusters_df.groupby("cluster_id")[qcol]
                            .apply(lambda s: ", ".join(s.dropna().astype(str).head(5)))
                            .to_dict()
                        )
                        ads_df["sample_queries"] = ads_df["cluster_id"].map(sample_map).fillna("")
            except Exception as e:
                logger.warning("AdGen: failed to add sample queries: %s", e)

            # Merge performance into ads (if available)
            if summary_df is not None and not summary_df.empty and brand_col and cluster_col:
                perf_cols = [c for c in [cluster_col, brand_col, source_col, ctr_col, roas_col, ctr_sig_col, roas_above_col] if c]
                perf_ads = summary_df.loc[:, perf_cols].drop_duplicates()

                # Filter to Ads source if present
                if source_col and source_col in perf_ads.columns:
                    with pd.option_context("mode.chained_assignment", None):
                        perf_ads[source_col] = perf_ads[source_col].astype(str).str.lower()
                    perf_ads = perf_ads.loc[perf_ads[source_col] == "ads"]

                # Rename to canonical names
                rename_map = {}
                if cluster_col:     rename_map[cluster_col] = "cluster_id"
                if brand_col:       rename_map[brand_col] = "brand_code"
                if ctr_col:         rename_map[ctr_col] = "ctr"
                if roas_col:        rename_map[roas_col] = "roas"
                if ctr_sig_col:     rename_map[ctr_sig_col] = "ctr_sig"
                if roas_above_col:  rename_map[roas_above_col] = "roas_above"
                perf_ads = perf_ads.rename(columns=rename_map)

                # Normalize keys for merge
                if "brand_code" in ads_df.columns:
                    ads_df["brand_code"] = ads_df["brand_code"].astype(str).str.lower()
                if "brand_code" in perf_ads.columns:
                    perf_ads["brand_code"] = perf_ads["brand_code"].astype(str).str.lower()

                join_keys = [k for k in ["cluster_id", "brand_code"] if k in ads_df.columns and k in perf_ads.columns]
                if join_keys:
                    ads_df = ads_df.merge(
                        perf_ads,
                        on=join_keys,
                        how="left",
                        suffixes=("", "_perf")  # "" for original and "_perf" for duplicates
                    )

                    # Drop accidental *_x / *_y columns if any
                    to_drop = [c for c in ads_df.columns if c.endswith("_x") or c.endswith("_y")]
                    if to_drop:
                        ads_df.drop(columns=to_drop, inplace=True, errors="ignore")

                    # Optional normalization (to be dropped later anyway)
                    for c in ("ctr", "roas"):
                        if c in ads_df.columns:
                            ads_df[c] = pd.to_numeric(ads_df[c], errors="coerce")

                    if "ctr_sig" in ads_df.columns and "ctr_flag" not in ads_df.columns:
                        ads_df["ctr_flag"] = np.where(ads_df["ctr_sig"] == True, "above_avg",
                                              np.where(ads_df["ctr_sig"] == False, "not_sig", "unknown"))
                    if "roas_above" in ads_df.columns and "roas_flag" not in ads_df.columns:
                        ads_df["roas_flag"] = np.where(ads_df["roas_above"] == True, "above_avg",
                                               np.where(ads_df["roas_above"] == False, "below_avg", "unknown"))
                else:
                    logger.warning("AdGen: cannot merge perf — join keys not found in both dataframes.")

            # --- Final column cleanup before saving (applies to BOTH Parquet and CSV) ---
            cols_to_drop = ["path1", "path2", "final_url", "ctr", "roas", "ctr_flag", "roas_flag"]
            ads_df = ads_df.drop(columns=[c for c in cols_to_drop if c in ads_df.columns], errors="ignore")

        # --- Save outputs (parquet + csv) ---
        ads_parquet_path = None
        ads_csv_path = None

        if ads_df is not None and not ads_df.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Parquet (already standardized/stripped)
            ads_parquet_path = _safe_write(ads_df, out_dir / "llm_ad_recommendations.parquet")

            # CSV (already standardized/stripped)
            ads_csv_path = out_dir / "llm_ad_recommendations.csv"
            ads_df.to_csv(ads_csv_path, index=False, quoting=csv.QUOTE_ALL)

            # Timestamped CSV copy (optional)
            ts_csv_path = out_dir / f"llm_ad_recommendations_{timestamp}.csv"
            ads_df.to_csv(ts_csv_path, index=False, quoting=csv.QUOTE_ALL)

            _mirror(ads_parquet_path, Path(state["output_dir"]))
            _mirror(ads_csv_path, Path(state["output_dir"]))

        # Rejections file
        rej_path = _safe_write(rejected_df, out_dir / "llm_ad_rejections.csv")
        _mirror(rej_path, Path(state["output_dir"]))

        state["ads_path"] = str(ads_parquet_path) if ads_parquet_path else None
        state["ads_csv_path"] = str(ads_csv_path) if ads_csv_path else None

        logger.info("Ad gen done. generated=%s, rejected=%s", state["n_ads_generated"], state["n_ads_rejected"])
        if state.get("ads_csv_path"):
            logger.info("Ad recommendations saved as CSV: %s", state["ads_csv_path"])
    except Exception as e:
        state.setdefault("errors", []).append(f"Ad generation failed: {e}")
        logger.exception("Ad generation failed")
    return state


def create_sample_cluster_summary(clusters_path, perf_summary_path, ads_path):
    """Create a DataFrame summarizing clusters with performance metrics and sample queries"""
    clusters_df = _read_df_any(clusters_path)
    perf_df = _read_df_any(perf_summary_path)
    ads_df = _read_df_any(ads_path)
    
    logger.info(f"Sample cluster summary - loaded DFs: clusters={clusters_df is not None}, perf={perf_df is not None}")

    if clusters_df is None or perf_df is None or perf_df.empty:
        return pd.DataFrame()

    # Choose a query column and build samples per cluster (FIXED: always populate when a column is found)
    candidate_cols = ["normalized_query", "query", "search_query", "search_term", "keyword", "query_text", "q"]
    query_col = next((c for c in candidate_cols if c in (clusters_df.columns if clusters_df is not None else [])), None)
    if query_col is None:
        query_col = next((c for c in (clusters_df.columns if clusters_df is not None else []) if 'query' in c.lower()), None)

    if clusters_df is not None:
        # Log the columns and sample data
        logger.info(f"Clusters DataFrame columns: {list(clusters_df.columns)}")
        if len(clusters_df) > 0:
            logger.info(f"Sample row from clusters: {clusters_df.iloc[0].to_dict()}")
        
        # Look specifically for query-related columns with detailed logging
        query_cols = [c for c in clusters_df.columns if 'query' in c.lower()]
        logger.info(f"Potential query columns: {query_cols}")
        
        if query_cols:
            # Check if the first column has actual data
            first_col = query_cols[0]
            sample = clusters_df[first_col].dropna().head(5).tolist()
            logger.info(f"Sample values from {first_col}: {sample}")

    sample_queries: dict[int, str] = {}
    # In create_sample_cluster_summary function
    if clusters_df is not None and query_col:
        logger.info(f"Building sample queries using column '{query_col}'")
        for cluster_id, group in clusters_df.groupby('cluster_id'):
            samples = group[query_col].dropna().astype(str).head(3).tolist()
            sample_text = ", ".join(samples) if samples else ""
            sample_queries[cluster_id] = sample_text
            if samples:
                logger.debug(f"Cluster {cluster_id}: {len(samples)} sample queries found")
            else:
                logger.warning(f"Cluster {cluster_id}: No sample queries found")

    # Enhanced column detection - look for any column with 'query' in the name
    if query_col is None:
        query_col = next((c for c in clusters_df.columns if 'query' in c.lower()), None)

    # Add logging to debug the selection
    if query_col:
        logger.info(f"Using column '{query_col}' for sample queries")
    else:
        logger.warning(f"No query column found. Available columns: {list(clusters_df.columns)}")

    # Build summary rows
    rows = []
    for cluster_id, group in perf_df.groupby('cluster_id'):
        ctr = group['ctr'].mean() * 100 if 'ctr' in group.columns else None  # percentage
        roas = group['roas'].mean() if 'roas' in group.columns else None
        brand = group['brand_code'].iloc[0] if 'brand_code' in group.columns and len(group) else None
        ad_count = 0
        if ads_df is not None and 'cluster_id' in ads_df.columns:
            ad_count = int((ads_df['cluster_id'] == cluster_id).sum())
        sample_query = sample_queries.get(cluster_id, "")

        rows.append({
            'cluster_id': cluster_id,
            'brand': brand,
            'ctr': ctr,
            'roas': roas,
            'ad_count': f"{ad_count} ads",
            'sample_query': sample_query
        })

    df = pd.DataFrame(rows)
    if not df.empty and 'ctr' in df.columns:
        df = df.sort_values(by='ctr', ascending=False).reset_index(drop=True)
    return df


def reporting_node(state: PipelineState) -> Dict[str, Any]:
    """
    Build weekly HTML report; optionally add diagnostics images.
    Feeds:
      - cluster_data: dict[int, {...}] from create_cluster_summary_data(...) so sample queries appear
      - report_data.metrics: carries optimal_k, clustering_applied, AVG metrics, links, etc.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    reports_dir = Path(state["reports_dir"])

    try:
        clusters_path = Path(state.get("cluster_path")) if state.get("cluster_path") else None
        perf_summary_path = Path(state.get("perf_summary_path")) if state.get("perf_summary_path") else None
        ads_path = Path(state.get("ads_path")) if state.get("ads_path") else None

        # Prefer enriched perf if present
        enriched_perf_path = Path(run_dir) / "output" / "cluster_performance_enriched.parquet"
        if enriched_perf_path.exists():
            perf_summary_path = enriched_perf_path
            logger.info(f"Using enriched performance data: {enriched_perf_path}")

        if not (perf_summary_path and perf_summary_path.exists()):
            logger.warning("reporting_node: perf_summary_path missing; skipping report")
            return state

        # Load DFs
        perf_df = _ensure_df(_read_df_any(perf_summary_path))
        ads_df  = _ensure_df(_read_df_any(ads_path))
        clu_df  = _ensure_df(_read_df_any(clusters_path))

        # === Build cluster_data dict so "Top Performing Clusters" gets sample queries ===
        cluster_data_dict = create_cluster_summary_data(clu_df, perf_df)

        # === Build metrics for the HTML header ===
        def _num_unique(df, col):
            try:
                return int(df[col].nunique()) if col in df.columns and not df.empty else 0
            except Exception:
                return 0

        def _mean(df, col):
            try:
                return float(pd.to_numeric(df[col], errors="coerce").mean()) if col in df.columns and not df.empty else None
            except Exception:
                return None

        metrics = {
            "total_ads": len(ads_df),
            "unique_clusters": _num_unique(perf_df, "cluster_id") or int(state.get("n_clusters") or 0),
            "avg_ctr": _mean(perf_df, "ctr"),
            "avg_roas": _mean(perf_df, "roas"),
            "optimal_clusters": state.get("optimal_k"),
            "clustering_applied": (int(state.get("n_clusters") or 0) > 0),
            "data_source": "Snowflake: CORE.SANDBOX.JOINED_GSC_ADS",
            "data_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "csv_link": "../output/llm_ad_recommendations.csv",
            "enriched_link": None,
        }
        report_data = {"metrics": metrics}

        # === Call your reporting module directly (no flexible wrapper needed) ===
        report_html_path = generate_report(
            reports_dir=Path(run_dir) / "reports",
            plots_dir=Path(run_dir) / "plots",
            report_data=report_data,
            performance_df=perf_df,
            ads_df=ads_df,
            cluster_data=cluster_data_dict,
            vector_store=None,
            args=args,
        )

        # Mirror "latest" into top-level reports dir for convenience
        final_html = _mirror(Path(report_html_path), reports_dir)
        state["report_path"] = str(final_html) if final_html else str(report_html_path)
        logger.info("Report ready: %s", state["report_path"])

    except Exception as e:
        state.setdefault("errors", []).append(f"Reporting failed: {e}")
        logger.exception("Reporting failed")
    return state
