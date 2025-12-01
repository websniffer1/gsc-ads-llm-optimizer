# src/pipeline_nodes.py
from __future__ import annotations
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import shutil
import pandas as pd
import numpy as np
import csv
import os
import re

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
from src.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# -----------------------------
# S3 config helpers
# -----------------------------

def _cfg_get_s3(cfg: dict | None) -> dict:
    try:
        if not isinstance(cfg, dict):
            return {}
        return cfg.get("s3", {}) or {}
    except Exception:
        return {}

def _s3_storage_options_from_cfg(cfg: dict | None) -> dict:
    """
    Build fsspec/pandas storage_options for S3 paths from config.
    Supports either explicit key/secret, session token, or bare (env/IAM).
    """
    s3 = _cfg_get_s3(cfg)
    opts: dict[str, Any] = {}
    key     = s3.get("aws_access_key_id") or os.getenv("AWS_ACCESS_KEY_ID")
    secret  = s3.get("aws_secret_access_key") or os.getenv("AWS_SECRET_ACCESS_KEY")
    token   = s3.get("aws_session_token") or os.getenv("AWS_SESSION_TOKEN")
    region  = s3.get("region") or os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION")

    # For s3fs, common keys are 'key', 'secret', 'token', 'client_kwargs'
    if key and secret:
        opts["key"] = key
        opts["secret"] = secret
        if token:
            opts["token"] = token

    # region is best expressed via client_kwargs
    if region:
        opts.setdefault("client_kwargs", {})["region_name"] = region

    # Optional: profile support (lets s3fs pick up credentials from a named profile)
    profile = s3.get("profile") or os.getenv("AWS_PROFILE")
    if profile and not (key and secret):
        # s3fs will honor AWS_PROFILE from env; set it if provided
        os.environ.setdefault("AWS_PROFILE", profile)

    return opts

def _bootstrap_s3_env(cfg: dict | None) -> None:
    """
    Best-effort environment bootstrap so boto/s3fs have creds if not already set.
    We DO NOT override existing env vars.
    """
    s3 = _cfg_get_s3(cfg)
    if not s3:
        return

    # Only set if missing
    if s3.get("aws_access_key_id") and not os.getenv("AWS_ACCESS_KEY_ID"):
        os.environ["AWS_ACCESS_KEY_ID"] = str(s3.get("aws_access_key_id"))
    if s3.get("aws_secret_access_key") and not os.getenv("AWS_SECRET_ACCESS_KEY"):
        os.environ["AWS_SECRET_ACCESS_KEY"] = str(s3.get("aws_secret_access_key"))
    if s3.get("aws_session_token") and not os.getenv("AWS_SESSION_TOKEN"):
        os.environ["AWS_SESSION_TOKEN"] = str(s3.get("aws_session_token"))
    if s3.get("region"):
        os.environ.setdefault("AWS_DEFAULT_REGION", str(s3.get("region")))
        os.environ.setdefault("AWS_REGION", str(s3.get("region")))
    if s3.get("profile"):
        os.environ.setdefault("AWS_PROFILE", str(s3.get("profile")))

# -----------------------------
# Storage helpers (S3 + local)
# -----------------------------
def _s3_exists(uri: str, *, storage_options: dict | None = None) -> bool:
    """Return True if an s3:// object exists."""
    try:
        import fsspec
        from urllib.parse import urlparse
        storage_options = storage_options or {}
        uri = _normalize_s3_uri(uri)
        u = urlparse(uri)
        if not (u.scheme and u.netloc):
            return False
        fs = fsspec.filesystem("s3", **storage_options)
        path = (u.netloc + u.path).lstrip("/")
        return fs.exists(path)
    except Exception:
        return False

def _is_s3_uri(p: Optional[str]) -> bool:
    try:
        return bool(p) and str(p).lower().startswith(("s3://", "s3a://"))
    except Exception:
        return False

def _normalize_s3_uri(uri: str) -> str:
    """
    Fix Windows-style backslashes and odd 's3:' prefixes.
    """
    if not uri:
        return uri
    s = str(uri).replace("\\", "/")
    s = re.sub(r"^s3:/*", "s3://", s, flags=re.IGNORECASE)
    return s

def _ensure_parent_dir(path: Path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

def _write_df_local(df: Optional[pd.DataFrame], path: Path) -> Optional[Path]:
    if df is None or df.empty:
        return None
    try:
        _ensure_parent_dir(path)
        if path.suffix.lower() == ".parquet":
            df.to_parquet(path, index=False)
        elif path.suffix.lower() == ".csv":
            # Use standard CSV write without QUOTE_ALL to preserve numeric types
            df.to_csv(path, index=False)
        else:
            # default parquet
            path = path.with_suffix(".parquet")
            df.to_parquet(path, index=False)
        return path
    except Exception as e:
        logger.warning("Local write failed for %s: %s", path, e)
        return None

def _write_df_s3(df: Optional[pd.DataFrame], uri: Optional[str], *, storage_options: dict | None = None) -> Optional[str]:
    if df is None or df.empty or not uri:
        return None
    try:
        storage_options = storage_options or {}
        uri = _normalize_s3_uri(uri)
        if uri.lower().endswith(".parquet"):
            df.to_parquet(uri, index=False, storage_options=storage_options)
        elif uri.lower().endswith(".csv"):
            df.to_csv(uri, index=False, storage_options=storage_options)  # Remove quoting parameter
        else:
            parquet_uri = uri + ".parquet" if not uri.lower().endswith(".parquet") else uri
            df.to_parquet(parquet_uri, index=False, storage_options=storage_options)
            uri = parquet_uri
        logger.info("Wrote S3 artifact: %s", uri)
        return uri
    except Exception as e:
        logger.warning("S3 write failed for %s: %s", uri, e)
        return None

def _write_both(
    df: Optional[pd.DataFrame],
    local_path: Optional[Path],
    s3_uri: Optional[str],
    no_local_output: bool,
    *,
    storage_options: dict | None = None,
) -> Tuple[Optional[Path], Optional[str]]:
    """Write df to S3 (if configured) and/or local depending on no_local_output."""
    s3_written = _write_df_s3(df, s3_uri, storage_options=storage_options) if s3_uri else None
    local_written = None if no_local_output else (_write_df_local(df, local_path) if local_path else None)
    return local_written, s3_written

def _mirror_file_to_s3(local_path: Optional[Path], s3_uri: Optional[str], *, storage_options: dict | None = None) -> Optional[str]:
    if not local_path or not local_path.exists() or not s3_uri:
        return None
    try:
        import fsspec
        storage_options = storage_options or {}
        s3_uri = _normalize_s3_uri(s3_uri)
        with open(local_path, "rb") as src, fsspec.open(s3_uri, "wb", **storage_options) as dst:
            dst.write(src.read())
        logger.info("Mirrored %s -> %s", local_path, s3_uri)
        return s3_uri
    except Exception as e:
        logger.warning("Mirror to S3 failed (%s -> %s): %s", local_path, s3_uri, e)
        return None

def _s3_base_from_state(state: PipelineState) -> Tuple[Optional[str], bool, dict]:
    """
    Pull S3 base and no_local flag from state/cfg/env.
    Returns (s3_base, no_local_output, storage_options)
    """
    cfg = state.get("cfg") or {}
    s3_cfg = _cfg_get_s3(cfg)

    # Precedence: state override -> env -> cfg (use `or`, not bitwise `|`)
    raw_base = (
        state.get("s3_base_uri")
        or os.getenv("S3_BASE_URI")
        or s3_cfg.get("s3_base")
        or ""
    )

    s3_base = _normalize_s3_uri(raw_base).rstrip("/") if raw_base else None

    no_local = bool(
        state.get("no_local_output")
        or os.getenv("NO_LOCAL_OUTPUT") in ("1", "true", "True")
        or s3_cfg.get("no_local_output") in (True, "1", "true", "True")
    )

    storage_options = _s3_storage_options_from_cfg(cfg)
    return (s3_base, no_local, storage_options)

def _materialize_if_s3(path_in: str | Path | None, local_dest: Path, *, storage_options: dict | None = None) -> Optional[str]:
    """If `path_in` is s3://..., download to `local_dest` and return its str path; else return the original path."""
    if not path_in:
        return None
    p = str(path_in)
    try:
        if _is_s3_uri(p):
            df = pd.read_parquet(p, storage_options=storage_options or {})
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(local_dest, index=False)
            logger.info("Downloaded %s -> %s", p, local_dest)
            return str(local_dest)
        return p
    except Exception as e:
        logger.warning("Failed to materialize %s to %s: %s", p, local_dest, e)
        return None

# -----------------------------
# Generic helpers (IO / utils)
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

def _read_df_any(p: Path | str | None, *, storage_options: dict | None = None, columns: list[str] | None = None) -> pd.DataFrame | None:
    if not p:
        return None
    p_str = str(p)
    try:
        if _is_s3_uri(p_str):
            p_str = p_str.replace("\\", "/")
            if p_str.lower().endswith(".parquet"):
                return pd.read_parquet(p_str, columns=columns, storage_options=storage_options or {})
            return pd.read_csv(p_str, storage_options=storage_options or {})
        else:
            if p_str.lower().endswith(".parquet"):
                return pd.read_parquet(p_str, columns=columns)
            return pd.read_csv(p_str)
    except Exception as e:
        logger.warning("Failed to read %s: %s", p_str, e)
        return None

def _get_run_dir(state) -> Path:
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

def _mirror(src: Path | None, dest_folder: Path, *, skip: bool = False) -> Path | None:
    """Mirror file into a 'latest' folder (top-level). Can skip when no_local_output."""
    if skip:
        return None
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

def _write_email_attachments(ads_df: pd.DataFrame, rejected_df: pd.DataFrame | None, out_dir: Path) -> list[str]:
    """
    Save clean attachment artifacts (CSV + XLSX). Return a list of local file paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    attachments: list[str] = []

    ads_csv  = out_dir / "llm_ad_recommendations.csv"
    ads_xlsx = out_dir / "llm_ad_recommendations.xlsx"
    ads_df.to_csv(ads_csv, index=False)
    attachments.append(str(ads_csv))

    # Optional Excel bundle (ads + rejections if present)
    try:
        with pd.ExcelWriter(ads_xlsx, engine="xlsxwriter") as xw:
            ads_df.to_excel(xw, sheet_name="ads", index=False)
            if rejected_df is not None and not rejected_df.empty:
                rejected_df.to_excel(xw, sheet_name="rejected", index=False)
        attachments.append(str(ads_xlsx))
    except Exception:
        # non-fatal; CSV is enough
        pass

    # Optionally include performance flags if they were written locally in performance_node
    perf_flags = out_dir / "performance_flags.csv"
    if perf_flags.exists():
        attachments.append(str(perf_flags))

    return attachments


# -----------------------------
# Nodes
# -----------------------------

def setup_node(state: PipelineState) -> Dict[str, Any]:
    """
    Create folders, attach config, timestamp, and Snowflake connectivity flags.
    Also initialize S3 credentials/env so downstream fsspec writes succeed.
    """
    args = state.get("args", {})
    run_dir = Path(state.get("run_dir", Path(state["logs_dir"]) / "run_unknown"))

    # Per-run subdirs already created by orchestrator, but enforce anyway
    (run_dir / "output").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    cfg = get_pipeline_config()
    # Promote S3 base from cfg/env into state if not already set
    s3_cfg = (cfg or {}).get("s3", {})
    env_s3 = os.getenv("S3_BASE_URI")
    if not state.get("s3_base_uri"):
        state["s3_base_uri"] = (env_s3 or s3_cfg.get("s3_base") or "").rstrip("/")

    # Optional: mirror no_local_output from cfg/env
    if "no_local_output" not in state:
        nlo_cfg = s3_cfg.get("no_local_output")
        nlo_env = os.getenv("NO_LOCAL_OUTPUT")
        state["no_local_output"] = bool(nlo_cfg in (True, "1", "true", "True") or nlo_env in ("1", "true", "True"))

    state["cfg"] = cfg
    state["week_id"] = datetime.now().strftime("%G-W%V")

    # Bootstrap S3 environment early
    _bootstrap_s3_env(cfg)

    if not args.get("skip_extraction", False):
        try:
            conn = get_snowflake_connection()
            if hasattr(conn, "close"):
                conn.close()
            state["sf_ok"] = True
        except Exception as e:
            state["sf_ok"] = False
            state.setdefault("errors", []).append(f"Snowflake connection failed: {e}")

    # Log storage mode
    s3_base, no_local, storage_options = _s3_base_from_state(state)
    region = (storage_options.get("client_kwargs") or {}).get("region_name")
    if s3_base:
        cred_mode = "env/role" if ("key" not in storage_options and "secret" not in storage_options) else "static keys"
        logger.info(
            "Storage: writing to %s (mirror local: %s) [region=%s, creds=%s]",
            s3_base, not no_local, region, cred_mode
        )
    else:
        logger.info("Storage: no S3 base configured; using local filesystem.")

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
            raw_path = _write_df_local(res, out_dir / "raw_joined.parquet")

        else:
            raise TypeError(f"Unexpected extract_from_snowflake return type: {type(res)}")

        if raw_path and raw_path.exists():
            # Only mirror into top-level 'output' if local output is enabled
            _, no_local, _ = _s3_base_from_state(state)
            _mirror(raw_path, Path(state["output_dir"]), skip=no_local)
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
    Prefer S3 embeddings when available; otherwise reuse local (if present and not forced);
    otherwise (re)generate. Mirrors to S3 if configured.
    """
    from types import SimpleNamespace

    args = state.get("args", {}) or {}
    force = bool(args.get("force_rebuild_embeddings", False))

    # Optional toggles (env overrides are also supported)
    prefer_s3 = bool(
        args.get("prefer_s3_embeddings", True) or
        os.getenv("PREFER_S3_EMBEDDINGS") in ("1", "true", "True")
    )
    require_s3 = bool(
        args.get("require_s3_embeddings", False) or
        os.getenv("REQUIRE_S3_EMBEDDINGS") in ("1", "true", "True")
    )

    # Canonical local embeddings location (shared across runs)
    out_dir = Path(state.get("output_dir") or "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    local_emb_path = out_dir / "query_embeddings.parquet"

    s3_base, _, storage_options = _s3_base_from_state(state)
    s3_emb_uri = f"{s3_base}/output/query_embeddings.parquet" if s3_base else None

    try:
        # 1) Prefer S3 (unless force regenerate)
        if s3_emb_uri and prefer_s3 and not force:
            if _s3_exists(s3_emb_uri, storage_options=storage_options):
                s3_emb_uri = _normalize_s3_uri(s3_emb_uri)
                logger.info("Using embeddings from S3: %s", s3_emb_uri)
                state["embedding_path"] = s3_emb_uri
                return state
            elif require_s3:
                raise FileNotFoundError(
                    f"require_s3_embeddings is set but missing: {s3_emb_uri}"
                )

        # 2) Reuse local if it exists and not forcing a rebuild
        if local_emb_path.exists() and not force:
            logger.info("Reusing existing local embeddings at %s.", local_emb_path)
            state["embedding_path"] = str(local_emb_path)
            return state

        # 3) Generate embeddings (writes to S3 when dest_uri_base is set)
        logger.info("Generating embeddings (force=%s).", force)
        conn = get_snowflake_connection()
        try:
            ns = SimpleNamespace(**args)
            new_path = generate_embeddings(out_dir, conn, args=ns, dest_uri_base=s3_base)
        finally:
            try:
                if hasattr(conn, "close"):
                    conn.close()
            except Exception:
                pass

        if not new_path:
            raise RuntimeError("Embeddings generation returned no path.")

        new_path_str = str(new_path)
        # Decide which path to keep in state
        if _is_s3_uri(new_path_str):
            state["embedding_path"] = _normalize_s3_uri(new_path_str)
        else:
            # ensure canonical name if it was written locally under another name
            if Path(new_path_str).resolve() != local_emb_path.resolve():
                try:
                    shutil.copy2(new_path_str, local_emb_path)
                except Exception:
                    local_emb_path = Path(new_path_str)
            state["embedding_path"] = str(local_emb_path)

        logger.info("Embeddings ready at %s", state["embedding_path"])
    except Exception as e:
        state.setdefault("errors", []).append(f"Embedding failed: {e}")
        logger.exception("Embedding failed")

         # === Build/load vector store (optional) ===
    try:
        # Where we keep the FAISS index + sidecars locally
        vs_dir = Path(state.get("output_dir") or "output") / "vector_store"
        vs_dir.mkdir(parents=True, exist_ok=True)
        vs_index_path = vs_dir / "index"  # will create: index.index, index.meta.json, index.dim.json

        s3_base, no_local, storage_options = _s3_base_from_state(state)
        # We’ll mirror to: {s3_base}/vector_store/*
        s3_vs_base = f"{s3_base}/vector_store" if s3_base else None

        build_flag  = bool(args.get("build_vector_store", False))
        force_flag  = bool(args.get("force_rebuild_vector", False))

        # If we want to build (or rebuild) the vector store, load the embeddings table and build
        if build_flag or force_flag:
            emb_path = state.get("embedding_path")
            df_emb = _read_df_any(emb_path, storage_options=storage_options)
            if df_emb is not None and not df_emb.empty:
                vsm = VectorStoreManager(vs_index_path)
                built = vsm.build(df_emb)  # infers embedding matrix; writes to disk
                if built:
                    state["vector_store_path"] = str(vs_index_path)
                    # Mirror to S3 (index + two sidecars)
                    if s3_vs_base:
                        _mirror_file_to_s3(vs_index_path.with_suffix(".index"), f"{s3_vs_base}/index.index",
                                           storage_options=storage_options)
                        _mirror_file_to_s3(vs_index_path.with_suffix(".meta.json"), f"{s3_vs_base}/index.meta.json",
                                           storage_options=storage_options)
                        _mirror_file_to_s3(vs_index_path.with_suffix(".dim.json"),  f"{s3_vs_base}/index.dim.json",
                                           storage_options=storage_options)
            else:
                logger.warning("Vector store build skipped: embeddings table is empty or unreadable.")
        else:
            # Not building: try to load if it already exists locally (e.g., warmed from a previous run)
            vsm = VectorStoreManager(vs_index_path)
            if vsm.load():
                state["vector_store_path"] = str(vs_index_path)
            else:
                state.setdefault("vector_store_path", None)
    except Exception as e:
        logger.warning("Vector store step skipped due to error: %s", e)
    return state


def cluster_node(state: PipelineState) -> Dict[str, Any]:
    """
    Run clustering on embeddings (supports local or S3 embeddings path).
    Writes cluster assignments to S3 if configured, and optionally local.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"

    logger.info(f"Starting cluster_node with state keys: {list(state.keys())}")

    try:
        emb_path = state.get("embedding_path")
        if not emb_path:
            raise FileNotFoundError("embedding_path missing for clustering stage")

        s3_base, no_local, storage_options = _s3_base_from_state(state)

        clusters_df, optimal_k = run_clustering_pipeline(
            embeddings_path=emb_path,  # accepts s3:// or local path
            force_k=args.get("force_clusters"),
            seed=int(args.get("seed", 42)),
            save_plots_dir=str(run_dir / "plots") if not args.get("skip_diagnostics", False) else None,
            dest_uri_base=s3_base,
        )

        logger.info(
            "Clustering complete. optimal_k=%s, clusters_df shape=%s",
            optimal_k, clusters_df.shape if clusters_df is not None else None
        )

        # If diagnostics didn't return k, infer from labels or default
        if optimal_k is None:
            if clusters_df is not None and "cluster_id" in clusters_df.columns and len(clusters_df["cluster_id"].unique()) > 0:
                optimal_k = int(clusters_df["cluster_id"].nunique())
            else:
                optimal_k = 10

        # KPI counts
        if clusters_df is not None and "cluster_id" in clusters_df.columns:
            n_clusters = int(clusters_df["cluster_id"].nunique())
            state["n_clusters"] = n_clusters if n_clusters > 0 else 0
        else:
            state["n_clusters"] = 0

        state["optimal_k"] = int(optimal_k)

        # Save cluster assignments
        local_assign_path = out_dir / "clusters.parquet"
        s3_assign_uri = f"{s3_base}/output/clusters.parquet" if s3_base else None
        local_written, s3_written = _write_both(clusters_df, local_assign_path, s3_assign_uri, no_local, storage_options=storage_options)

        # Mirror "latest" into top-level output/ only if local is enabled
        _, no_local2, _ = _s3_base_from_state(state)
        _mirror(local_written, Path(state["output_dir"]), skip=no_local2)

        # Choose the path stored in state
        if s3_written:
            state["cluster_path"] = _normalize_s3_uri(s3_written)
        else:
            state["cluster_path"] = str(local_written) if local_written else None

        logger.info("Clustering saved. state keys now: %s", list(state.keys()))
    except Exception as e:
        state.setdefault("errors", []).append(f"Clustering failed: {e}")
        logger.exception("Clustering failed")

    return state


def performance_node(state: PipelineState) -> Dict[str, Any]:
    """
    Compute performance vs. baselines + flags with stat-sig & low-volume rules.
    Persist to S3 if configured and (optionally) local.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"
    s3_base, no_local, storage_options = _s3_base_from_state(state)

    try:
        raw_path = state.get("raw_path")
        cluster_path = state.get("cluster_path")

        if not raw_path:
            raise FileNotFoundError("performance_node: raw_path missing; extraction failed upstream")
        if not cluster_path:
            if s3_base:
                cluster_path = f"{s3_base}/output/clusters.parquet"
                logger.info("performance_node: cluster_path missing; trying default S3: %s", cluster_path)
            else:
                raise FileNotFoundError("performance_node: cluster_path missing and no S3 base to fall back to")

        cluster_local = _materialize_if_s3(cluster_path, out_dir / "clusters.parquet", storage_options=storage_options)
        if not cluster_local or not Path(cluster_local).exists():
            raise FileNotFoundError(f"clusters_path not found: {cluster_path}")

        perf_df, flags_df, summary_df = run_performance_analysis(
            raw_path=raw_path,
            clusters_path=cluster_local,
            hist_days=int(args.get("hist_days", 90)),
            brand_weight=float(args.get("brand_weight", 0.5)),
            alpha=float(args.get("alpha", 0.05)),
            test_type=str(args.get("test_type", "prop")),
            min_impr=int(args.get("min_impr", 200)),
            min_clicks=int(args.get("min_clicks", 20)),
            min_conv=int(args.get("min_conv", 5)),
            exclude_branded=bool(args.get("exclude_branded", False)),
        )

        state["n_queries_filtered_low_volume"] = int(flags_df["low_volume"].sum()) if "low_volume" in flags_df.columns else None
        state["n_clusters_above_threshold"] = int((summary_df["is_above_avg"] == True).sum()) if "is_above_avg" in summary_df.columns else None

        local_perf_path    = out_dir / "performance.parquet"
        local_flags_path   = out_dir / "performance_flags.csv"
        local_summary_path = out_dir / "cluster_performance_summary.parquet"

        s3_perf_uri    = f"{s3_base}/output/performance.parquet" if s3_base else None
        s3_flags_uri   = f"{s3_base}/output/performance_flags.csv" if s3_base else None
        s3_summary_uri = f"{s3_base}/output/cluster_performance_summary.parquet" if s3_base else None

        lp, sp = _write_both(perf_df, local_perf_path, s3_perf_uri, no_local, storage_options=storage_options)
        lf, sf = _write_both(flags_df, local_flags_path, s3_flags_uri, no_local, storage_options=storage_options)
        ls, ss = _write_both(summary_df, local_summary_path, s3_summary_uri, no_local, storage_options=storage_options)

        # expose flags CSV S3 for email attachments later
        state["flags_csv_s3_uri"] = sf

        _, no_local2, _ = _s3_base_from_state(state)
        _mirror(lp, Path(state["output_dir"]), skip=no_local2)
        _mirror(lf, Path(state["output_dir"]), skip=no_local2)
        _mirror(ls, Path(state["output_dir"]), skip=no_local2)

        state["perf_summary_path"] = ss or (str(ls) if ls else None)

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
    Persist to S3 (and optionally local).
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    out_dir = run_dir / "output"
    s3_base, no_local, storage_options = _s3_base_from_state(state)

    # ---- NEW: initialize so later references are safe even if generation fails
    ads_df = pd.DataFrame()
    rejected_df = pd.DataFrame()
    lcsv = None
    scsv = None


    try:
        cluster_summary_path = state.get("perf_summary_path")
        clusters_path = state.get("cluster_path")

        if not cluster_summary_path:
            raise FileNotFoundError("perf_summary_path missing for ad generation")
        if not clusters_path:
            raise FileNotFoundError("cluster_path missing for ad generation")

        # ... (unchanged loading / helper code)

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

        state["n_ads_generated"] = _count(ads_df)
        state["n_ads_rejected"] = _count(rejected_df)

        # ... (unchanged post-processing)

        # --- Save outputs ---
        ads_parquet_local = out_dir / "llm_ad_recommendations.parquet"
        ads_csv_local     = out_dir / "llm_ad_recommendations.csv"
        rej_csv_local     = out_dir / "llm_ad_rejections.csv"

        ads_parquet_s3 = f"{s3_base}/output/llm_ad_recommendations.parquet" if s3_base else None
        ads_csv_s3     = f"{s3_base}/output/llm_ad_recommendations.csv" if s3_base else None
        rej_csv_s3     = f"{s3_base}/output/llm_ad_rejections.csv" if s3_base else None

        # Prepare S3 attachment list (CSV must be attached from S3)
        s3_attachments = []
        if ads_csv_s3:
            s3_attachments.append(ads_csv_s3)
        flags_uri = state.get("flags_csv_s3_uri")
        if flags_uri:
            s3_attachments.append(flags_uri)
        state["email_attachments_s3"] = s3_attachments

        # Only attempt writes if we actually have rows
        if not ads_df.empty:
            lpq, spq = _write_both(ads_df, ads_parquet_local, ads_parquet_s3, no_local,
                                   storage_options=storage_options)

            # Local attachments (optional)
            state["email_attachments"] = _write_email_attachments(ads_df, rejected_df, out_dir)

            if lpq and lpq.exists():
                csv_df = pd.read_parquet(lpq)
                csv_df.to_csv(ads_csv_local, index=False)
                lcsv = ads_csv_local
            else:
                lcsv, scsv = _write_both(ads_df, ads_csv_local, ads_csv_s3, no_local,
                                         storage_options=storage_options)
            _, srej = _write_both(rejected_df, rej_csv_local, rej_csv_s3, no_local,
                                  storage_options=storage_options)

            _, no_local2, _ = _s3_base_from_state(state)
            _mirror(lpq, Path(state["output_dir"]), skip=no_local2)
            _mirror(lcsv, Path(state["output_dir"]), skip=no_local2)

            state["ads_path"] = spq or (str(lpq) if lpq else None)
            state["ads_csv_path"] = scsv or (str(lcsv) if lcsv else None)
        else:
            logger.warning("AdGen: ads_df is empty; skipping artifact writes.")
            state["ads_path"] = None
            state["ads_csv_path"] = None

        logger.info("Ad gen done. generated=%s, rejected=%s",
                    state.get("n_ads_generated"), state.get("n_ads_rejected"))
        if state.get("ads_csv_path"):
            logger.info("Ad recommendations saved: %s", state["ads_csv_path"])

    except Exception as e:
        state.setdefault("errors", []).append(f"Ad generation failed: {e}")
        logger.exception("Ad generation failed")
    
    logger.info("=== AD_GEN: email_attachments = %s", state.get("email_attachments"))
    return state


def reporting_node(state: PipelineState) -> Dict[str, Any]:
    """
    Build weekly HTML report, mirror to S3 if configured, and (crucially)
    ensure llm_ad_recommendations.csv is attached by creating a **local** copy
    and populating state["email_attachments"] (list of local paths).
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    reports_dir = Path(state["reports_dir"])
    s3_base, no_local, storage_options = _s3_base_from_state(state)

    # Initialize attachments list OUTSIDE try block
    existing_attachments = list(state.get("email_attachments", []))
    email_block = dict(state.get("email", {}))
    report_path_value = state.get("report_path")

    try:
        # ---- Resolve inputs ----
        clusters_path = state.get("cluster_path")
        perf_summary_path = state.get("perf_summary_path")
        ads_parquet_or_df_path = state.get("ads_path")
        ads_csv_s3_or_local = state.get("ads_csv_path")
        
        # Prefer enriched perf if present locally
        enriched_perf_path = Path(run_dir) / "output" / "cluster_performance_enriched.parquet"
        if enriched_perf_path.exists():
            perf_summary_path = str(enriched_perf_path)
            logger.info(f"Using enriched performance data: {enriched_perf_path}")

        if not perf_summary_path:
            logger.warning("reporting_node: perf_summary_path missing; skipping report")
            return state

        # ---- Load data (S3 aware) ----
        perf_df = _ensure_df(_read_df_any(perf_summary_path, storage_options=storage_options))
        ads_df  = _ensure_df(_read_df_any(ads_parquet_or_df_path, storage_options=storage_options))
        clu_df  = _ensure_df(_read_df_any(clusters_path, storage_options=storage_options))

        # ---- Local aliases used by report + attachments ----
        alias_dir = Path(run_dir) / "output"
        alias_dir.mkdir(parents=True, exist_ok=True)

        # Performance alias parquet (for Underperformers helper)
        alias_perf = alias_dir / "cluster_performance_summary.parquet"
        try:
            if not perf_df.empty:
                perf_df.to_parquet(alias_perf, index=False)
                logger.info("Reporting: wrote local alias %s (rows=%d)", alias_perf, len(perf_df))
        except Exception as e:
            logger.warning("Reporting: failed to write local alias perf summary: %s", e)

        # Clusters alias parquet (nice to have)
        alias_clusters = alias_dir / "clusters.parquet"
        try:
            if not clu_df.empty:
                clu_df.to_parquet(alias_clusters, index=False)
        except Exception as e:
            logger.warning("Reporting: failed to write local alias clusters parquet: %s", e)

        # ---- Ensure we have a LOCAL llm_ad_recommendations.csv for email attachment ----
        alias_ads_csv = alias_dir / "llm_ad_recommendations.csv"

        def _safe_write_ads_csv_from_df(df: pd.DataFrame, dst: Path) -> bool:
            try:
                if df is not None and not df.empty:
                    df.to_csv(dst, index=False)
                    logger.info("Reporting: wrote local alias %s from DataFrame", dst)
                    return True
                return False
            except Exception as e:
                logger.warning("Reporting: failed to write ads CSV from df: %s", e)
                return False

        def _copy_or_download_csv_to(dst: Path) -> bool:
            """
            Prefer state['ads_csv_path'] if available (S3 or local).
            If S3, read with pandas and write to dst.
            If local file path, copy it.
            Fallback: try s3_base/output/llm_ad_recommendations.csv
            """
            src = ads_csv_s3_or_local
            try:
                if src and _is_s3_uri(str(src)):
                    # read from S3 and write locally
                    df = _read_df_any(src, storage_options=storage_options)
                    if df is not None and not df.empty:
                        df.to_csv(dst, index=False)
                        logger.info("Reporting: materialized %s from S3 %s", dst, src)
                        return True
                elif src and Path(str(src)).exists():
                    # copy local file
                    shutil.copy2(str(src), dst)
                    logger.info("Reporting: copied %s -> %s", src, dst)
                    return True
            except Exception as e:
                logger.warning("Reporting: failed to materialize ads CSV from ads_csv_path=%s: %s", src, e)

            # Last resort: try default S3 location
            try:
                if s3_base:
                    fallback = f"{s3_base}/output/llm_ad_recommendations.csv"
                    if _is_s3_uri(fallback):
                        df = _read_df_any(fallback, storage_options=storage_options)
                        if df is not None and not df.empty:
                            df.to_csv(dst, index=False)
                            logger.info("Reporting: materialized %s from fallback S3 %s", dst, fallback)
                            return True
            except Exception as e:
                logger.warning("Reporting: failed to materialize from fallback S3: %s", e)
            return False

        # Try in order: ads_df → ads_csv_path → fallback S3 default
        if not _safe_write_ads_csv_from_df(ads_df, alias_ads_csv):
            _copy_or_download_csv_to(alias_ads_csv)

        # ---- Build cluster summary for "Top Performing Clusters" ----
        cluster_data_dict = create_cluster_summary_data(clu_df, perf_df)

        # ---- Header metrics ----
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
            "total_ads": len(ads_df) if not ads_df.empty else (
                sum(1 for _ in open(alias_ads_csv, "r", encoding="utf-8")) - 1 if alias_ads_csv.exists() else 0
            ),
            "unique_clusters": _num_unique(perf_df, "cluster_id") or int(state.get("n_clusters") or 0),
            "avg_ctr": _mean(perf_df, "ctr"),
            "avg_roas": _mean(perf_df, "roas"),
            "optimal_clusters": state.get("optimal_k"),
            "clustering_applied": (int(state.get("n_clusters") or 0) > 0),
            "data_source": "Snowflake: CORE.SANDBOX.JOINED_GSC_ADS",
            "data_updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "enriched_link": None,
        }
        
        report_data = {
            "metrics": metrics,
            "email": {"show_download_buttons": False}
        }

        # ---- Optional vector store ----
        vstore = None
        try:
            vs_path = state.get("vector_store_path")
            if vs_path:
                _vsm = VectorStoreManager(Path(vs_path))
                if _vsm.load():
                    vstore = _vsm
        except Exception:
            vstore = None

        # ---- Generate HTML report ----
        report_html_path = generate_report(
            reports_dir=Path(run_dir) / "reports",
            plots_dir=Path(run_dir) / "plots",
            report_data=report_data,
            performance_df=perf_df,
            ads_df=ads_df,
            cluster_data=cluster_data_dict,
            vector_store=vstore,
            args=args,
        )

        # Underperformers CSV is created by generate_report
        underperf_csv = alias_dir / "underperforming_clusters.csv"

        # ---- Build email attachments (LOCAL paths only) ----
        new_attachments: list[str] = []
        
        def _add_if_exists(p: Path):
            try:
                if p.exists() and p.is_file() and p.stat().st_size > 0:
                    new_attachments.append(str(p))
                    logger.info("Adding attachment: %s (size=%d)", p, p.stat().st_size)
                else:
                    logger.info("Attachment skipped (missing/empty): %s", p)
            except Exception as e:
                logger.info("Attachment skipped (error): %s - %s", p, e)

        _add_if_exists(alias_ads_csv)
        _add_if_exists(underperf_csv)
        _add_if_exists(Path(report_html_path))

        # Merge with existing attachments (deduplicate by filename)
        seen_names = {Path(p).name for p in existing_attachments}
        for att in new_attachments:
            if Path(att).name not in seen_names:
                existing_attachments.append(att)
                seen_names.add(Path(att).name)

        logger.info("Email attachments (merged): %s", existing_attachments)

        # Build email block
        email_block["attachments"] = [
            {
                "filename": Path(p).name,
                "path": p,
                "content_type": "text/csv" if p.endswith(".csv") else "text/html"
            }
            for p in existing_attachments
        ]

        # ---- Mirror latest into top-level 'reports' (local only) ----
        final_html = _mirror(Path(report_html_path), reports_dir, skip=no_local)
        report_path_value = str(final_html) if final_html else str(report_html_path)
        logger.info("Report ready: %s", report_path_value)

        # ---- Mirror HTML to S3 (nice to have) ----
        if s3_base and report_path_value:
            s3_report_uri = f"{s3_base}/reports/{Path(report_path_value).name}"
            _mirror_file_to_s3(
                Path(report_path_value),
                s3_report_uri,
                storage_options=_s3_storage_options_from_cfg(state.get("cfg")),
            )
            logger.info("Report mirrored to S3: %s", s3_report_uri)

    except Exception as e:
        state.setdefault("errors", []).append(f"Reporting failed: {e}")
        logger.exception("Reporting failed")
        # Even on error, return the attachments we collected so far
    
    # ALWAYS log and return attachments (even if exception occurred)
    logger.info("=== REPORTING: Final email_attachments = %s", existing_attachments)
    
    # Return updated state - LangGraph merges this with existing state
    return {
        "email_attachments": existing_attachments,
        "email": email_block,
        "report_path": report_path_value,
        "errors": state.get("errors", []),
    }
