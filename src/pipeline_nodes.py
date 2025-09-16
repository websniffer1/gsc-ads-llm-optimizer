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
            df.to_csv(path, index=False, quoting=csv.QUOTE_ALL)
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
            df.to_csv(uri, index=False, quoting=csv.QUOTE_ALL, storage_options=storage_options)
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

    # Temporary debug (remove after verified)
    logger.info("Debug S3 -> cfg.s3_base=%s env.S3_BASE_URI=%s state.s3_base_uri=%s",
                s3_cfg.get("s3_base"), env_s3, state.get("s3_base_uri"))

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
            # try default S3 location as last resort
            if s3_base:
                cluster_path = f"{s3_base}/output/clusters.parquet"
                logger.info("performance_node: cluster_path missing; trying default S3: %s", cluster_path)
            else:
                raise FileNotFoundError("performance_node: cluster_path missing and no S3 base to fall back to")

        # Ensure local copy of clusters for performance.py (it expects local filesystem)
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

        # KPI counters
        state["n_queries_filtered_low_volume"] = int(flags_df["low_volume"].sum()) if "low_volume" in flags_df.columns else None
        state["n_clusters_above_threshold"] = int((summary_df["is_above_avg"] == True).sum()) if "is_above_avg" in summary_df.columns else None

        # Targets
        local_perf_path    = out_dir / "performance.parquet"
        local_flags_path   = out_dir / "performance_flags.csv"
        local_summary_path = out_dir / "cluster_performance_summary.parquet"

        s3_perf_uri    = f"{s3_base}/output/performance.parquet" if s3_base else None
        s3_flags_uri   = f"{s3_base}/output/performance_flags.csv" if s3_base else None
        s3_summary_uri = f"{s3_base}/output/cluster_performance_summary.parquet" if s3_base else None

        # Write
        lp, sp = _write_both(perf_df, local_perf_path, s3_perf_uri, no_local, storage_options=storage_options)
        lf, sf = _write_both(flags_df, local_flags_path, s3_flags_uri, no_local, storage_options=storage_options)
        ls, ss = _write_both(summary_df, local_summary_path, s3_summary_uri, no_local, storage_options=storage_options)

        # Mirror to top-level (local only)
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

    try:
        cluster_summary_path = state.get("perf_summary_path")
        clusters_path = state.get("cluster_path")

        if not cluster_summary_path:
            raise FileNotFoundError("perf_summary_path missing for ad generation")
        if not clusters_path:
            raise FileNotFoundError("cluster_path missing for ad generation")

        # --- Load inputs (S3/local aware) ---
        # --- Load inputs (SKINNY READS) ---
        clusters_df = _read_df_any(
            clusters_path,
            storage_options=storage_options,
            columns=["cluster_id","brand_code","source","normalized_query","query","search_query"]
        )
        summary_df  = _read_df_any(
            cluster_summary_path,
            storage_options=storage_options
        )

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

            # Standardize description column -> keep only 'descriptions_full'
            if "descriptions_full" not in ads_df.columns and "description_full" in ads_df.columns:
                ads_df.rename(columns={"description_full": "descriptions_full"}, inplace=True)
            if "descriptions_full" not in ads_df.columns and "description" in ads_df.columns:
                ads_df["descriptions_full"] = ads_df["description"]
            # Drop any short 'descriptions' column if present
            if "descriptions" in ads_df.columns:
                ads_df.drop(columns=["descriptions"], inplace=True, errors="ignore")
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

                if source_col and source_col in perf_ads.columns:
                    with pd.option_context("mode.chained_assignment", None):
                        perf_ads[source_col] = perf_ads[source_col].astype(str).str.lower()
                    perf_ads = perf_ads.loc[perf_ads[source_col] == "ads"]

                rename_map = {}
                if cluster_col:     rename_map[cluster_col] = "cluster_id"
                if brand_col:       rename_map[brand_col] = "brand_code"
                if ctr_col:         rename_map[ctr_col] = "ctr"
                if roas_col:        rename_map[roas_col] = "roas"
                if ctr_sig_col:     rename_map[ctr_sig_col] = "ctr_sig"
                if roas_above_col:  rename_map[roas_above_col] = "roas_above"
                perf_ads = perf_ads.rename(columns=rename_map)

                if "brand_code" in ads_df.columns:
                    ads_df["brand_code"] = ads_df["brand_code"].astype(str).str.lower()
                if "brand_code" in perf_ads.columns:
                    perf_ads["brand_code"] = perf_ads["brand_code"].astype(str).str.lower()

                join_keys = [k for k in ["cluster_id", "brand_code"] if k in ads_df.columns and k in perf_ads.columns]
                if join_keys:
                    ads_df = ads_df.merge(perf_ads, on=join_keys, how="left", suffixes=("", "_perf"))
                    to_drop = [c for c in ads_df.columns if c.endswith("_x") or c.endswith("_y")]
                    if to_drop:
                        ads_df.drop(columns=to_drop, inplace=True, errors="ignore")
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

        # --- Save outputs ---
        ads_parquet_local = out_dir / "llm_ad_recommendations.parquet"
        ads_csv_local     = out_dir / "llm_ad_recommendations.csv"
        rej_csv_local     = out_dir / "llm_ad_rejections.csv"

        ads_parquet_s3 = f"{s3_base}/output/llm_ad_recommendations.parquet" if s3_base else None
        ads_csv_s3     = f"{s3_base}/output/llm_ad_recommendations.csv" if s3_base else None
        rej_csv_s3     = f"{s3_base}/output/llm_ad_rejections.csv" if s3_base else None

        lpq, spq = _write_both(ads_df, ads_parquet_local, ads_parquet_s3, no_local, storage_options=storage_options)
        lcsv, scsv = _write_both(ads_df, ads_csv_local, ads_csv_s3, no_local, storage_options=storage_options)
        _, srej = _write_both(rejected_df, rej_csv_local, rej_csv_s3, no_local, storage_options=storage_options)

        # Mirror into top-level output (local only)
        _, no_local2, _ = _s3_base_from_state(state)
        _mirror(lpq, Path(state["output_dir"]), skip=no_local2)
        _mirror(lcsv, Path(state["output_dir"]), skip=no_local2)

        # Paths back to state (prefer S3)
        state["ads_path"] = spq or (str(lpq) if lpq else None)
        state["ads_csv_path"] = scsv or (str(lcsv) if lcsv else None)

        logger.info("Ad gen done. generated=%s, rejected=%s", state["n_ads_generated"], state["n_ads_rejected"])
        if state.get("ads_csv_path"):
            logger.info("Ad recommendations saved: %s", state["ads_csv_path"])
    except Exception as e:
        state.setdefault("errors", []).append(f"Ad generation failed: {e}")
        logger.exception("Ad generation failed")
    return state


def reporting_node(state: PipelineState) -> Dict[str, Any]:
    """
    Build weekly HTML report and mirror to S3 if configured.
    """
    args = state.get("args", {})
    run_dir = _get_run_dir(state)
    reports_dir = Path(state["reports_dir"])
    s3_base, no_local, storage_options = _s3_base_from_state(state)

    try:
        clusters_path = state.get("cluster_path")
        perf_summary_path = state.get("perf_summary_path")
        ads_path = state.get("ads_path")

        # Prefer enriched perf if present locally in run_dir
        enriched_perf_path = Path(run_dir) / "output" / "cluster_performance_enriched.parquet"
        if enriched_perf_path.exists():
            perf_summary_path = str(enriched_perf_path)
            logger.info(f"Using enriched performance data: {enriched_perf_path}")

        if not perf_summary_path:
            logger.warning("reporting_node: perf_summary_path missing; skipping report")
            return state

        # Load DFs (S3-aware)
        perf_df = _ensure_df(_read_df_any(perf_summary_path, storage_options=storage_options))
        ads_df  = _ensure_df(_read_df_any(ads_path, storage_options=storage_options))
        clu_df  = _ensure_df(_read_df_any(clusters_path, storage_options=storage_options))

        # --- NEW: Materialize local aliases expected by report helpers ---
        alias_dir = Path(run_dir) / "output"
        alias_dir.mkdir(parents=True, exist_ok=True)

        # Always try to write the local alias parquet so "Underperformers" logic can read it
        alias_perf = alias_dir / "cluster_performance_summary.parquet"
        try:
            if not perf_df.empty:
                perf_df.to_parquet(alias_perf, index=False)
                logger.info("Reporting: wrote local alias %s (rows=%d)", alias_perf, len(perf_df))
        except Exception as e:
            logger.warning("Reporting: failed to write local alias perf summary: %s", e)

        # Helpful additional aliases some report sections expect
        alias_ads_csv = alias_dir / "llm_ad_recommendations.csv"
        try:
            if not ads_df.empty:
                ads_df.to_csv(alias_ads_csv, index=False)
        except Exception as e:
            logger.warning("Reporting: failed to write local alias ads CSV: %s", e)

        alias_clusters = alias_dir / "clusters.parquet"
        try:
            if not clu_df.empty:
                clu_df.to_parquet(alias_clusters, index=False)
        except Exception as e:
            logger.warning("Reporting: failed to write local alias clusters parquet: %s", e)
        # ------------------------------------------------------------------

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

        # Try to load vector store if present
        vstore = None
        try:
            vs_path = state.get("vector_store_path")
            if vs_path:
                _vsm = VectorStoreManager(Path(vs_path))
                if _vsm.load():
                    vstore = _vsm
        except Exception:
            vstore = None

        report_html_path = generate_report(
            reports_dir=Path(run_dir) / "reports",
            plots_dir=Path(run_dir) / "plots",
            report_data=report_data,
            performance_df=perf_df,
            ads_df=ads_df,
            cluster_data=cluster_data_dict,
            vector_store=vstore,  # now available for semantic examples/links
            args=args,
        )


        # Mirror latest into top-level 'reports' if local enabled
        final_html = _mirror(Path(report_html_path), reports_dir, skip=no_local)
        state["report_path"] = str(final_html) if final_html else str(report_html_path)
        logger.info("Report ready: %s", state["report_path"])

        # Mirror to S3
        if s3_base and state.get("report_path"):
            s3_report_uri = f"{s3_base}/reports/{Path(state['report_path']).name}"
            _mirror_file_to_s3(Path(state["report_path"]), s3_report_uri,
                               storage_options=_s3_storage_options_from_cfg(state.get("cfg")))
    except Exception as e:
        state.setdefault("errors", []).append(f"Reporting failed: {e}")
        logger.exception("Reporting failed")
    return state
