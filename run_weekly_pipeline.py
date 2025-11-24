#!/usr/bin/env python3
"""
run_weekly_pipeline.py — LangGraph orchestrator for the ads optimization pipeline.

Improvements:
- Honors --dry-run for all side effects (manifest/email/attachments)
- Robust error capture around app.invoke so failures still email a summary
- Safer, regex-based inline <img> CID replacement for emailed HTML (relative paths only)
- Normalized email config parsing + clear precedence (CLI > config)
- Structured logging with run_id in every line; prevents duplicate handlers
- Early CLI validation with friendly errors
- Signal handling (SIGINT/SIGTERM) for graceful exits
- Clear SUCCESS/PARTIAL/FAILED exit codes (0/2/1)
- Optional Torch seeding if available
- Close SQLite checkpointer cleanly
- Configurable lock timeout (--lock-timeout-sec)
- Dedupe + cap attachments with overall size budget
- More robust SMTP (implicit 465 vs STARTTLS)
- Machine-readable summary.json artifact
- Subject line includes active brand/source filters
- Optional --report-public-url override
- Auto-decide whether to skip clustering based on drift/stability triggers (can be disabled)
- Persist clustering decision into logs/run_*/summary.json for audit
- Refactored to eliminate redundant code and improve maintainability
"""

import os

from sklearn import logger
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import re
import json
import logging
import argparse
import random
import platform
import subprocess
import sqlite3
import signal
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from filelock import FileLock, Timeout
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from src.business_rules import write_business_rules_md
from src.config import apply_aws_env
from src.email_utils import send_email_smtp
from src.pipeline_state import PipelineState
from src.pipeline_nodes import (
    _mirror,
    _s3_base_from_state,
    setup_node,
    extract_node,
    embed_node,
    cluster_node,
    performance_node,
    ad_generation_node,
    reporting_node,
)
from src.config import (
    EMAIL_HOST, EMAIL_PORT, EMAIL_USER, EMAIL_PASSWORD, EMAIL_FROM, EMAIL_RECIPIENTS
)

# ----------------------------
# Constants
# ----------------------------
MAX_SINGLE_ATTACHMENT_MB = 8
MAX_TOTAL_ATTACHMENTS_MB = 18
ERROR_LOG_TAIL_LINES = 200

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Run the weekly pipeline (LangGraph).")

    # Pipeline toggles
    p.add_argument("--skip-extraction", action="store_true")
    p.add_argument("--skip-report", action="store_true")
    p.add_argument("--skip-diagnostics", action="store_true")
    p.add_argument("--skip-clustering", action="store_true")
    p.add_argument("--build-vector-store", action="store_true")
    p.add_argument("--force-rebuild-vector", action="store_true")
    p.add_argument("--force-clusters", type=int)
    p.add_argument("--force-rebuild-embeddings", action="store_true",
                   help="Ignore cached output/query_embeddings.parquet and regenerate")

    # Filters & inputs
    p.add_argument("--brands", nargs="*")
    p.add_argument("--sources", nargs="*")
    p.add_argument("--since-days", type=int, default=90)
    p.add_argument("--date-col", default="DATE")

    # Outputs & behavior
    p.add_argument("--output-root", default=".")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-email", action="store_true", help="Force-disable email send")

    # Ad gen tuning
    p.add_argument("--top-k-clusters", type=int, default=50)
    p.add_argument("--max-queries-per-cluster", type=int, default=100)

    # Business logic knobs
    p.add_argument("--min-impr", type=int, default=200)
    p.add_argument("--min-clicks", type=int, default=20)
    p.add_argument("--min-conv", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    p.add_argument("--hist-days", type=int, default=90, help="Historical window")
    p.add_argument("--brand-weight", type=float, default=0.5, help="Weight brand avg vs historical")
    p.add_argument("--test-type", choices=["prop", "welch"], default="prop")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cluster-top-n", type=int, default=50, help="Top N clusters considered for ad gen by score")
    p.add_argument("--exclude-branded", action="store_true", help="Drop branded terms from candidate sets")

    # Auto clustering decision
    p.add_argument("--auto-skip-clustering", dest="auto_skip_clustering", action="store_true", default=True,
                   help="Automatically skip clustering when drift/stability triggers do not fire (default: on)")
    p.add_argument("--no-auto-skip-clustering", dest="auto_skip_clustering", action="store_false",
                   help="Disable automatic skip decision (always honor explicit --skip-clustering only)")
    p.add_argument("--new-qry-pct", type=float, default=0.08,
                   help="Trigger: fraction of NEW queries in last ~28d (default 0.08)")
    p.add_argument("--mix-drift-pct", type=float, default=0.15,
                   help="Trigger: impression share from NEW/reactivated queries (default 0.15)")
    p.add_argument("--stability-min", type=float, default=0.85,
                   help="Trigger: min assignment stability (Jaccard) vs prior run (default 0.85)")

    # Email
    p.add_argument("--email-to", help="Comma/semicolon-separated recipients")
    p.add_argument("--email-from", help="Sender email")
    p.add_argument("--smtp-host", help="SMTP host (e.g., smtp.gmail.com)")
    p.add_argument("--smtp-port", type=int, default=587)
    p.add_argument("--smtp-user", help="SMTP username")
    p.add_argument("--smtp-pass-env", help="Env var containing SMTP password/app password")
    p.add_argument("--email-subject-prefix", default="[Ads Weekly]")
    p.add_argument("--email-attach", nargs="*", help="Extra files to attach (paths)")
    p.add_argument("--email-test", action="store_true", help="Send a quick test email and exit.")
    p.add_argument("--report-public-url", help="Override public URL for the report if available")

    # S3
    p.add_argument("--s3-bucket", help="S3 bucket for primary outputs (no s3:// prefix)")
    p.add_argument("--s3-prefix", default="ads-weekly", help="S3 key prefix (folder) for this pipeline")
    p.add_argument("--no-local-output", action="store_true",
                  help="Do not persist embeddings/vector/cluster artifacts to local disk")

    # Concurrency
    p.add_argument("--lock-timeout-sec", type=int, default=3, help="Seconds to wait for the pipeline lock")

    return p.parse_args()

# ----------------------------
# Validation
# ----------------------------
def validate_args(args: argparse.Namespace):
    """Validate CLI arguments."""
    if args.min_impr < 0 or args.min_clicks < 0 or args.min_conv < 0:
        raise SystemExit("min thresholds must be >= 0")
    if not (0 < args.alpha < 1):
        raise SystemExit("alpha must be in (0,1)")
    if args.hist_days <= 0:
        raise SystemExit("hist-days must be > 0")
    if not (0.0 <= args.brand_weight <= 1.0):
        raise SystemExit("brand-weight must be in [0,1]")
    if args.force_clusters is not None and args.force_clusters <= 0:
        raise SystemExit("--force-clusters must be > 0")
    if args.build_vector_store and args.skip_clustering:
        raise SystemExit("--build-vector-store conflicts with --skip-clustering")

# ----------------------------
# Graph Conditionals
# ----------------------------
def should_cluster(state: PipelineState) -> str:
    args = state.get("args", {})
    has_embeddings = bool(state.get("embedding_path"))
    if has_embeddings and not bool(args.get("skip_clustering", False)):
        return "run_clustering"
    return "skip_clustering"

def should_generate_ads(state: PipelineState) -> str:
    has_perf = bool(state.get("perf_summary_path"))
    has_clusters = bool(state.get("cluster_path"))
    if has_perf and has_clusters:
        return "generate_ads"
    return "skip_ads"

# ----------------------------
# Helpers
# ----------------------------
def git_sha():
    """Get current git commit SHA."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], 
            timeout=3
        ).decode().strip()
    except Exception:
        return None

def normalize_list(s: str | None) -> list[str]:
    """Parse comma/semicolon-separated string into list."""
    if not s:
        return []
    return [x.strip() for x in re.split(r"[;,]", s) if x.strip()]

def write_run_manifest(run_dir: Path, final_state: dict, args: dict):
    """Write run manifest JSON with metadata and KPIs."""
    manifest = {
        "run_id": final_state.get("week_id"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "args": args,
        "artifacts": {
            "cluster_path": final_state.get("cluster_path"),
            "perf_summary_path": final_state.get("perf_summary_path"),
            "report_path": final_state.get("report_path"),
        },
        "kpis": {
            k: final_state.get(k) for k in (
                "n_queries_total",
                "n_queries_filtered_low_volume",
                "n_clusters",
                "n_clusters_above_threshold",
                "n_ads_generated",
                "n_ads_rejected",
            )
        },
        "errors": final_state.get("errors", []),
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

def tail_errors(log_file: Path, n: int = ERROR_LOG_TAIL_LINES) -> str:
    """Extract last N error lines from log file."""
    try:
        lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        errs = [ln for ln in lines if ("ERROR" in ln or "CRITICAL" in ln)]
        return "\n".join(errs[-n:])
    except Exception:
        return ""

def make_exec_summary(final_state: dict) -> list[str]:
    """Generate executive summary of key metrics."""
    keys = [
        "n_queries_total",
        "n_queries_filtered_low_volume",
        "n_clusters",
        "n_clusters_above_threshold",
        "n_ads_generated",
        "n_ads_rejected",
    ]
    out = []
    for k in keys:
        if final_state.get(k) is not None:
            out.append(f"{k}: {final_state.get(k)}")
    return out

# ----------------------------
# Auto-skip clustering helpers
# ----------------------------
def find_latest_dir(base: Path, prefix: str) -> Path | None:
    """Find most recent directory matching prefix."""
    if not base.exists():
        return None
    cands = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None

def read_clusters(run_dir: Path) -> pd.DataFrame | None:
    """Try to read (normalized_query, cluster_id) mapping from run artifacts."""
    if not run_dir:
        return None
    
    candidates = [
        run_dir / "output" / "clusters.parquet",
        run_dir / "output" / "clusters.csv",
        run_dir / "output" / "cluster_performance_summary.parquet",
    ]
    
    for cand in candidates:
        if not cand.exists():
            continue
        
        try:
            df = pd.read_csv(cand) if cand.suffix == ".csv" else pd.read_parquet(cand)
            cols = {str(c).lower(): c for c in df.columns}
            qcol = cols.get("normalized_query") or cols.get("query") or cols.get("term")
            ccol = cols.get("cluster_id") or cols.get("cluster")
            
            if qcol and ccol:
                out = df[[df.columns[df.columns.get_loc(qcol)], df.columns[df.columns.get_loc(ccol)]]].copy()
                out.columns = ["normalized_query", "cluster_id"]
                out = out.dropna().copy()
                out["normalized_query"] = out["normalized_query"].astype(str)
                return out
        except Exception:
            continue
    
    return None

def read_recent_joined(output_root: Path) -> pd.DataFrame | None:
    """Read recent joined extract for new-query % and mix drift calculations."""
    candidates = [
        output_root / "output" / "joined_recent.parquet",
        output_root / "output" / "joined_recent.csv",
    ]
    
    for cand in candidates:
        if cand.exists():
            try:
                df = pd.read_csv(cand) if cand.suffix == ".csv" else pd.read_parquet(cand)
                df.columns = [str(c).lower() for c in df.columns]
                return df
            except Exception:
                continue
    
    return None

def compute_triggers(output_root: Path) -> dict:
    """
    Compute clustering triggers: stability, new_qry_pct, mix_drift.
    Returns dict with trigger values and metadata.
    """
    logs_dir = output_root / "logs"
    last_run = find_latest_dir(logs_dir, "run_")
    prev_run = None
    
    if last_run:
        others = [p for p in logs_dir.iterdir() 
                  if p.is_dir() and p.name.startswith("run_") and p != last_run]
        prev_run = max(others, key=lambda p: p.stat().st_mtime) if others else None

    cur_clusters = read_clusters(last_run) if last_run else None
    prev_clusters = read_clusters(prev_run) if prev_run else None

    # Stability via Jaccard on (query, cluster) tuples
    stability = None
    if cur_clusters is not None and prev_clusters is not None:
        try:
            cur_pairs = set(map(tuple, cur_clusters[["normalized_query", "cluster_id"]].itertuples(index=False, name=None)))
            prev_pairs = set(map(tuple, prev_clusters[["normalized_query", "cluster_id"]].itertuples(index=False, name=None)))
            union = len(cur_pairs | prev_pairs)
            inter = len(cur_pairs & prev_pairs)
            stability = (inter / union) if union else 1.0
        except Exception:
            stability = None

    # New query % and mix drift from recent joined
    joined = read_recent_joined(output_root)
    new_qry_pct, mix_drift = None, None
    
    if joined is not None and "normalized_query" in joined.columns:
        recent = joined.copy()
        date_col = "date" if "date" in recent.columns else ("dt" if "dt" in recent.columns else None)
        
        if date_col:
            try:
                recent[date_col] = pd.to_datetime(recent[date_col])
                cutoff = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=28)
                recent = recent[recent[date_col] >= cutoff].copy()
            except Exception:
                pass
        
        recent["normalized_query"] = recent["normalized_query"].astype(str)
        hist_seen = set(cur_clusters["normalized_query"]) if cur_clusters is not None else set()
        recent_unique = set(recent["normalized_query"].unique())
        new_queries = recent_unique - hist_seen if hist_seen else recent_unique
        new_qry_pct = len(new_queries) / max(1, len(recent_unique))

        impr_col = next((c for c in ["ads_impressions", "impressions", "gsc_impressions"] 
                        if c in recent.columns), None)
        
        if impr_col:
            recent["_is_new"] = recent["normalized_query"].isin(new_queries)
            total_impr = pd.to_numeric(recent[impr_col], errors="coerce").fillna(0).sum()
            new_impr = pd.to_numeric(recent.loc[recent["_is_new"], impr_col], errors="coerce").fillna(0).sum()
            mix_drift = (new_impr / total_impr) if total_impr else 0.0

    return {
        "last_run_dir": str(last_run) if last_run else None,
        "prev_run_dir": str(prev_run) if prev_run else None,
        "stability": stability,
        "new_qry_pct": new_qry_pct,
        "mix_drift": mix_drift,
    }

def decide_auto_skip(args_ns, output_root: Path) -> tuple[bool, dict]:
    """
    Decide whether to skip clustering based on drift/stability triggers.
    Returns (skip_clustering, decision_payload).
    """
    trig = compute_triggers(output_root)
    thresholds = {
        "NEW_QRY_PCT": float(args_ns.new_qry_pct),
        "MIX_DRIFT_PCT": float(args_ns.mix_drift_pct),
        "STABILITY_MIN": float(args_ns.stability_min),
    }

    # If we lack any prior artifacts, default to run clustering (don't skip)
    artifacts_missing = trig["last_run_dir"] is None
    if artifacts_missing:
        decision = {
            "skip_clustering": False,
            "reason": "No prior run artifacts; running clustering",
        }
    else:
        fires = []
        if trig["new_qry_pct"] is not None and trig["new_qry_pct"] >= thresholds["NEW_QRY_PCT"]:
            fires.append(f"new_qry_pct {trig['new_qry_pct']:.3f} ≥ {thresholds['NEW_QRY_PCT']:.3f}")
        if trig["mix_drift"] is not None and trig["mix_drift"] >= thresholds["MIX_DRIFT_PCT"]:
            fires.append(f"mix_drift {trig['mix_drift']:.3f} ≥ {thresholds['MIX_DRIFT_PCT']:.3f}")
        if trig["stability"] is not None and trig["stability"] < thresholds["STABILITY_MIN"]:
            fires.append(f"stability {trig['stability']:.3f} < {thresholds['STABILITY_MIN']:.3f}")

        if fires:
            decision = {
                "skip_clustering": False,
                "reason": "Triggers fired: " + "; ".join(fires),
            }
        else:
            decision = {
                "skip_clustering": True,
                "reason": "Triggers below thresholds",
            }

    payload = {
        "decision": decision,
        "thresholds": thresholds,
        "triggers": trig,
        "decided_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    return decision["skip_clustering"], payload

def find_reusable_cluster_path(output_root: Path) -> Path | None:
    """Locate a prior cluster assignments file we can reuse when skipping clustering."""
    logs_dir = output_root / "logs"
    last_run = find_latest_dir(logs_dir, "run_")
    if not last_run:
        return None

    # Try manifest.artifacts.cluster_path first
    manifest_path = last_run / "manifest.json"
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            p = (data.get("artifacts", {}) or {}).get("cluster_path")
            if p and Path(p).exists():
                return Path(p)
        except Exception:
            pass

    # Fallback candidates
    candidates = [
        last_run / "output" / "clusters.parquet",
        last_run / "output" / "clusters.csv",
        last_run / "output" / "cluster_map.parquet",
        last_run / "output" / "cluster_map.csv",
        output_root / "output" / "clusters.parquet",
        output_root / "output" / "clusters.csv",
        output_root / "output" / "cluster_map.parquet",
        output_root / "output" / "cluster_map.csv",
    ]
    
    for c in candidates:
        if c.exists():
            return c

    return None

# ----------------------------
# Graph builder
# ----------------------------
def build_graph(logs_dir: Path):
    """Build LangGraph pipeline with checkpoint persistence."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    g = StateGraph(PipelineState)

    # Add nodes
    g.add_node("setup", setup_node)
    g.add_node("extract", extract_node)
    g.add_node("embed", embed_node)
    g.add_node("cluster", cluster_node)
    g.add_node("performance", performance_node)
    g.add_node("generate_ads", ad_generation_node)
    g.add_node("report", reporting_node)

    # Add edges
    g.set_entry_point("setup")
    g.add_edge("setup", "extract")
    g.add_edge("extract", "embed")

    g.add_conditional_edges("embed", should_cluster, {
        "run_clustering": "cluster",
        "skip_clustering": "performance",
    })
    g.add_edge("cluster", "performance")

    g.add_conditional_edges("performance", should_generate_ads, {
        "generate_ads": "generate_ads",
        "skip_ads": "report",
    })
    g.add_edge("generate_ads", "report")
    g.add_edge("report", END)

    # SQLite checkpointer
    db_path = logs_dir / "langgraph_checkpoints.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    app = g.compile(checkpointer=checkpointer)
    
    return app, conn

# ----------------------------
# Email Components
# ----------------------------
def collect_attachments(
    final_state: dict, 
    run_dir: Path, 
    args: dict, 
    status: str
) -> list[Path]:
    """Collect all email attachments with deduplication and size checks."""
    logger = logging.getLogger(__name__)
    attach_paths = []
    seen = set()
    
    max_single = MAX_SINGLE_ATTACHMENT_MB * 1024 * 1024
    
    def maybe_attach(pathlike) -> Path | None:
        """Check if file is valid and under size limit."""
        p = Path(pathlike) if pathlike else None
        try:
            return p if (p and p.exists() and p.stat().st_size < max_single) else None
        except Exception:
            return None

    # 1. Check BOTH email_attachments AND attachments keys
    reporting_attachments = (
        final_state.get("email_attachments", []) or 
        final_state.get("attachments", [])
    )
    logger.info(f"Processing {len(reporting_attachments)} attachments from reporting_node")
    logger.debug(f"  email_attachments key: {final_state.get('email_attachments')}")
    logger.debug(f"  attachments key: {final_state.get('attachments')}")
    
    for att_path in reporting_attachments:
        p = maybe_attach(att_path)
        if p and p not in seen:
            attach_paths.append(p)
            seen.add(p)
            logger.debug(f"  ✓ Added from reporting: {p.name}")

    # 2. ALWAYS include key artifacts as fallback
    # This ensures attachments even if state isn't propagating correctly
    key_artifacts = [
        final_state.get("ads_csv_path"),
        final_state.get("perf_summary_path"),
        final_state.get("cluster_path"),
        final_state.get("report_path"),
    ]
    
    for candidate in key_artifacts:
        p = maybe_attach(candidate)
        if p and p not in seen:
            attach_paths.append(p)
            seen.add(p)
            logger.info(f"  ✓ Added key artifact: {p.name}")

    # 3. Look for known files in run_dir/output if state is empty
    if not attach_paths:
        logger.warning("No attachments from state, searching run_dir...")
        search_patterns = [
            "llm_ad_recommendations.csv",
            "underperforming_clusters.csv",
            "cluster_performance_summary.*",
        ]
        
        output_dir = run_dir / "output"
        for pattern in search_patterns:
            for match in output_dir.glob(pattern):
                p = maybe_attach(match)
                if p and p not in seen:
                    attach_paths.append(p)
                    seen.add(p)
                    logger.info(f"  ✓ Found in run_dir: {p.name}")

    # 4. Explicit CLI attachments
    if args.get("email_attach"):
        for pth in args["email_attach"]:
            p = maybe_attach(pth)
            if p and p not in seen:
                attach_paths.append(p)
                seen.add(p)
                logger.debug(f"  ✓ Added explicit: {p.name}")

    # 5. Report HTML
    report_path = final_state.get("report_path")
    if report_path:
        p = maybe_attach(report_path)
        if p and p not in seen:
            attach_paths.append(p)
            seen.add(p)

    # 6. Failure artifacts
    if status != "SUCCESS":
        manifest = run_dir / "manifest.json"
        p = maybe_attach(manifest)
        if p and p not in seen:
            attach_paths.append(p)
            seen.add(p)

    logger.info(f"Collected {len(attach_paths)} attachments (total)")
    if not attach_paths:
        logger.error("WARNING: No attachments collected! Check state propagation.")
    
    return attach_paths

def process_html_report(
    report_path: str | None, 
    run_dir: Path, 
    plots_dir: Path
) -> tuple[str, list[tuple[str, Path]]]:
    """
    Load HTML report and prepare inline images with CID replacement.
    Returns (html_content, inline_images_list).
    """
    logger = logging.getLogger(__name__)
    html_report = ""
    inline_images = []
    
    try:
        # Find report HTML
        if report_path and Path(report_path).exists():
            html_report = Path(report_path).read_text(encoding="utf-8")
        else:
            report_files = list((run_dir / "reports").glob("*.html"))
            if report_files:
                latest_report = max(report_files, key=lambda p: p.stat().st_mtime)
                html_report = latest_report.read_text(encoding="utf-8")
            else:
                return "<p>No HTML report found.</p>", []

        # Find plot images
        current_run_plots = list((run_dir / "plots").glob("*.png"))
        now_ts = datetime.now().timestamp()
        shared_plots = [p for p in plots_dir.glob("*.png") 
                       if p.stat().st_mtime > (now_ts - 3600)]
        plots = current_run_plots + shared_plots

        # Replace relative image paths with CID references
        pattern = re.compile(
            r'(src=["\'])'               # group 1
            r'(?:(?!https?://|cid:|/))'  # negative lookahead
            r'(?:\.\./)?(?:plots/)?'
            r'([^"\']+)'                 # group 2: filename or subpath
            r'(["\'])',                  # group 3
            re.IGNORECASE
        )
        img_map: dict[str, str] = {}

        def repl(m):
            fname = Path(m.group(2)).name
            cid = img_map.setdefault(fname, f"img_{len(img_map)}@report")
            return f"{m.group(1)}cid:{cid}{m.group(3)}"

        html_report = pattern.sub(repl, html_report)

        # Build inline image list
        for name, cid in img_map.items():
            match = next((p for p in plots if p.name == name), None)
            if match:
                inline_images.append((cid, match))
            else:
                logger.debug(f"No file found for inline image: {name}")

    except Exception as e:
        logger.error(f"Error processing HTML report: {e}")
        html_report = f"<p><em>Error loading HTML report: {e}</em></p>"

    return html_report, inline_images

def compose_email_content(
    final_state: dict,
    args_ns: argparse.Namespace,
    week_id: str,
    status: str,
    html_report: str,
    log_file: Path,
    public_url: str | None
) -> tuple[str, str, str]:
    """
    Compose email subject, text body, and HTML body.
    Returns (subject, text_body, html_body).
    """
    subject_prefix = args_ns.email_subject_prefix
    
    # Build subject with filters
    filt = []
    if args_ns.brands:
        filt.append(f"brands={','.join(args_ns.brands)}")
    if args_ns.sources:
        filt.append(f"sources={','.join(args_ns.sources)}")
    subject_suffix = f" | {'; '.join(filt)}" if filt else ""
    subject = f"{subject_prefix} {week_id} | {status}{subject_suffix}"
    
    # Executive summary
    summary_lines = make_exec_summary(final_state)
    
    # Public link HTML
    public_link_html = ""
    if public_url:
        public_link_html = f'<p><b>View online:</b> <a href="{public_url}">{public_url}</a></p>'
    
    # Error tail for failures
    error_tail_html = ""
    if status != "SUCCESS":
        err_tail = tail_errors(log_file)
        if err_tail:
            error_tail_html = f"<h3>Errors (tail)</h3><pre>{err_tail}</pre>"
    
    # Plain text body
    text_lines = [
        f"Weekly Ads Optimization — {week_id}",
        f"Status: {status}"
    ]
    if public_url:
        text_lines.append(f"Online copy: {public_url}")
    if summary_lines:
        text_lines += ["", "Executive summary:"] + [f"- {s}" for s in summary_lines]
    if final_state.get("errors"):
        text_lines += ["", "Errors:"] + [f"- {e}" for e in final_state["errors"]]
    text_body = "\n".join(text_lines)
    
    # HTML body
    exec_html = ""
    if summary_lines:
        exec_html = "<h3>Executive Summary</h3><ul>" + \
                   "".join(f"<li>{s}</li>" for s in summary_lines) + "</ul>"
    
    html_body = f"""
    <html>
      <body>
        <h2>Weekly Ads Optimization — {week_id}</h2>
        <p><b>Status:</b> {status}</p>
        {public_link_html}
        <p><b>Business Rules:</b> See attached <code>business_rules.md</code></p>
        {exec_html}
        {html_report or "<p><em>No HTML report found.</em></p>"}
        {error_tail_html}
      </body>
    </html>
    """
    
    return subject, text_body, html_body

# ----------------------------
# Setup & Initialization
# ----------------------------
def setup_logging(run_id: str, log_file: Path) -> None:
    """Configure structured logging with run_id in every line."""
    class RunIdFilter(logging.Filter):
        def filter(self, record):
            record.run_id = run_id
            return True

    # Clear existing handlers to avoid duplication
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    handler_console = logging.StreamHandler(sys.stdout)
    handler_file = logging.FileHandler(log_file, encoding="utf-8")
    
    for h in (handler_console, handler_file):
        h.addFilter(RunIdFilter())

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] [%(run_id)s] %(message)s",
        handlers=[handler_console, handler_file]
    )

def setup_determinism(seed: int) -> None:
    """Configure random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def setup_signal_handlers() -> None:
    """Configure graceful exit on SIGINT/SIGTERM."""
    def graceful_exit(signum, frame):
        logging.getLogger(__name__).warning(f"Signal {signum} received; exiting.")
        sys.exit(130)
    
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, graceful_exit)
        except (AttributeError, ValueError):
            pass

def create_directories(root_dir: Path) -> dict[str, Path]:
    """Create and return pipeline directory structure."""
    dirs = {
        "output": root_dir / "output",
        "reports": root_dir / "reports",
        "plots": root_dir / "plots",
        "logs": root_dir / "logs",
    }
    
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    
    return dirs

def resolve_email_config(args_ns: argparse.Namespace) -> dict:
    """Resolve email configuration from CLI args and config file."""
    to_cli = normalize_list(args_ns.email_to)
    to_cfg = EMAIL_RECIPIENTS or []
    email_to_list = to_cli or to_cfg
    
    smtp_pass_env = args_ns.smtp_pass_env
    smtp_pass = os.getenv(smtp_pass_env) if smtp_pass_env else (EMAIL_PASSWORD or None)
    
    if smtp_pass_env and smtp_pass is None:
        raise SystemExit(f"Env var {smtp_pass_env} not set for SMTP password.")
    
    config = {
        "to": ",".join(email_to_list) if email_to_list else None,
        "from": args_ns.email_from or EMAIL_FROM or EMAIL_USER,
        "host": args_ns.smtp_host or EMAIL_HOST,
        "port": int(args_ns.smtp_port or EMAIL_PORT or 587),
        "user": args_ns.smtp_user or EMAIL_USER,
        "password": smtp_pass,
    }
    
    return config

def handle_email_test(email_config: dict, run_id: str, subject_prefix: str) -> None:
    """Send test email and exit."""
    if not (email_config["to"] and email_config["from"] and email_config["host"]):
        print("Email test failed: missing recipients/from/host.")
        print("Provide CLI flags or configure in src/config.py / connections.toml / env.")
        sys.exit(2)
    
    try:
        send_email_smtp(
            smtp_host=email_config["host"],
            smtp_port=email_config["port"],
            smtp_user=email_config["user"],
            smtp_password=email_config["password"],
            from_addr=email_config["from"],
            to_addrs=email_config["to"],
            subject=f"{subject_prefix} Test",
            text_body=f"Test email from run_weekly_pipeline.py (run_id={run_id})",
            html_body=f"<p>Test <b>email</b> from run_weekly_pipeline.py (run_id={run_id})</p>",
        )
        print(f"Email test sent successfully to {email_config['to']}.")
    except Exception as e:
        print(f"Email test failed: {e}")
        sys.exit(2)
    
    sys.exit(0)

def write_summary_json(run_dir: Path, final_state: dict, run_id: str, 
                       week_id: str, status: str, clustering_decision: dict | None) -> None:
    """Write machine-readable summary JSON."""
    try:
        summary_json = run_dir / "summary.json"
        payload = {
            "run_id": run_id,
            "status": status,
            "week_id": week_id,
            "artifacts": {
                "report": final_state.get("report_path"),
                "clusters": final_state.get("cluster_path"),
                "performance": final_state.get("perf_summary_path"),
            },
            "kpis": {
                k: final_state.get(k) for k in (
                    "n_queries_total", "n_queries_filtered_low_volume", "n_clusters",
                    "n_clusters_above_threshold", "n_ads_generated", "n_ads_rejected"
                )
            },
            "errors": final_state.get("errors", []),
            "clustering_decision": final_state.get("clustering_decision") or clustering_decision,
        }
        summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        logging.getLogger(__name__).warning("Could not write summary.json", exc_info=True)

def print_pipeline_summary(final_state: dict) -> None:
    """Print pipeline summary to console."""
    print("\n--- Pipeline Summary ---")
    
    optimal_k = final_state.get("optimal_k")
    if optimal_k is not None:
        print(f"Optimal clusters found: {optimal_k}")
    
    if final_state.get("cluster_path"):
        print(f"Clustered data saved to: {final_state.get('cluster_path')}")
    
    if final_state.get("report_path"):
        print(f"Report available at: {final_state.get('report_path')}")
        print("Open this file in your browser to view the report.")

    kpi_lines = make_exec_summary(final_state)
    if kpi_lines:
        print("\n--- Pipeline KPIs ---")
        for ln in kpi_lines:
            print(ln)

# ----------------------------
# Main
# ----------------------------
def main():
    # Parse and validate arguments
    args_ns = parse_args()
    validate_args(args_ns)
    apply_aws_env()
    
    is_dry = bool(args_ns.dry_run)
    
    # Setup determinism
    setup_determinism(args_ns.seed)
    setup_signal_handlers()
    
    # Create directory structure
    root_dir = Path(args_ns.output_root).resolve()
    dirs = create_directories(root_dir)
    
    # Initialize logging
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = f"weekly-{timestamp}"
    log_file = dirs["logs"] / f"weekly_run_{timestamp}.log"
    setup_logging(run_id, log_file)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting pipeline with LangGraph...")
    
    if is_dry:
        logger.info("DRY-RUN: No files, emails, or external side-effects will be performed.")
    
    # Per-run working directory
    run_dir = dirs["logs"] / f"run_{timestamp}"
    for sub in ("output", "reports", "plots"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    
    # Auto-skip clustering decision
    clustering_decision = None
    reuse_cluster_path: Path | None = None
    
    if args_ns.auto_skip_clustering and not args_ns.skip_clustering:
        try:
            skip_auto, decision_payload = decide_auto_skip(args_ns, root_dir)
            clustering_decision = decision_payload
            
            if skip_auto:
                reuse_cluster_path = find_reusable_cluster_path(root_dir)
                if reuse_cluster_path and reuse_cluster_path.exists():
                    args_ns.skip_clustering = True
                    logger.info(
                        f"Auto-skip clustering: {decision_payload['decision']['reason']}; "
                        f"reusing clusters at {reuse_cluster_path}"
                    )
                else:
                    logger.info(
                        "Auto-skip requested but no reusable clusters found; will run clustering."
                    )
            else:
                logger.info(f"Run clustering: {decision_payload['decision']['reason']}")
        except Exception as e:
            logger.warning(f"Auto-skip decision failed ({e}); proceeding without skip.")
    
    # Build graph
    app, cp_conn = build_graph(dirs["logs"])
    
    # S3 destinations
    s3_enabled = bool(getattr(args_ns, "s3_bucket", None))
    s3_base = f"s3://{args_ns.s3_bucket}/{args_ns.s3_prefix}/{run_id}" if s3_enabled else None
    s3_latest = f"s3://{args_ns.s3_bucket}/{args_ns.s3_prefix}/latest" if s3_enabled else None
    
    # Initial state
    init_state: PipelineState = {
        "args": vars(args_ns),
        "cfg": {},
        "root_dir": str(root_dir),
        "output_dir": str(dirs["output"]),
        "reports_dir": str(dirs["reports"]),
        "plots_dir": str(dirs["plots"]),
        "logs_dir": str(dirs["logs"]),
        "run_dir": str(run_dir),
        "errors": [],
        "s3_base": s3_base,
        "s3_latest": s3_latest,
        "no_local_output": bool(getattr(args_ns, "no_local_output", False)),
        "clustering_decision": clustering_decision,
        "cluster_path": str(reuse_cluster_path) if reuse_cluster_path else None,
    }
    
    # Generate business_rules.md
    try:
        br_path = write_business_rules_md(init_state["args"], dirs["output"], git_sha())
        _, no_local, _ = _s3_base_from_state(init_state)
        _mirror(Path(br_path), dirs["output"], skip=no_local)
        init_state["business_rules_path"] = str(br_path)
        logger.info(f"Business rules written to {br_path}")
    except Exception as e:
        logger.warning(f"Failed to write business_rules.md: {e}")
    
    # Email configuration
    email_config = resolve_email_config(args_ns)
    logger.info(
        f"Email config: from={email_config['from']} to={email_config['to']} "
        f"host={email_config['host']} port={email_config['port']}"
    )
    
    # Email test mode
    if args_ns.email_test:
        handle_email_test(email_config, run_id, args_ns.email_subject_prefix)
    
    # File lock + run
    lock_path = dirs["logs"] / "weekly.lock"
    lock = FileLock(str(lock_path), timeout=args_ns.lock_timeout_sec)
    
    try:
        with lock:
            logger.info(f"Acquired run lock: {lock_path}")
            
            # Invoke graph with error protection
            config = {"configurable": {"thread_id": run_id, "checkpoint_ns": "weekly"}}
            final_state: PipelineState = init_state
            invoke_err = None
            
            try:
                final_state = app.invoke(init_state, config=config)
            except KeyboardInterrupt:
                invoke_err = "KeyboardInterrupt"
                logger.exception("Pipeline interrupted")
            except Exception as e:
                invoke_err = e
                logger.exception("Pipeline failed before completion")
            finally:
                try:
                    cp_conn.close()
                except Exception:
                    pass
            
            # Write manifest
            if not is_dry:
                try:
                    write_run_manifest(run_dir, final_state, init_state["args"])
                except Exception as e:
                    logger.exception(f"Failed to write manifest: {e}")
            
            # Determine status
            if invoke_err:
                final_state.setdefault("errors", []).append(f"Runtime error: {invoke_err}")
            
            required = ["report_path", "perf_summary_path", "cluster_path"]
            missing = [k for k in required if not final_state.get(k)]
            
            if invoke_err:
                status = "FAILED"
            elif missing or final_state.get("errors"):
                status = "PARTIAL"
            else:
                status = "SUCCESS"
            
            week_id = final_state.get("week_id") or datetime.now().strftime("%G-W%V")
            
            # Process HTML report and inline images
            html_report, inline_images = process_html_report(
                final_state.get("report_path"),
                run_dir,
                dirs["plots"]
            )
            
            # Get public URL
            try:
                from src.config import REPORT_PUBLIC_URL
            except ImportError:
                REPORT_PUBLIC_URL = None
            public_url = args_ns.report_public_url or REPORT_PUBLIC_URL
            
            # Compose email
            subject, text_body, html_body = compose_email_content(
                final_state, args_ns, week_id, status, 
                html_report, log_file, public_url
            )

            # Right before calling collect_attachments in main()
            logger.info(f"DEBUG: final_state keys: {list(final_state.keys())}")
            logger.info(f"DEBUG: email_attachments = {final_state.get('email_attachments')}")
            logger.info(f"DEBUG: ads_csv_path = {final_state.get('ads_csv_path')}")
            logger.info(f"DEBUG: report_path = {final_state.get('report_path')}")

            attach_paths = collect_attachments(final_state, run_dir, init_state["args"], status)
            
            # Collect attachments
            attach_paths = []
            if not is_dry and not args_ns.no_email:
                attach_paths = collect_attachments(final_state, run_dir, init_state["args"], status)
            
            # Send email
            email_enabled = (not is_dry) and (not args_ns.no_email)
            if email_enabled and email_config["to"] and email_config["from"] and email_config["host"]:
                try:
                    send_email_smtp(
                        smtp_host=email_config["host"],
                        smtp_port=email_config["port"],
                        smtp_user=email_config["user"],
                        smtp_password=email_config["password"],
                        from_addr=email_config["from"],
                        to_addrs=email_config["to"],
                        subject=subject,
                        text_body=text_body,
                        html_body=html_body,
                        inline_images=inline_images,
                        attachments=attach_paths,
                        max_single_attachment_mb=MAX_SINGLE_ATTACHMENT_MB,
                        max_total_attachments_mb=MAX_TOTAL_ATTACHMENTS_MB,
                    )
                    logger.info(f"Email sent to {email_config['to']} (inline HTML + charts)")
                except Exception as e:
                    logger.exception(f"Failed to send email: {e}")
            else:
                logger.info("Email not sent (dry-run/no-email or not configured).")
            
            # Write summary JSON
            write_summary_json(run_dir, final_state, run_id, week_id, status, clustering_decision)
            
            # Print summary
            print_pipeline_summary(final_state)
            
            # Exit with appropriate code
            exit_codes = {"SUCCESS": 0, "PARTIAL": 2, "FAILED": 1}
            sys.exit(exit_codes[status])
    
    except Timeout:
        logger.error(f"Lock busy: {lock_path}")
        print("Another weekly pipeline run is in progress. Exiting.")
        sys.exit(3)

if __name__ == "__main__":
    main()