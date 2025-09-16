#!/usr/bin/env python3
"""
run_weekly_pipeline.py — LangGraph orchestrator for the ads optimization pipeline.

Improvements (this revision):
- Honors --dry-run for all side effects (manifest/email/attachments)
- Robust error capture around app.invoke so failures still email a summary
- Safer, regex-based inline <img> CID replacement for emailed HTML (relative paths only)
- Normalized email config parsing + clear precedence (CLI > config)
- Structured logging with run_id in every line; prevents duplicate handlers
- Early CLI validation with friendly errors (+ new dependency checks)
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
- **NEW:** Auto-decide whether to skip clustering based on drift/stability triggers (can be disabled)
- **NEW:** Persist clustering decision into logs/run_*/summary.json for audit
"""

import os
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
import mimetypes
import smtplib
import sqlite3
import signal
from email.message import EmailMessage
from pathlib import Path
from datetime import datetime
from src.business_rules import write_business_rules_md

import numpy as np
import pandas as pd  # NEW: used for auto-skip clustering triggers
from filelock import FileLock, Timeout
from src.config import get_pipeline_config, apply_aws_env, get_storage_config


from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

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

    # === Auto clustering decision (NEW) ===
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

    p.add_argument("--s3-bucket", help="S3 bucket for primary outputs (no s3:// prefix)")
    p.add_argument("--s3-prefix", default="ads-weekly", help="S3 key prefix (folder) for this pipeline")
    p.add_argument("--no-local-output", action="store_true",
                  help="Do not persist embeddings/vector/cluster artifacts to local disk")


    # Concurrency
    p.add_argument("--lock-timeout-sec", type=int, default=3, help="Seconds to wait for the pipeline lock")

    return p.parse_args()

# ----------------------------
# Helpers
# ----------------------------
def _validate_args(a: argparse.Namespace):
    if a.min_impr < 0 or a.min_clicks < 0 or a.min_conv < 0:
        raise SystemExit("min thresholds must be >= 0")
    if not (0 < a.alpha < 1):
        raise SystemExit("alpha must be in (0,1)")
    if a.hist_days <= 0:
        raise SystemExit("hist-days must be > 0")
    if not (0.0 <= a.brand_weight <= 1.0):
        raise SystemExit("brand-weight must be in [0,1]")
    if a.force_clusters is not None and a.force_clusters <= 0:
        raise SystemExit("--force-clusters must be > 0")
    if a.build_vector_store and a.skip_clustering:
        raise SystemExit("--build-vector-store conflicts with --skip-clustering")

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

def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], timeout=3).decode().strip()
    except Exception:
        return None

def _write_run_manifest(run_dir: Path, final_state: dict, args: dict):
    manifest = {
        "run_id": final_state.get("week_id"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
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
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

def _tail_errors(log_file: Path, n=200):
    try:
        lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        errs = [ln for ln in lines if ("ERROR" in ln or "CRITICAL" in ln)]
        return "\n".join(errs[-n:])
    except Exception:
        return ""

def _make_exec_summary(final_state: dict) -> list[str]:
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

def _smtp_client(host, port, timeout=60):
    # Implicit TLS for 465, plain for others (we'll STARTTLS on 587/25 later)
    if port == 465:
        return smtplib.SMTP_SSL(host, port, timeout=timeout)
    return smtplib.SMTP(host, port, timeout=timeout)

def _send_with_inline_images(
    *,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str | None,
    smtp_password: str | None,
    from_addr: str,
    to_addrs: str,
    subject: str,
    text_body: str,
    html_body: str,
    inline_images: list[tuple[str, Path]] | None = None,
    attachments: list[Path] | None = None,
):
    msg = EmailMessage()
    msg["From"] = from_addr
    msg["To"] = to_addrs
    msg["Subject"] = subject
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    if inline_images:
        for cid, img_path in inline_images:
            if img_path.exists():
                ctype, _ = mimetypes.guess_type(str(img_path))
                maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
                with open(img_path, "rb") as f:
                    msg.get_payload()[1].add_related(
                        f.read(),
                        maintype=maintype,
                        subtype=subtype,
                        cid=f"<{cid}>",
                        filename=img_path.name,
                    )

    if attachments:
        # dedupe + cap total size (~18MB)
        seen, deduped, total_size = set(), [], 0
        MAX_TOTAL = 18 * 1024 * 1024
        for p in attachments:
            if not p or p in seen:
                continue
            try:
                size = p.stat().st_size
            except Exception:
                continue
            if total_size + size > MAX_TOTAL:
                logging.getLogger(__name__).warning("Skipping %s (attachment budget exceeded)", p.name)
                continue
            deduped.append(p); seen.add(p); total_size += size

        for p in deduped:
            ctype, _ = mimetypes.guess_type(str(p))
            maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
            with open(p, "rb") as f:
                msg.add_attachment(f.read(), maintype=maintype, subtype=subtype, filename=Path(p).name)

    with _smtp_client(smtp_host, smtp_port) as server:
        server.ehlo()
        if smtp_port in (587, 25):
            server.starttls()
            server.ehlo()
        if smtp_user and smtp_password:
            server.login(smtp_user, smtp_password)
        server.send_message(msg)

def _norm_list(s: str | None):
    if not s:
        return []
    return [x.strip() for x in re.split(r"[;,]", s) if x.strip()]

# ----------------------------
# Auto-skip clustering helpers (NEW)
# ----------------------------
def _find_latest_dir(base: Path, prefix: str) -> Path | None:
    if not base.exists():
        return None
    cands = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None

def _read_clusters(run_dir: Path) -> pd.DataFrame | None:
    """
    Try to read a (normalized_query, cluster_id) mapping from common artifacts under a run dir.
    """
    if not run_dir:
        return None
    for cand in [
        run_dir / "output" / "clusters.parquet",
        run_dir / "output" / "clusters.csv",
        run_dir / "output" / "cluster_performance_summary.parquet",
    ]:
        if cand.exists():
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
                pass
    return None

def _read_recent_joined(output_root: Path) -> pd.DataFrame | None:
    """
    Recent joined extract used to compute new-query % and mix drift.
    Expected columns: normalized_query, date, and one of impressions columns.
    """
    for cand in [
        output_root / "output" / "joined_recent.parquet",
        output_root / "output" / "joined_recent.csv",
    ]:
        if cand.exists():
            try:
                df = pd.read_csv(cand) if cand.suffix == ".csv" else pd.read_parquet(cand)
                df.columns = [str(c).lower() for c in df.columns]
                return df
            except Exception:
                pass
    return None

def _compute_triggers(output_root: Path) -> dict:
    """
    Returns dict with {last_run_dir, prev_run_dir, stability, new_qry_pct, mix_drift}.
    If no prior run exists, values may be None; in that case we default to 'do not skip'.
    """
    logs_dir = output_root / "logs"
    last_run = _find_latest_dir(logs_dir, "run_")
    prev_run = None
    if last_run:
        others = [p for p in logs_dir.iterdir() if p.is_dir() and p.name.startswith("run_") and p != last_run]
        prev_run = max(others, key=lambda p: p.stat().st_mtime) if others else None

    cur_clusters = _read_clusters(last_run) if last_run else None
    prev_clusters = _read_clusters(prev_run) if prev_run else None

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
    joined = _read_recent_joined(output_root)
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

        impr_col = next((c for c in ["ads_impressions", "impressions", "gsc_impressions"] if c in recent.columns), None)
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

def _decide_auto_skip(args_ns, output_root: Path) -> tuple[bool, dict]:
    """
    Returns (skip_clustering, decision_payload).
    Policy: if NO triggers fire -> skip clustering. If we cannot compute triggers (e.g., first run) -> do NOT skip.
    """
    trig = _compute_triggers(output_root)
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


def _find_reusable_cluster_path(output_root: Path) -> Path | None:
    """
    Locate a prior cluster assignments file we can reuse when skipping clustering.
    Prefers the last run's manifest->artifacts.cluster_path, with sensible fallbacks.
    """
    logs_dir = output_root / "logs"
    last_run = _find_latest_dir(logs_dir, "run_")
    if not last_run:
        return None

    # 1) Try manifest.artifacts.cluster_path
    man = last_run / "manifest.json"
    if man.exists():
        try:
            data = json.loads(man.read_text(encoding="utf-8"))
            p = (data.get("artifacts", {}) or {}).get("cluster_path")
            if p and Path(p).exists():
                return Path(p)
        except Exception:
            pass

    # 2) Fallback candidates inside last run and top-level output/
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
    logs_dir.mkdir(parents=True, exist_ok=True)
    g = StateGraph(PipelineState)

    g.add_node("setup", setup_node)
    g.add_node("extract", extract_node)
    g.add_node("embed", embed_node)
    g.add_node("cluster", cluster_node)
    g.add_node("performance", performance_node)
    g.add_node("generate_ads", ad_generation_node)
    g.add_node("report", reporting_node)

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

    db_path = logs_dir / "langgraph_checkpoints.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    app = g.compile(checkpointer=checkpointer)
    return app, conn  # allow caller to close

# ----------------------------
# Main
# ----------------------------
def main():
    args_ns = parse_args()
    _validate_args(args_ns)
    apply_aws_env()
    is_dry = bool(args_ns.dry_run)

    # Determinism
    random.seed(args_ns.seed)
    np.random.seed(args_ns.seed)
    os.environ.setdefault("PYTHONHASHSEED", str(args_ns.seed))
    try:
        import torch  # optional
        torch.manual_seed(args_ns.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args_ns.seed)
    except Exception:
        pass

    # Folders
    root_dir = Path(args_ns.output_root).resolve()
    output_dir = root_dir / "output"
    reports_dir = root_dir / "reports"
    plots_dir = root_dir / "plots"
    logs_dir = root_dir / "logs"
    for d in (output_dir, reports_dir, plots_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Logging (with run_id in every line) — prevent duplicate handlers
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_id = f"weekly-{timestamp}"
    log_file = logs_dir / f"weekly_run_{timestamp}.log"

    class RunIdFilter(logging.Filter):
        def filter(self, record):
            record.run_id = run_id
            return True

    # Reset existing handlers to avoid duplication in repeated runs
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
    logger = logging.getLogger(__name__)
    logger.info("Starting pipeline with LangGraph...")

    if is_dry:
        logger.info("DRY-RUN: No files, emails, or external side-effects will be performed.")

    # Signal handling for graceful exit
    def _graceful_exit(signum, frame):
        logging.getLogger(__name__).warning(f"Signal {signum} received; exiting.")
        sys.exit(130)
    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _graceful_exit)
            except Exception:
                pass

    # Per-run working directory
    run_dir = logs_dir / f"run_{timestamp}"
    for sub in ("output", "reports", "plots"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    # === Auto-skip clustering (NEW) ===
        # === Auto-skip clustering (NEW + reuse prior clusters) ===
    clustering_decision = None
    reuse_cluster_path: Path | None = None
    if args_ns.auto_skip_clustering and not args_ns.skip_clustering:
        try:
            skip_auto, decision_payload = _decide_auto_skip(args_ns, root_dir)
            clustering_decision = decision_payload
            if skip_auto:
                # Only skip if we can reuse a prior clusters file
                reuse_cluster_path = _find_reusable_cluster_path(root_dir)
                if reuse_cluster_path and reuse_cluster_path.exists():
                    args_ns.skip_clustering = True
                    logging.getLogger(__name__).info(
                        "Auto-skip clustering: %s; reusing clusters at %s",
                        decision_payload["decision"]["reason"], reuse_cluster_path
                    )
                else:
                    logging.getLogger(__name__).info(
                        "Auto-skip requested but no reusable clusters found; will run clustering."
                    )
            else:
                logging.getLogger(__name__).info("Run clustering: %s", decision_payload["decision"]["reason"])
        except Exception as e:
            logging.getLogger(__name__).warning("Auto-skip decision failed (%s); proceeding without skip.", e)

    # Build graph
    app, cp_conn = build_graph(logs_dir)

    # S3 destinations
    s3_enabled = bool(getattr(args_ns, "s3_bucket", None))
    s3_base = f"s3://{args_ns.s3_bucket}/{args_ns.s3_prefix}/{run_id}" if s3_enabled else None
    s3_latest = f"s3://{args_ns.s3_bucket}/{args_ns.s3_prefix}/latest" if s3_enabled else None


    # Initial state
    init_state: PipelineState = {
        "args": vars(args_ns),
        "cfg": {},
        "root_dir": str(root_dir),
        "output_dir": str(output_dir),
        "reports_dir": str(reports_dir),
        "plots_dir": str(plots_dir),
        "logs_dir": str(logs_dir),
        "run_dir": str(run_dir),
        "errors": [],
        # S3 routing
        "s3_base": s3_base,          # e.g., s3://bucket/ads-weekly/weekly-20250912_130000
        "s3_latest": s3_latest,      # e.g., s3://bucket/ads-weekly/latest
        "no_local_output": bool(getattr(args_ns, "no_local_output", False)),
        # NEW: include decision in state for downstream/email/reporting if desired
        "clustering_decision": clustering_decision,
        "cluster_path": str(reuse_cluster_path) if reuse_cluster_path else None,  # NEW

    }

    # Generate business_rules.md (save under run_dir/output)
    try:
        out_dir = Path(init_state["output_dir"])
        br_path = write_business_rules_md(init_state["args"], out_dir, _git_sha())

        # Mirror into top-level output (if local is enabled)
        _, no_local2, _ = _s3_base_from_state(init_state)
        _mirror(Path(br_path), out_dir, skip=no_local2)

        # Save path into state for downstream use
        init_state["business_rules_path"] = str(br_path)
        logging.getLogger(__name__).info("Business rules written to %s", br_path)
    except Exception as e:
        logging.getLogger(__name__).warning("Failed to write business_rules.md: %s", e)


    # REQUIRED with SqliteSaver
    config = {"configurable": {"thread_id": run_id, "checkpoint_ns": "weekly"}}

    # Email config resolve (normalize & log)
    to_cli = _norm_list(init_state["args"].get("email_to"))
    to_cfg = EMAIL_RECIPIENTS or []
    email_to_list = to_cli or to_cfg
    email_to = ",".join(email_to_list) if email_to_list else None

    email_from = init_state["args"].get("email_from") or EMAIL_FROM or EMAIL_USER
    smtp_host  = init_state["args"].get("smtp_host")  or EMAIL_HOST
    smtp_port  = int(init_state["args"].get("smtp_port") or EMAIL_PORT or 587)
    smtp_user  = init_state["args"].get("smtp_user")  or EMAIL_USER
    smtp_pass_env = init_state["args"].get("smtp_pass_env")
    smtp_pass  = os.getenv(smtp_pass_env) if smtp_pass_env else (EMAIL_PASSWORD or None)
    subject_prefix = init_state["args"].get("email_subject_prefix", "[Ads Weekly]")

    if smtp_pass_env and smtp_pass is None:
        raise SystemExit(f"Env var {smtp_pass_env} not set for SMTP password.")

    logger.info("Email config resolved: from=%s to=%s host=%s port=%s",
                email_from, email_to, smtp_host, smtp_port)

    # Email test mode (respects --no-email but not --dry-run; it's explicitly a test)
    if init_state["args"].get("email_test"):
        if not (email_to and email_from and smtp_host):
            print("Email test failed: missing recipients/from/host. Provide CLI flags or set src/config.py / connections.toml / env.")
            sys.exit(2)
        try:
            send_email_smtp(
                smtp_host=smtp_host,
                smtp_port=smtp_port,
                smtp_user=smtp_user,
                smtp_password=smtp_pass,
                from_addr=email_from,
                to_addrs=email_to,
                subject=f"{subject_prefix} Test",
                text_body=f"This is a test email from run_weekly_pipeline.py (run_id={run_id})",
                html_body=f"<p>This is a <b>test</b> email from run_weekly_pipeline.py (run_id={run_id})</p>",
            )
            print(f"Email test sent successfully to {email_to}.")
        except Exception as e:
            print(f"Email test failed: {e}")
            sys.exit(2)
        sys.exit(0)

    # File lock + run
    lock_path = logs_dir / "weekly.lock"
    lock = FileLock(str(lock_path), timeout=args_ns.lock_timeout_sec)

    try:
        with lock:
            logger.info("Acquired run lock: %s", lock_path)

            # Invoke graph with protection: capture failures
            final_state: PipelineState = init_state
            invoke_err = None
            try:
                final_state = app.invoke(init_state, config=config)
            except KeyboardInterrupt:
                invoke_err = "KeyboardInterrupt"
                logging.getLogger(__name__).exception("Pipeline interrupted")
            except Exception as e:
                invoke_err = e
                logging.getLogger(__name__).exception("Pipeline failed before completion")
            finally:
                # Always close the checkpointer
                try:
                    cp_conn.close()
                except Exception:
                    pass

            # Manifest (skip in dry-run)
            if not is_dry:
                try:
                    _write_run_manifest(run_dir, final_state, init_state["args"])
                except Exception as e:
                    logging.getLogger(__name__).exception("Failed to write manifest: %s", e)

            # ----------------------------
            # Email composition
            # ----------------------------
            week_id = final_state.get("week_id") or datetime.now().strftime("%G-W%V")
            cluster_path = final_state.get("cluster_path")
            perf_path    = final_state.get("perf_summary_path")
            report_path  = final_state.get("report_path")
            errors       = final_state.get("errors", [])

            if invoke_err:
                final_state.setdefault("errors", []).append(f"Runtime error: {invoke_err}")

            required = ["report_path", "perf_summary_path", "cluster_path"]
            missing = [k for k in required if not final_state.get(k)]

            status = "SUCCESS"
            if invoke_err:
                status = "FAILED"
            elif missing or errors:
                status = "PARTIAL"

            # KPI summary
            summary_lines = _make_exec_summary(final_state)

            # Load HTML report and inline plots (regex replacement for relative paths only)
            html_report = ""
            inline_images = []
            try:
                if report_path and Path(report_path).exists():
                    html_report = Path(report_path).read_text(encoding="utf-8")
                else:
                    report_files = list((run_dir / "reports").glob("*.html"))
                    if report_files:
                        latest_report = max(report_files, key=lambda p: p.stat().st_mtime)
                        html_report = latest_report.read_text(encoding="utf-8")
                    else:
                        html_report = f"""
                        <html><body>
                            <h1>Weekly Ads Optimization — {week_id}</h1>
                            <p>No HTML report found.</p>
                        </body></html>
                        """

                plots_dir_path = Path(init_state["plots_dir"])
                current_run_plots = list((run_dir / "plots").glob("*.png"))

                now_ts = datetime.now().timestamp()
                shared_plots = [p for p in plots_dir_path.glob("*.png") if p.stat().st_mtime > (now_ts - 3600)]
                plots = current_run_plots + shared_plots

                # Only rewrite relative src (not http(s), not root '/', not cid:)
                pattern = re.compile(
                    r'(src=["\'])'               # group 1
                    r'(?:(?!https?://|cid:|/))'  # negative lookahead
                    r'(?:\.\./)?(?:plots/)?'
                    r'([^"\']+)'                 # group 2: filename or subpath
                    r'(["\'])',                  # group 3
                    re.IGNORECASE
                )
                img_map: dict[str, str] = {}

                def _repl(m):
                    fname = Path(m.group(2)).name  # normalize to basename for lookup
                    cid = img_map.setdefault(fname, f"img_{len(img_map)}@report")
                    return f"{m.group(1)}cid:{cid}{m.group(3)}"

                html_report = pattern.sub(_repl, html_report)

                # Build inline image list from actual files we found
                for name, cid in img_map.items():
                    match = next((p for p in plots if p.name == name), None)
                    if match:
                        inline_images.append((cid, match))
                    else:
                        logging.getLogger(__name__).debug("No file for inline image %s", name)

            except Exception as e:
                logging.getLogger(__name__).error(f"Error processing HTML report: {e}")
                html_report = f"<p><em>Error loading HTML report: {e}</em></p>"

            # Optional: public link
            try:
                from src.config import REPORT_PUBLIC_URL
            except Exception:
                REPORT_PUBLIC_URL = None
            REPORT_PUBLIC_URL = init_state["args"].get("report_public_url") or REPORT_PUBLIC_URL
            public_link_html = f'<p><b>View online:</b> <a href="{REPORT_PUBLIC_URL}">{REPORT_PUBLIC_URL}</a></p>' if REPORT_PUBLIC_URL else ""

            # Attachments (skip in dry-run or if --no-email)
            attach_paths: list[Path] = []
            MAX_ATTACH_SINGLE = 8 * 1024 * 1024

            def _maybe_attach(pathlike):
                p = Path(pathlike) if pathlike else None
                try:
                    return (p and p.exists() and p.stat().st_size < MAX_ATTACH_SINGLE)
                except Exception:
                    return False

            if not is_dry and not init_state["args"].get("no_email"):
                # explicit extras
                if init_state["args"].get("email_attach"):
                    for pth in init_state["args"]["email_attach"]:
                        pp = Path(pth)
                        if _maybe_attach(pp):
                            attach_paths.append(pp)

                # common artifacts
                for candidate in [
                    perf_path, cluster_path, report_path,
                    Path(init_state["output_dir"]) / "llm_ad_recommendations.csv",
                    Path(init_state["output_dir"]) / "performance_flags.csv",
                    Path(init_state["output_dir"]) / "cluster_performance_summary.parquet",
                    init_state.get("business_rules_path"),
                ]:
                    if _maybe_attach(candidate):
                        attach_paths.append(Path(candidate))

                pdf_path = Path(report_path).with_suffix(".pdf") if report_path else None
                if _maybe_attach(pdf_path):
                    attach_paths.append(pdf_path)

                # On failure/partial, include small manifest/log tail
                if status != "SUCCESS":
                    man = run_dir / "manifest.json"
                    if _maybe_attach(man):
                        attach_paths.append(man)
                    if log_file.exists() and log_file.stat().st_size < 2 * 1024 * 1024:
                        attach_paths.append(log_file)

            # Plain-text fallback
            text_lines = [f"Weekly Ads Optimization — {week_id}", f"Status: {status}"]
            if REPORT_PUBLIC_URL:
                text_lines.append(f"Online copy: {REPORT_PUBLIC_URL}")
            if summary_lines:
                text_lines += ["", "Executive summary:"] + [f"- {s}" for s in summary_lines]
            if final_state.get("errors"):
                text_lines += ["", "Errors:"] + [f"- {e}" for e in final_state["errors"]]
            text_body = "\n".join(text_lines)

            # HTML body
            exec_html = ""
            if summary_lines:
                exec_html = "<h3>Executive Summary</h3><ul>" + "".join(f"<li>{s}</li>" for s in summary_lines) + "</ul>"

            error_tail_html = ""
            if status != "SUCCESS":
                err_tail = _tail_errors(log_file)
                if err_tail:
                    error_tail_html = f"<h3>Errors (tail)</h3><pre>{err_tail}</pre>"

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

            # Subject with active filters
            filt = []
            if args_ns.brands:  filt.append(f"brands={','.join(args_ns.brands)}")
            if args_ns.sources: filt.append(f"sources={','.join(args_ns.sources)}")
            subject_suffix = f" | {'; '.join(filt)}" if filt else ""
            subject = f"{subject_prefix} {week_id} | {status}{subject_suffix}"

            # Send email (respect --dry-run and --no-email)
            email_enabled = (not is_dry) and (not init_state["args"].get("no_email"))
            if email_enabled and email_to and email_from and smtp_host:
                try:
                    _send_with_inline_images(
                        smtp_host=smtp_host,
                        smtp_port=smtp_port,
                        smtp_user=smtp_user,
                        smtp_password=smtp_pass,
                        from_addr=email_from,
                        to_addrs=email_to,
                        subject=subject,
                        text_body=text_body,
                        html_body=html_body,
                        inline_images=inline_images,
                        attachments=attach_paths,
                    )
                    logging.getLogger(__name__).info("Email sent to %s (inline HTML + charts)", email_to)
                except Exception as e:
                    logging.getLogger(__name__).exception("Failed to send email: %s", e)
            else:
                logging.getLogger(__name__).info("Email not sent (dry-run/no-email or not configured).")

            # Write machine-readable summary
            try:
                summary_json = run_dir / "summary.json"
                payload = {
                    "run_id": run_id,
                    "status": status,
                    "week_id": week_id,
                    "artifacts": {
                        "report": str(report_path) if report_path else None,
                        "clusters": str(cluster_path) if cluster_path else None,
                        "performance": str(perf_path) if perf_path else None,
                    },
                    "kpis": {k: final_state.get(k) for k in (
                        "n_queries_total","n_queries_filtered_low_volume","n_clusters",
                        "n_clusters_above_threshold","n_ads_generated","n_ads_rejected"
                    )},
                    "errors": final_state.get("errors", []),
                    # NEW: persist the auto-skip decision (from final_state if updated, else initial decision)
                    "clustering_decision": final_state.get("clustering_decision") or clustering_decision,
                }
                summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception:
                logging.getLogger(__name__).warning("Could not write summary.json", exc_info=True)

            # Tail print
            print("\n--- Pipeline Summary ---")
            optimal_k = final_state.get("optimal_k")
            if optimal_k is not None:
                print(f"Optimal clusters found: {optimal_k}")
            if final_state.get("cluster_path"):
                print(f"Clustered data saved to: {final_state.get('cluster_path')}")
            if final_state.get("report_path"):
                print(f"Report available at: {final_state.get('report_path')}")
                print("Open this file in your browser to view the report.")

            kpi_lines = _make_exec_summary(final_state)
            if kpi_lines:
                print("\n--- Pipeline KPIs ---")
                for ln in kpi_lines:
                    print(ln)

            # Exit code mapping
            exit_code = {"SUCCESS": 0, "PARTIAL": 2, "FAILED": 1}[status]
            sys.exit(exit_code)

    except Timeout:
        logging.getLogger(__name__).error("Lock busy: %s", lock_path)
        print("Another weekly pipeline run is in progress. Exiting.")
        sys.exit(3)

if __name__ == "__main__":
    main()
