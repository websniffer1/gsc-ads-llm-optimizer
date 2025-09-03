import pandas as pd
import numpy as np
import logging
import html
import re
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

logger = logging.getLogger(__name__)

# ---------------------------
# Helpers
# ---------------------------
def _fmt_pct(x) -> str:
    try:
        if x is None:
            return "N/A"
        x = float(x)
        if x > 1.5:  # heuristic for percent-units passed in (e.g., 12.3 for 12.3%)
            x = x / 100.0
        return f"{x:.2%}"
    except Exception:
        return "N/A"

def _fmt_roas(x) -> str:
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "N/A"
        x = float(x)
        return f"{x:.2f}x"
    except Exception:
        return "N/A"

def _first_existing(*candidates: Path) -> Optional[Path]:
    for p in candidates:
        if p and Path(p).exists():
            return Path(p)
    return None

def _pick(df: pd.DataFrame, names: list[str]) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None

def _preprocess_data_for_visualization(
    df: pd.DataFrame,
    column: str,
    max_percentile: float = 0.95,
    min_percentile: float = 0.05
):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return np.array([])
    if column not in df.columns:
        return np.array([])

    data = pd.to_numeric(df[column], errors="coerce").dropna()
    if data.empty:
        return np.array([])

    max_val = data.quantile(max_percentile)
    min_val = data.quantile(min_percentile)
    filtered = data[(data >= min_val) & (data <= max_val)].values

    if filtered.size > 0:
        if column == "ctr" and filtered.max() > 0.1:
            filtered = np.clip(filtered, 0, 0.1)
        elif column == "roas" and filtered.max() > 10:
            filtered = np.clip(filtered, 0, 10)
    return filtered

def create_enhanced_visualizations(performance_df: pd.DataFrame, plots_dir: Path, timestamp: str):
    logger.info("Generating enhanced visualizations...")
    try:
        plots_dir.mkdir(exist_ok=True, parents=True)

        ctr_data = _preprocess_data_for_visualization(performance_df, "ctr", 0.99, 0.01)
        roas_data = _preprocess_data_for_visualization(performance_df, "roas", 0.99, 0.01)

        # CTR Distribution
        plt.figure(figsize=(10, 6))
        if ctr_data.size > 0:
            bins = int(min(30, max(10, len(np.unique(ctr_data)))))
            if HAS_SEABORN:
                sns.histplot(ctr_data, kde=True, bins=bins)
            else:
                plt.hist(ctr_data, bins=bins)
        plt.title("CTR Distribution")
        plt.xlabel("Click-Through Rate (CTR)")
        plt.ylabel("Frequency")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig(plots_dir / f"ctr_distribution_{timestamp}.png", dpi=300)
        plt.close()

        # ROAS Distribution
        plt.figure(figsize=(10, 6))
        if roas_data.size > 0:
            bins = int(min(30, max(10, len(np.unique(roas_data)))))
            if HAS_SEABORN:
                sns.histplot(roas_data, kde=True, bins=bins)
            else:
                plt.hist(roas_data, bins=bins)
        plt.title("ROAS Distribution")
        plt.xlabel("Return On Ad Spend (ROAS)")
        plt.ylabel("Frequency")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig(plots_dir / f"roas_distribution_{timestamp}.png", dpi=300)
        plt.close()

        # Brand Comparison
        if (performance_df is not None and isinstance(performance_df, pd.DataFrame) and
            not performance_df.empty and "brand_code" in performance_df.columns and
            performance_df["brand_code"].nunique() > 1):

            fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 10))
            brand_ctr = (performance_df.groupby("brand_code")["ctr"]
                         .mean(numeric_only=True)
                         .sort_values(ascending=False))
            brand_roas = (performance_df.groupby("brand_code")["roas"]
                          .mean(numeric_only=True)
                          .sort_values(ascending=False))

            brand_ctr.plot(kind="bar", ax=axes[0])
            axes[0].set_title("Average CTR by Brand")
            axes[0].set_xlabel("Brand"); axes[0].set_ylabel("CTR")
            axes[0].set_ylim(bottom=0)
            axes[0].grid(axis="y", linestyle="--", alpha=0.7)

            brand_roas.plot(kind="bar", ax=axes[1])
            axes[1].set_title("Average ROAS by Brand")
            axes[1].set_xlabel("Brand"); axes[1].set_ylabel("ROAS")
            axes[1].set_ylim(bottom=0)
            axes[1].grid(axis="y", linestyle="--", alpha=0.7)

            plt.tight_layout()
            plt.savefig(plots_dir / f"brand_performance_{timestamp}.png", dpi=300)
            plt.close()

        logger.info(f"Enhanced visualizations saved to {plots_dir}")
        return True
    except Exception as e:
        logger.error(f"Error generating enhanced visualizations: {e}", exc_info=True)
        return False

def _get_html_report_template() -> str:
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Weekly Ads Optimization Report - {{date_str}}</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; color: #333; }
            h1, h2, h3 { color: #2c3e50; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
            th, td { text-align: left; padding: 12px; border: 1px solid #ddd; }
            th { background-color: #f2f2f2; color: #333; font-weight: bold; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            tr:hover { background-color: #f5f5f5; }
            .metric { font-size: 24px; font-weight: bold; color: #3498db; }
            .metric-label { font-size: 14px; color: #7f8c8d; }
            .metric-container { display: inline-block; margin-right: 40px; margin-bottom: 30px; text-align: center; }
            .insight { background-color: #f8f9fa; padding: 15px; border-left: 4px solid #3498db; margin-bottom: 20px; }
            .cluster-insight { background-color: #e8f4f8; padding: 15px; border-left: 4px solid #e74c3c; margin-bottom: 20px; }
            .semantic-insight { background-color: #eefae8; padding: 10px; border-radius: 4px; margin: 10px 0; }
            .ad-recommendation { background-color: #eef8ff; padding: 20px; margin-bottom: 15px; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
            .headline { font-weight: bold; color: #2980b9; margin-top: 0; }
            .description { margin-bottom: 10px; }
            .metadata { color: #7f8c8d; font-size: 12px; margin-bottom: 0; }
            .sample-query { font-size: 13px; color: #555; margin: 10px 0; }
            .metrics { font-size: 14px; color: #27ae60; font-weight: bold; margin: 10px 0; }
            .date-range { color: #7f8c8d; font-style: italic; }
            .warning { background-color: #fff3cd; padding: 10px; border-left: 4px solid #ffc107; margin-bottom: 20px; }
            .data-source { background-color: #e8f4f8; padding: 10px; border-radius: 5px; margin-top: 10px; }
            .visualization-container { text-align: center; margin: 30px 0; }
            .btn { display: inline-block; padding: 8px 16px; background-color: #3498db; color: white; text-decoration: none; border-radius: 4px; font-weight: bold; margin-right: 10px; }
            .btn:hover { background-color: #2980b9; }
            .btn-secondary { background-color: #95a5a6; }
            .btn-secondary:hover { background-color: #7f8c8d; }
            .action-links { margin: 20px 0; }
            .action-box { background-color: #f0f9ff; padding: 15px; border: 1px solid #d0e8f2; border-radius: 5px; margin: 20px 0; }
            .highlight { color: #e74c3c; font-weight: bold; }
            .similar-queries { font-size: 12px; color: #666; margin-top: 4px; }
            
            @media print {
                body { margin: 0; font-size: 12pt; }
                .action-links, .btn { display: none; }
                a { text-decoration: none; color: #333; }
                .visualization-container img { max-width: 100%; page-break-inside: avoid; }
                table { page-break-inside: avoid; }
                .ad-recommendation { page-break-inside: avoid; }
            }
        </style>
    </head>
    <body>
        <h1>Weekly Ads Optimization Report</h1>
        <p class="date-range">Week of {{start_date}} to {{end_date}}</p>

        <div class="data-source">
            <p><strong>Data Source:</strong> {{data_source}}</p>
            <p><strong>Data Last Updated:</strong> {{data_updated}}</p>
        </div>

        <h2>Performance Summary</h2>
        <div>
            <div class="metric-container">
                <div class="metric">{{total_ads}}</div>
                <div class="metric-label">Ad Recommendations</div>
            </div>
            <div class="metric-container">
                <div class="metric">{{unique_clusters}}</div>
                <div class="metric-label">Query Clusters</div>
            </div>
            <div class="metric-container">
                <div class="metric">{{avg_ctr}}</div>
                <div class="metric-label">Avg. CTR</div>
            </div>
            <div class="metric-container">
                <div class="metric">{{avg_roas}}</div>
                <div class="metric-label">Avg. ROAS</div>
            </div>
            <div class="metric-container">
                <div class="metric">{{optimal_k}}</div>
                <div class="metric-label">Optimal Clusters</div>
            </div>
        </div>

        <h2>Performance Visualizations</h2>
        <div class="visualization-container">
            <img src="{{ctr_plot}}" style="max-width: 100%; margin-bottom: 20px;">
            <img src="{{roas_plot}}" style="max-width: 100%; margin-bottom: 20px;">
            <img src="{{brand_comparison_plot}}" style="max-width: 100%;">
        </div>

        <h2>Top Performing Clusters</h2>
        <table>
            <tr>
                <th>Cluster ID</th>
                <th>Brand</th>
                <th>CTR</th>
                <th>ROAS</th>
                <th>Ad Count</th>
                <th>Sample Query</th>
            </tr>
            {{top_clusters_html}}
        </table>

        <h2>Underperforming Clusters</h2>
        {{underperf_html}}

        <h2>Ad Recommendations</h2>
        <p>Top recommendations based on performance analysis:</p>
        {{ad_recs_html}}

        <h2>Next Steps</h2>
        <ul>
            <li>Review and implement the ad recommendations.</li>
            <li>Monitor performance of new ads over the next week.</li>
            <li>{{clustering_flag}}</li>
        </ul>

        <div class="action-links">
            {{csv_link_html}}
            {{enriched_link_html}}
            {{underperf_link_html}}
            {{download_report_html}}
        </div>

        <div class="data-source">
            <p>Report generated automatically on {{generation_timestamp}}</p>
        </div>
    </body>
    </html>
    """

def _build_underperformers_section(
    *,
    output_dir: Path,
    run_dir: Optional[Path],
    top_n: int = 15,
    min_impr: int = 500,
    min_clicks: int = 25,
    alpha: float = 0.05,
    col_overrides: Optional[dict] = None,
) -> tuple[str, Optional[Path]]:
    """
    Underperforming clusters, de-duped:
      - prefers 'ads' rows when a source column exists
      - de-dupes flags before merge
      - after scoring, keeps one row per (cluster, brand), the worst bad_score
    """
    # Locate inputs
    perf_pq = _first_existing(
        output_dir / "cluster_performance_summary.parquet",
        (run_dir / "output" / "cluster_performance_summary.parquet") if run_dir else None,
    )
    flags_csv = _first_existing(
        output_dir / "performance_flags.csv",
        (run_dir / "output" / "performance_flags.csv") if run_dir else None,
    )
    if not perf_pq or not perf_pq.exists():
        logger.info("Underperformers: missing cluster_performance_summary.parquet; skipping.")
        return "<p><em>No underperformers section (missing cluster performance summary).</em></p>", None

    # Read parquet
    try:
        df = pd.read_parquet(perf_pq)
    except Exception as e:
        logger.warning(f"Underperformers: failed to read {perf_pq}: {e}")
        return "<p><em>Unable to load underperformers due to read error.</em></p>", None

    cols_list = list(map(str, df.columns))
    logger.info("Underperformers: available columns (%d): %s%s",
                len(cols_list), ", ".join(cols_list[:60]), " …" if len(cols_list) > 60 else "")

    # Regex finder
    import re as _re
    def _find(regexes: list[str]) -> Optional[str]:
        for c in cols_list:
            lc = c.lower()
            if any(_re.search(rx, lc) for rx in regexes):
                return c
        return None

    col_overrides = col_overrides or {}

    # Map columns (tuned to your sample schema; still tolerant)
    col_cluster   = col_overrides.get("cluster")      or _find([r"^cluster(_?id)?$", r"\bcid\b"])
    col_brand     = col_overrides.get("brand")        or _find([r"^brand(_?code|_?id)?$", r"\bbrand\b"])
    col_source    = col_overrides.get("source")       or _find([r"^source$"])

    col_roas      = col_overrides.get("roas_recent")  or _find([r"^roas$", r"^ads?_?roas_?1?4d$", r"\broas_?recent\b"])
    col_roas_base = col_overrides.get("roas_base")    or _find([r"^roas_?baseline$", r"\broas_?90d(\b|_avg)?\b", r"\bbrand_?roas_?90d\b"])

    col_impr      = col_overrides.get("impr_recent")  or _find([r"^ads?_?impressions(_\d+d)?$", r"\bimpressions?_?recent\b"])
    col_clicks    = col_overrides.get("clicks_recent")or _find([r"^ads?_?clicks(_\d+d)?$", r"\bclicks?_?recent\b"])
    col_spend     = col_overrides.get("spend_recent") or _find([r"^ads?_?cost(_?usd)?(_\d+d)?$", r"\bspend_?1?4d\b", r"\bcost_?recent\b"])

    col_ctr       = col_overrides.get("ctr_recent")   or _find([r"^ctr$", r"^ads?_?ctr_?1?4d$", r"\bctr_?recent\b"])
    col_ctr_base  = col_overrides.get("ctr_base")     or _find([r"^ctr_?baseline$", r"\bctr_?90d(\b|_avg)?\b", r"\bbrand_?ctr_?90d\b"])

    col_p_roas    = col_overrides.get("p_roas")       or _find([r"\bp(_?value)?_?roas\b"])
    col_p_ctr     = col_overrides.get("p_ctr")        or _find([r"\bp(_?value)?_?ctr\b"])

    col_roas_above= col_overrides.get("roas_above")   or _find([r"^roas_?above$"])
    col_is_above  = col_overrides.get("is_above")     or _find([r"^is_?above_?avg$"])

    if not col_cluster or not col_brand or not col_roas:
        logger.info("Underperformers: required columns not found; skipping.")
        return "<p><em>No underperformers (required columns not found).</em></p>", None

    work = df.copy()

    # 0) Keep only 'ads' source if present (prevents GSC dupes)
    if col_source and col_source in work.columns:
        before = len(work)
        work = work[work[col_source].astype(str).str.lower() == "ads"].copy()
        logger.info("Underperformers: filtered source==ads (%d → %d rows).", before, len(work))

    # Coerce numerics
    for c in [col_roas, col_roas_base, col_impr, col_clicks, col_spend, col_ctr, col_ctr_base, col_p_roas, col_p_ctr]:
        if c and c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    # Baseline fallback: brand median if missing
    if not col_roas_base:
        col_roas_base = "__roas_baseline_brand_median__"
        work[col_roas_base] = work.groupby(col_brand)[col_roas].transform("median")
        logger.info("Underperformers: using per-brand median recent ROAS as baseline.")

    # 1) De-dupe FLAGS before merge to avoid row blow-ups
    if flags_csv and flags_csv.exists():
        try:
            flags = pd.read_csv(flags_csv)
            if "cluster_id" in flags.columns:
                # prefer the "worst" roas_flag if present: low > mid > high
                if "roas_flag" in flags.columns:
                    order = {"low": 3, "mid": 2, "high": 1}
                    flags["_roas_flag_rank"] = flags["roas_flag"].map(order).fillna(0)
                    flags = flags.sort_values("_roas_flag_rank", ascending=False)
                flags = flags.drop_duplicates(subset=["cluster_id"], keep="first")
                before = len(work)
                work = work.merge(flags.drop(columns=[c for c in ["_roas_flag_rank"] if c in flags.columns]),
                                  left_on=col_cluster, right_on="cluster_id", how="left", suffixes=("", "_flag"))
                logger.info("Underperformers: merged flags (rows %d → %d).", before, len(work))
        except Exception as e:
            logger.warning(f"Underperformers: merge with flags failed: {e}")

    # Volume gating (prefer impressions; else clicks; else none)
    if col_impr and col_impr in work.columns:
        work = work[work[col_impr].fillna(0) >= min_impr].copy()
        gate_desc = f"≥{min_impr} impressions"
    elif col_clicks and col_clicks in work.columns:
        work = work[work[col_clicks].fillna(0) >= min_clicks].copy()
        gate_desc = f"≥{min_clicks} clicks"
    else:
        gate_desc = "no volume gating"
    if work.empty:
        return f"<p><em>No underperformers above volume thresholds ({gate_desc}).</em></p>", None

    # Deltas
    work["roas_delta"] = work[col_roas] - work[col_roas_base]
    if col_ctr and col_ctr_base:
        work["ctr_delta"] = work[col_ctr] - work[col_ctr_base]
    else:
        work["ctr_delta"] = np.nan

    # Significance labels (if p-values exist)
    if col_p_roas and col_p_roas in work.columns:
        work["sig_roas"] = (work[col_p_roas] < alpha).map({True: "sig", False: "ns"})
    else:
        work["sig_roas"] = "n/a"
    if col_p_ctr and col_p_ctr in work.columns:
        work["sig_ctr"] = (work[col_p_ctr] < alpha).map({True: "sig", False: "ns"})
    else:
        work["sig_ctr"] = "n/a"

    # Scoring: spend > clicks > impressions > delta-only
    if col_spend and col_spend in work.columns:
        score_base = work[col_spend].fillna(0)
    elif col_clicks and col_clicks in work.columns:
        score_base = work[col_clicks].fillna(0)
    elif col_impr and col_impr in work.columns:
        score_base = work[col_impr].fillna(0)
    else:
        score_base = pd.Series(0, index=work.index)

    neg = (-work["roas_delta"].fillna(0)).clip(lower=0)
    sig_boost = (work.get("sig_roas", "n/a") == "sig").astype(int) * 0.25
    work["bad_score"] = (score_base.rank(pct=True) * 0.60) + (neg.rank(pct=True) * 0.40) + sig_boost

    # Pick underperformers
    mask = work["roas_delta"] < 0
    if col_roas_above and col_roas_above in work.columns:
        # include any rows flagged as not above avg, if present
        mask = mask | (work[col_roas_above] == False)
    underperf = work[mask].copy()

    if underperf.empty:
        return f"<p><em>No underperformers matched filters ({gate_desc}).</em></p>", None

    # 2) DEDUP FIX: keep one row per (cluster, brand), the worst (highest) bad_score
    underperf = underperf.sort_values(["bad_score"], ascending=False)
    dedup_keys = [k for k in [col_cluster, col_brand] if k]
    underperf = underperf.drop_duplicates(subset=dedup_keys, keep="first")

    # Limit to top_n after de-dupe
    underperf = underperf.head(top_n)

    # Compact view
    show_cols = [col_cluster, col_brand, col_roas, col_roas_base, "roas_delta"]
    for c in [col_spend, col_clicks, col_impr]:
        if c and c in underperf.columns and c not in show_cols:
            show_cols.insert(2, c)
    if col_ctr and col_ctr_base:
        for c in [col_ctr, col_ctr_base, "ctr_delta"]:
            if c in underperf.columns and c not in show_cols:
                show_cols.append(c)
    if col_is_above and col_is_above in underperf.columns: show_cols.append(col_is_above)
    if col_roas_above and col_roas_above in underperf.columns: show_cols.append(col_roas_above)
    if "sig_roas" in underperf.columns: show_cols.append("sig_roas")
    if "sig_ctr" in underperf.columns: show_cols.append("sig_ctr")

    small = underperf[[c for c in show_cols if c in underperf.columns]].copy()

    # Rename & format
    rename = {
        col_cluster: "Cluster",
        col_brand: "Brand",
        col_impr: "Impr (win)" if col_impr else None,
        col_clicks: "Clicks (win)" if col_clicks else None,
        col_spend: "Spend (win)" if col_spend else None,
        col_roas: "ROAS (win)",
        col_roas_base: "ROAS Baseline",
        "roas_delta": "Δ ROAS",
        col_ctr: "CTR (win)" if col_ctr else None,
        col_ctr_base: "CTR Baseline" if col_ctr_base else None,
        "ctr_delta": "Δ CTR" if "ctr_delta" in small.columns else None,
        "sig_roas": "Sig(ROAS)" if "sig_roas" in small.columns else None,
        "sig_ctr": "Sig(CTR)" if "sig_ctr" in small.columns else None,
        col_roas_above: "ROAS Above Avg?" if col_roas_above else None,
        col_is_above: "Overall Above Avg?" if col_is_above else None,
    }
    rename = {k: v for k, v in rename.items() if k in small.columns and v}
    small = small.rename(columns=rename)

    def _fmt_pct_val(x):
        try:
            if pd.isna(x): return ""
            return f"{float(x):.2%}"
        except Exception:
            return ""
    def _fmt_2(x):
        try:
            if pd.isna(x): return ""
            return f"{float(x):,.2f}"
        except Exception:
            return ""
    for c in list(small.columns):
        if "CTR" in c:
            small[c] = pd.to_numeric(small[c], errors="coerce").apply(_fmt_pct_val)
        elif "ROAS" in c or c.startswith("Δ "):
            small[c] = pd.to_numeric(small[c], errors="coerce").apply(_fmt_2)
        elif "Spend" in c:
            small[c] = pd.to_numeric(small[c], errors="coerce").apply(lambda v: "" if pd.isna(v) else f"${v:,.0f}")

    # 3) Final safety: drop exact duplicate rows if any remain
    small = small.drop_duplicates()

    # Save CSV & render HTML
    csv_path = output_dir / "underperforming_clusters.csv"
    try:
        small.to_csv(csv_path, index=False)
    except Exception as e:
        logger.warning(f"Underperformers: failed to write CSV {csv_path}: {e}")
        csv_path = None

    html_table = small.to_html(index=False, escape=False)
    html_note = f"<p>Gate: {gate_desc}. Ranking: spend/click/impression-weighted negative ΔROAS (sig bonus if available).</p>"
    return f"{html_note}\n{html_table}", csv_path

def create_cluster_summary_data(clustered_df: pd.DataFrame, performance_df: pd.DataFrame):
    """
    Summaries per cluster: sample queries + performance aggregates.
    Requires clustered_df with ['cluster_id','normalized_query'].
    """
    cluster_summary: Dict[int, Dict[str, Any]] = {}
    if clustered_df is None or clustered_df.empty:
        return cluster_summary

    if "cluster_id" in clustered_df.columns and "normalized_query" in clustered_df.columns:
        counts = clustered_df.groupby("cluster_id").size().to_dict()
        for cid in clustered_df["cluster_id"].dropna().unique():
            sample_queries = (clustered_df.loc[clustered_df["cluster_id"] == cid, "normalized_query"]
                              .dropna().head(5).tolist())
            cluster_summary[int(cid)] = {
                "count": int(counts.get(cid, 0)),
                "sample_queries": sample_queries,
            }

    if performance_df is not None and isinstance(performance_df, pd.DataFrame) and not performance_df.empty:
        if {"cluster_id", "ctr", "roas"}.issubset(performance_df.columns):
            agg = (performance_df.groupby("cluster_id", as_index=True)
                               .agg(ctr=("ctr", "mean"),
                                    roas=("roas", "mean"),
                                    brand_code=("brand_code", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"),
                                    source=("source", lambda x: x.mode().iloc[0] if "source" in performance_df.columns and not x.mode().empty else None)))
            for cid, row in agg.iterrows():
                cid_int = int(cid)
                if cid_int not in cluster_summary:
                    cluster_summary[cid_int] = {}
                cluster_summary[cid_int].update({
                    "avg_ctr": row.get("ctr"),
                    "avg_roas": row.get("roas"),
                    "brand_code": row.get("brand_code"),
                    "source": row.get("source"),
                })
    return cluster_summary

def generate_report(
    reports_dir: Path,
    plots_dir: Path,
    report_data: Dict[str, Any],
    performance_df: pd.DataFrame,
    ads_df: pd.DataFrame,
    cluster_data: Dict[int, Any],
    vector_store: Optional[object] = None,
    args=None
):
    """
    Generates an HTML report. Robust to partial/missing inputs.
    """
    logger.info("Generating weekly report...")
    reports_dir.mkdir(exist_ok=True, parents=True)
    plots_dir.mkdir(exist_ok=True, parents=True)

    if not isinstance(report_data, dict):
        logger.warning(f"report_data expected dict; got {type(report_data).__name__}. Using empty dict.")
        report_data = {}

    timestamp = datetime.now().strftime("%Y%m%d")
    report_html_path = reports_dir / f"weekly_report_{timestamp}.html"

    # 1) Visualizations
    create_enhanced_visualizations(performance_df, plots_dir, timestamp)

    # 2) Top clusters table (with safe fallbacks)
    top_clusters_html = ""
    try:
        has_metrics = (
            isinstance(performance_df, pd.DataFrame)
            and not performance_df.empty
            and {"cluster_id", "ctr", "roas"}.issubset(performance_df.columns)
        )
        if has_metrics:
            clean_perf = performance_df.dropna(subset=["ctr", "roas"])
            if not clean_perf.empty:
                top_clusters = (clean_perf.groupby("cluster_id", as_index=False)
                                .agg(ctr=("ctr", "mean"),
                                     roas=("roas", "mean"),
                                     brand_code=("brand_code", lambda x: x.mode().iloc[0] if not x.mode().empty else "unknown"))
                                .sort_values("roas", ascending=False)
                                .head(5))
                for _, row in top_clusters.iterrows():
                    cluster_id = int(row["cluster_id"])
                    cluster_ads = 0
                    if isinstance(ads_df, pd.DataFrame) and not ads_df.empty and "cluster_id" in ads_df.columns:
                        cluster_ads = int((ads_df["cluster_id"] == cluster_id).sum())

                    # Prefer sample from cluster_data; fallback to ads_df.sample_queries
                    sample_query = ""
                    sample_queries = (cluster_data.get(cluster_id, {}) or {}).get("sample_queries", [])
                    if (not sample_queries) and isinstance(ads_df, pd.DataFrame) and not ads_df.empty:
                        s = ads_df.loc[ads_df["cluster_id"] == cluster_id, "sample_queries"]
                        if not s.empty and isinstance(s.iloc[0], str) and s.iloc[0].strip():
                            sample_queries = [q.strip() for q in s.iloc[0].split(";") if q.strip()]

                    if sample_queries:
                        sample_query = f'<small>e.g., "{html.escape(sample_queries[0])}"</small>'

                    top_clusters_html += f"""
                    <tr>
                        <td>{cluster_id}</td>
                        <td>{html.escape(str(row['brand_code']))}</td>
                        <td>{_fmt_pct(row.get('ctr'))}</td>
                        <td>{_fmt_roas(row.get('roas'))}</td>
                        <td>{cluster_ads} ads</td>
                        <td>{sample_query}</td>
                    </tr>
                    """
            else:
                top_clusters_html = "<tr><td colspan='6'>Insufficient performance data available</td></tr>"
        else:
            top_clusters_html = "<tr><td colspan='6'>Performance metrics unavailable</td></tr>"
    except Exception as e:
        logger.error(f"Error calculating top clusters: {e}", exc_info=True)
        top_clusters_html = "<tr><td colspan='6'>Error processing cluster data</td></tr>"

    # 3) Ad recommendations (robust title selection + cluster metrics)
    ad_recs_html = ""
    try:
        ad_recs_df = ads_df.copy() if isinstance(ads_df, pd.DataFrame) else pd.DataFrame()
        if not ad_recs_df.empty:
            if "cluster_id" in ad_recs_df.columns:
                ad_recs_df["cluster_id"] = pd.to_numeric(ad_recs_df["cluster_id"], errors="coerce").fillna(-1).astype(int)

            grouped_ads = ad_recs_df.drop_duplicates(subset=["cluster_id", "brand_code"], keep="first")

            for _, row in grouped_ads.head(10).iterrows():
                # title priority: headlines (joined) -> headline_1_full -> headline_1 -> ad_group_name
                headlines_val = str(row.get("headlines", "") or "").strip()
                first_headline = ""
                if headlines_val:
                    parts = [p.strip() for p in re.split(r"[;,]", headlines_val) if p.strip()]
                    if parts:
                        first_headline = parts[0]
                else:
                    first_headline = ""

                title = (
                    first_headline
                    or str(row.get("headline_1_full", "") or "").strip()
                    or str(row.get("headline_1", "") or "").strip()
                    or str(row.get("ad_group_name", "") or "").strip()
                    or "Ad Recommendation"
                )

                # updated per your note: use descriptions_full if available
                description = html.escape(str(row.get("descriptions_full") or row.get("description") or ""))

                brand = html.escape(str(row.get("brand_code", "unknown")))
                cluster = int(row.get("cluster_id", -1))

                sample_query = ""
                if cluster in cluster_data and cluster_data[cluster].get("sample_queries"):
                    sample_query = f"<p class='sample-query'>Top search query: <i>\"{html.escape(cluster_data[cluster]['sample_queries'][0])}\"</i></p>"
                elif isinstance(row.get("sample_queries"), str) and row.get("sample_queries").strip():
                    q = row["sample_queries"].split(";")[0].strip()
                    sample_query = f"<p class='sample-query'>Top search query: <i>\"{html.escape(q)}\"</i></p>"

                cluster_metrics = ""
                if cluster in cluster_data and ("avg_ctr" in cluster_data[cluster] or "avg_roas" in cluster_data[cluster]):
                    avg_ctr = cluster_data[cluster].get("avg_ctr", np.nan)
                    avg_roas = cluster_data[cluster].get("avg_roas", np.nan)
                    parts = []
                    if pd.notna(avg_ctr): parts.append(f"CTR: {_fmt_pct(avg_ctr)}")
                    if pd.notna(avg_roas): parts.append(f"ROAS: {_fmt_roas(avg_roas)}")
                    if parts:
                        cluster_metrics = f"<p class='metrics'>{' | '.join(parts)}</p>"

                ad_recs_html += f"""
                <div class="ad-recommendation">
                    <h3 class="headline">{html.escape(title)}</h3>
                    <p class="description">{description}</p>
                    {sample_query}
                    {cluster_metrics}
                    <p class="metadata"><strong>Brand:</strong> {brand} | <strong>Cluster ID:</strong> {cluster}</p>
                </div>
                """
        else:
            ad_recs_html = "<div class='ad-recommendation'><p>No ad recommendations available.</p></div>"
    except Exception as e:
        logger.error(f"Error generating ad recommendations: {e}", exc_info=True)
        ad_recs_html = "<div class='ad-recommendation'><p>Error generating ad recommendations</p></div>"

    # 4) Underperforming clusters section
    # Resolve output/run directories for artifact loading and CSV writing
    out_dir = reports_dir.parent / "output"
    run_dir = None
    if isinstance(args, dict):
        rd = args.get("run_dir")
        if rd:
            run_dir = Path(rd)

    include_bad = True if not isinstance(args, dict) else bool(args.get("include_bad_clusters", True))
    bad_top_n = 15 if not isinstance(args, dict) else int(args.get("bad_top_n", 15))
    min_impr = 500 if not isinstance(args, dict) else int(args.get("min_impr", 500))
    min_clicks = 25 if not isinstance(args, dict) else int(args.get("min_clicks", 25))
    alpha = 0.05 if not isinstance(args, dict) else float(args.get("alpha", 0.05))

    underperf_html = "<p><em>Underperformers not requested.</em></p>"
    underperf_csv_path = None

    if include_bad:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            underperf_html, underperf_csv_path = _build_underperformers_section(
                output_dir=out_dir,
                run_dir=run_dir,
                top_n=bad_top_n,
                min_impr=min_impr,
                min_clicks=min_clicks,
                alpha=alpha,
            )
        except Exception as e:
            logger.error(f"Error creating underperformers section: {e}", exc_info=True)
            underperf_html = "<p><em>Error generating underperformers section.</em></p>"

    # 5) Construct HTML
    template = _get_html_report_template()
    now = datetime.now()
    html_doc = template.replace("{{date_str}}", now.strftime("%B %d, %Y"))
    html_doc = html_doc.replace("{{start_date}}", (now - timedelta(days=7)).strftime("%B %d"))
    html_doc = html_doc.replace("{{end_date}}", now.strftime("%B %d, %Y"))

    metrics = report_data.get("metrics", {}) if isinstance(report_data.get("metrics", {}), dict) else {}
    total_ads = int(metrics.get("total_ads", len(ads_df) if isinstance(ads_df, pd.DataFrame) else 0))

    unique_clusters = (
        int(metrics.get("unique_clusters", 0))
        if "unique_clusters" in metrics
        else (int(performance_df["cluster_id"].nunique()) if isinstance(performance_df, pd.DataFrame) and "cluster_id" in performance_df.columns else 0)
    )

    avg_ctr_val = metrics.get("avg_ctr")
    avg_roas_val = metrics.get("avg_roas")
    if avg_ctr_val is None and isinstance(performance_df, pd.DataFrame) and "ctr" in performance_df.columns:
        avg_ctr_val = pd.to_numeric(performance_df["ctr"], errors="coerce").mean()
    if avg_roas_val is None and isinstance(performance_df, pd.DataFrame) and "roas" in performance_df.columns:
        avg_roas_val = pd.to_numeric(performance_df["roas"], errors="coerce").mean()

    html_doc = html_doc.replace("{{total_ads}}", f"{total_ads}")
    html_doc = html_doc.replace("{{unique_clusters}}", f"{unique_clusters}")
    html_doc = html_doc.replace("{{avg_ctr}}", _fmt_pct(avg_ctr_val))
    html_doc = html_doc.replace("{{avg_roas}}", _fmt_roas(avg_roas_val))

    # Optimal K: accept provided value; otherwise infer from performance_df
    optimal_k = metrics.get("optimal_clusters")
    if (optimal_k in (None, "", "N/A")) and isinstance(performance_df, pd.DataFrame) and "cluster_id" in performance_df.columns:
        try:
            optimal_k = int(pd.Series(performance_df["cluster_id"]).nunique())
        except Exception:
            optimal_k = "N/A"
    html_doc = html_doc.replace("{{optimal_k}}", str(optimal_k if optimal_k not in (None, "", "nan") else "N/A"))

    # Plots
    html_doc = html_doc.replace("{{ctr_plot}}", f"../plots/ctr_distribution_{timestamp}.png")
    html_doc = html_doc.replace("{{roas_plot}}", f"../plots/roas_distribution_{timestamp}.png")
    html_doc = html_doc.replace("{{brand_comparison_plot}}", f"../plots/brand_performance_{timestamp}.png")

    # Sections
    html_doc = html_doc.replace("{{top_clusters_html}}", top_clusters_html)
    html_doc = html_doc.replace("{{underperf_html}}", underperf_html)
    html_doc = html_doc.replace("{{ad_recs_html}}", ad_recs_html)

    # Other dynamic fields
    data_source = metrics.get("data_source", "Snowflake: CORE.SANDBOX.JOINED_GSC_ADS")
    data_updated = metrics.get("data_updated", now.strftime("%Y-%m-%d %H:%M"))
    html_doc = html_doc.replace("{{data_source}}", html.escape(str(data_source)))
    html_doc = html_doc.replace("{{data_updated}}", html.escape(str(data_updated)))

    # Clustering flag: accept provided; otherwise infer from unique_clusters
    clustering_applied = bool(metrics.get("clustering_applied"))
    if not clustering_applied:
        clustering_applied = (unique_clusters or 0) > 1
    html_doc = html_doc.replace(
        "{{clustering_flag}}",
        "Clustering applied" if clustering_applied else "Clustering not applied"
    )

    # Optional links and download buttons
    csv_link = metrics.get("csv_link")
    enriched_link = metrics.get("enriched_link")

    # Add underperformers button if CSV exists
    underperf_link_html = ""
    if underperf_csv_path and underperf_csv_path.exists():
        # the report sits in reports/, so relative link to ../output/...
        underperf_link_html = f'<a href="../output/{html.escape(underperf_csv_path.name)}" class="btn btn-secondary" target="_blank">Download Underperformers CSV</a>'

    download_report_html = """
        <a href="#" class="btn" onclick="window.print(); return false;">Download Report as PDF</a>
        <a href="../output/llm_ad_recommendations.csv" class="btn btn-secondary" target="_blank">Download Full Report</a>
    """

    html_doc = html_doc.replace("{{csv_link_html}}",
        f'<a href="{html.escape(csv_link)}" class="btn" target="_blank">Download All Ad Recommendations (CSV)</a>' if csv_link else "")
    html_doc = html_doc.replace("{{enriched_link_html}}",
        f'<a href="{html.escape(enriched_link)}" class="btn btn-secondary" target="_blank">View Enriched Cluster Data</a>' if enriched_link else "")
    html_doc = html_doc.replace("{{underperf_link_html}}", underperf_link_html)
    html_doc = html_doc.replace("{{download_report_html}}", download_report_html)

    html_doc = html_doc.replace("{{generation_timestamp}}", now.strftime("%Y-%m-%d %H:%M"))

    with open(report_html_path, "w", encoding="utf-8") as f:
        f.write(html_doc)

    logger.info(f"Report saved to {report_html_path}")
    return report_html_path

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # quick local smoke test
    mock_ads_df = pd.DataFrame({
        "ad_group_name": ["AG 1", "AG 2", "AG 3"],
        "headline_1": ["Headline A", "H1", "Only One"],
        "description": ["Ad Description 1", "Ad Description 2", "Ad Description 3"],
        "brand_code": ["1md", "lc", "1md"],
        "cluster_id": [0, 1, 0],
        "sample_queries": ["vitamin d; k2", "omega; fish oil", "probiotics; gut"]
    })
    mock_performance_df = pd.DataFrame({
        "cluster_id": [0, 1, 2],
        "brand_code": ["1md", "lc", "1md"],
        "ctr": [0.03, 0.05, 0.02],
        "roas": [3.5, 4.2, 1.8],
        "source": ["ads", "ads", "ads"]
    })
    mock_clustered_df = pd.DataFrame({
        "cluster_id": [0, 0, 1, 1, 2, 2],
        "normalized_query": ["query a", "query b", "query c", "query d", "query e", "query f"]
    })
    mock_cluster_data = create_cluster_summary_data(mock_clustered_df, mock_performance_df)
    mock_report_data = {
        "metrics": {
            "total_ads": len(mock_ads_df),
            "unique_clusters": mock_performance_df["cluster_id"].nunique(),
            "avg_ctr": mock_performance_df["ctr"].mean(),
            "avg_roas": mock_performance_df["roas"].mean(),
            "optimal_clusters": 3,
            "clustering_applied": True,
            "data_source": "Mock Data",
            "data_updated": datetime.now().strftime("%Y-%m-%d %H:%M")
        }
    }
    reports_dir = Path("reports")
    plots_dir = Path("plots")
    generate_report(
        reports_dir=reports_dir,
        plots_dir=plots_dir,
        report_data=mock_report_data,
        performance_df=mock_performance_df,
        ads_df=mock_ads_df,
        cluster_data=mock_cluster_data,
        vector_store=None,
        args={"include_bad_clusters": True}
    )
