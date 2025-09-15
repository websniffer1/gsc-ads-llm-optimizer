# src/llm_generate_ads.py
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import json
import re
import math
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd

# Optional: progress bar if available (safe fallback)
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **kwargs): return x  # noop

# LangChain models (both optional)
try:
    from langchain_core.messages import HumanMessage
except Exception:
    HumanMessage = None

try:
    from langchain_anthropic import ChatAnthropic
except Exception:
    ChatAnthropic = None

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except Exception:
    ChatGoogleGenerativeAI = None


# --------------------------
# API keys + S3 options loader
# --------------------------
def load_api_keys():
    import toml
    config_path = Path(__file__).parent.parent / "connections.toml"
    if not config_path.exists():
        return None, None
    config = toml.load(config_path)
    return (
        config.get("claude", {}).get("api_key"),
        config.get("gemini", {}).get("api_key2"),
    )

def _aws_storage_options_from_connections() -> dict:
    """
    Read optional AWS creds from connections.toml [s3] or env.
    Returns dict suitable for pandas/fsspec 'storage_options'.
    """
    opts: dict = {}
    key = None
    secret = None
    token = None
    region = None
    try:
        import toml
        cfg_path = Path(__file__).parent.parent / "connections.toml"
        if cfg_path.exists():
            cfg = toml.load(cfg_path)
            s3 = cfg.get("s3", {}) or {}
            key = s3.get("aws_access_key_id")
            secret = s3.get("aws_secret_access_key")
            token = s3.get("aws_session_token")
            region = s3.get("region")
    except Exception:
        pass

    key = key or os.getenv("AWS_ACCESS_KEY_ID")
    secret = secret or os.getenv("AWS_SECRET_ACCESS_KEY")
    token = token or os.getenv("AWS_SESSION_TOKEN")
    region = region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")

    if key and secret:
        opts["key"] = key
        opts["secret"] = secret
        if token:
            opts["token"] = token
    if region:
        opts.setdefault("client_kwargs", {})["region_name"] = region
    return opts

import os
import re as _re

def _is_s3_url(p: str | Path) -> bool:
    s = str(p)
    return s.lower().startswith(("s3://", "s3a://"))

def _normalize_s3_url(p: str | Path) -> str:
    s = str(p).replace("\\", "/")
    s = _re.sub(r"^s3:/*", "s3://", s, flags=_re.IGNORECASE)
    return s

_claude_key, _gemini_key = load_api_keys()

_claude = (
    ChatAnthropic(model="claude-3-haiku-20240307", anthropic_api_key=_claude_key)
    if (_claude_key and ChatAnthropic) else None
)
_gemini = (
    ChatGoogleGenerativeAI(model="gemini-pro", google_api_key=_gemini_key)
    if (_gemini_key and ChatGoogleGenerativeAI) else None
)


# --------------------------
# Utilities
# --------------------------

LLM_TIMEOUT_SEC = float(os.getenv("ADGEN_LLM_TIMEOUT", "10"))
LLM_ENABLED = os.getenv("ADGEN_LLM", "on").lower() not in {"0","off","false"}

def _call_llm_safe(prompt: str) -> Optional[dict]:
    if not LLM_ENABLED:
        return None
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_call_llm, prompt)
            return fut.result(timeout=LLM_TIMEOUT_SEC)
    except FuturesTimeout:
        return None
    except Exception:
        return None
 
def _read_any(p: Path | str) -> pd.DataFrame:
    """
    S3- and CSV/Parquet-aware reader. Uses s3fs if needed.
    """
    s = str(p)
    storage_options = _aws_storage_options_from_connections()
    if _is_s3_url(s):
        s = _normalize_s3_url(s)
        if s.lower().endswith(".parquet"):
            return pd.read_parquet(s, storage_options=storage_options)
        return pd.read_csv(s, storage_options=storage_options)
    # local
    if s.lower().endswith(".parquet"):
        return pd.read_parquet(s)
    return pd.read_csv(s)

def _clean_queries(queries, max_queries=100) -> List[str]:
    uniq = list(dict.fromkeys(
        q.strip().lower()
        for q in queries
        if isinstance(q, str) and q.strip()
    ))
    return uniq[:max_queries]

def _brand_tokens(brand_code: Optional[str]) -> set[str]:
    if not brand_code:
        return set()
    s = str(brand_code).strip()
    toks = {s, s.lower()}
    toks.update(s.lower().replace("_", " ").split())
    return {t for t in toks if len(t) > 1}

def _strip_branded(queries: List[str], tokens: set[str]) -> List[str]:
    if not tokens:
        return queries
    out = []
    for q in queries:
        ql = q.lower()
        if not any(t in ql for t in tokens):
            out.append(q)
    return out

def _mode_or_default(s: pd.Series, default: str = "unknown") -> str:
    s = s.dropna()
    if not s.empty:
        m = s.mode()
        if not m.empty:
            return str(m.iloc[0])
        return str(s.iloc[0])
    return default

def _soft_clip(s: str, max_len: int) -> str:
    s = (s or "").strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    sp = cut.rfind(" ")
    return (cut if sp < 10 else cut[:sp]).rstrip()


# --------------------------
# Prompting
# --------------------------
def _brand_tone(brand_code: str) -> str:
    return {
        "1md": "authoritative, clinical, empathetic, direct-response",
        "lc": "approachable authority, clinical clarity, wellness empathy",
        "tru": "luxurious, empowering, self-care focused",
        "ee": "direct, energetic, results-driven",
    }.get(str(brand_code).lower(), "professional and clear")

def _build_prompt(
    queries: List[str],
    brand_code: str,
    ctr: float | None,
    roas: float | None,
    ctr_flag: str | None,
    roas_flag: str | None,
) -> str:
    tone = _brand_tone(brand_code)
    formatted = "\n".join(f"- {q}" for q in queries[:50])
    ctr_percent = (ctr or 0.0) * 100.0

    perf_insights = []
    if (ctr_flag or "unknown") == "high":
        perf_insights.append("- Strong CTR performance — emphasize what's working")
    elif (ctr_flag or "unknown") == "low":
        perf_insights.append("- Low CTR — write punchier headlines & explicit value")
    else:
        perf_insights.append("- Average CTR — test new angles while keeping what works")

    if (roas_flag or "unknown") == "high":
        perf_insights.append("- Excellent ROAS — lean into premium value & proof")
    elif (roas_flag or "unknown") == "low":
        perf_insights.append("- Low ROAS — emphasize urgency, offers, and outcomes")
    else:
        perf_insights.append("- Average ROAS — balance value with clear CTAs")

    return f"""
You are a senior Google Ads mediabuyer creating ad copy for a health & wellness brand.

Brand: {str(brand_code).upper()}
Brand Voice: {tone}

Historical Performance (cluster-level):
- CTR: {ctr_percent:.2f}% ({(ctr_flag or 'unknown')})
- ROAS: {(roas or 0.0):.2f}x ({(roas_flag or 'unknown')})

Performance Insights:
{chr(10).join(perf_insights)}

Search Queries ({len(queries)} total, first 50):
{formatted}

Create ad copy that:
1) Aligns with the search intent in these queries
2) Uses the brand voice consistently
3) Improves historical metrics (higher CTR, sustainable ROAS)
4) Includes relevant keywords where natural

Respond ONLY with a compact JSON object:
{{
  "ad_group_name": "string",
  "headlines": ["string1","string2","string3"],
  "description": "string (<=80 chars)",
  "negatives": ["string1","string2"]
}}
""".strip()

def _extract_json(text: str):
    if not isinstance(text, str):
        return None
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def _call_llm(prompt: str) -> Optional[dict]:
    if HumanMessage is None:
        return None
    msg = HumanMessage(content=prompt)

    # Claude first
    if _claude:
        try:
            resp = _claude.invoke([msg])
            parsed = _extract_json(getattr(resp, "content", ""))
            if parsed:
                return parsed
        except Exception:
            pass

    # Gemini fallback
    if _gemini:
        try:
            resp = _gemini.invoke([msg])
            parsed = _extract_json(getattr(resp, "content", ""))
            if parsed:
                return parsed
        except Exception:
            pass

    return None


# --------------------------
# Ranking & selection
# --------------------------
def _rank_clusters(summary: pd.DataFrame, top_n: int) -> pd.DataFrame:
    s = summary.copy()
    s.columns = s.columns.str.lower()

    if "perf_score" in s.columns:
        s = s.sort_values(["is_above_avg", "perf_score"], ascending=[False, False])
    elif {"ctr_lift", "roas_lift"}.issubset(s.columns):
        s = s.sort_values(["is_above_avg", "ctr_lift", "roas_lift"], ascending=[False, False, False])
    elif "avg_ctr" in s.columns:
        s = s.sort_values(["is_above_avg", "avg_ctr"], ascending=[False, False])
    else:
        s = s.sort_values("cluster_id", ascending=True)

    return s.head(int(top_n))


def _seed_queries_by_cluster(clu: pd.DataFrame, max_queries_per_cluster: int) -> Dict[int, List[str]]:
    df = clu.copy()
    df.columns = df.columns.str.lower()

    # prefer ads if available
    if "source" in df.columns:
        df = df[df["source"].astype(str).str.lower() == "ads"]

    qcol = "normalized_query" if "normalized_query" in df.columns else ("query" if "query" in df.columns else None)
    if qcol is None or "cluster_id" not in df.columns:
        return {}

    out: Dict[int, List[str]] = {}
    for cid, grp in df.groupby("cluster_id"):
        qs = _clean_queries(grp[qcol].dropna().tolist(), max_queries=max_queries_per_cluster)
        out[int(cid)] = qs
    return out


# --------------------------
# Offline fallback ad
# --------------------------
def _fallback_ad(brand_code: str, queries: List[str]) -> dict:
    seed = (queries[0] if queries else "wellness")
    brand_uc = str(brand_code).upper()
    h1 = f"{brand_uc}: {seed.title()} Solutions"[:30]
    h2 = f"{seed.title()} by {brand_uc}"[:30]
    desc = f"Explore {seed} with {brand_uc}. Trusted quality, fast shipping."[:80]
    return {
        "ad_group_name": f"{brand_uc} - {seed[:40]}",
        "headlines": [h1, h2, f"Shop {brand_uc} — {seed.title()}"[:30]],
        "description": desc,
        "negatives": ["free", "jobs"]
    }


# --------------------------
# Public API
# --------------------------
BRAND_LANDING = {
    "1md": "https://1md.org/",
    "lc": "https://weliveconscious.com/",
    "tru": "https://trualchemyskin.com/",
    "ee": "https://essentialelementsnutrition.com/",
}

def generate_ads_for_clusters(
    *,
    cluster_summary_path: Path | str,
    clusters_path: Path | str,
    top_n: int = 50,
    max_queries_per_cluster: int = 100,
    exclude_branded: bool = False,
    brands: list[str] | None = None,
    sources: list[str] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Selects top clusters by performance and generates ad suggestions.

    Returns:
      ads_df: rows with columns
        ['cluster_id','brand_code','ad_group_name','headline_1','headline_2',
         'descriptions_full','headline_1_full','headline_2_full',
         'negatives','final_url','path1','path2','sample_queries',
         'ctr','roas','ctr_flag','roas_flag']
      rejected_df: rows with ['cluster_id','reason']
    """
    # Load inputs (S3-aware)
    summary = _read_any(cluster_summary_path)
    clusters = _read_any(clusters_path)

    summary.columns = summary.columns.str.lower()
    clusters.columns = clusters.columns.str.lower()

    # Ensure required cols
    if "cluster_id" not in summary.columns:
        raise KeyError("cluster_summary is missing 'cluster_id'")
    if "cluster_id" not in clusters.columns:
        raise KeyError("clusters file is missing 'cluster_id'")

    # Optional filters
    if brands:
        bset = {b.lower() for b in brands}
        if "brand_code" in summary.columns:
            summary = summary[summary["brand_code"].astype(str).str.lower().isin(bset)]
        if "brand_code" in clusters.columns:
            clusters = clusters[clusters["brand_code"].astype(str).str.lower().isin(bset)]

    if sources:
        sset = {s.lower() for s in sources}
        if "source" in summary.columns:
            summary = summary[summary["source"].astype(str).str.lower().isin(sset)]
        if "source" in clusters.columns:
            clusters = clusters[clusters["source"].astype(str).str.lower().isin(sset)]

    # Seed queries per cluster
    seed_map = _seed_queries_by_cluster(clusters, max_queries_per_cluster=max_queries_per_cluster)

    # Pick top clusters
    ranked = _rank_clusters(summary, top_n=top_n)

    # Iterate cluster + brand pairs if present
    pair_cols = ["cluster_id"]
    if "brand_code" in ranked.columns:
        pair_cols.append("brand_code")
    pairs = ranked[pair_cols].drop_duplicates()

    ads_rows: List[dict] = []
    rejected_rows: List[dict] = []

    for _, row in tqdm(pairs.iterrows(), total=len(pairs), desc="Ad generation"):
        cid = int(row["cluster_id"])
        brand_code = str(row["brand_code"]) if "brand_code" in row and pd.notna(row["brand_code"]) else None

        queries = seed_map.get(cid, [])
        if exclude_branded and brand_code:
            queries = _strip_branded(queries, _brand_tokens(brand_code))

        if not queries:
            rejected_rows.append({"cluster_id": cid, "reason": "no-queries"})
            continue

        # Pull metrics for prompt (robust to missing cols)
        sub = ranked[ranked["cluster_id"] == cid]
        if brand_code and "brand_code" in ranked.columns:
            sub = sub[sub["brand_code"].astype(str) == brand_code]

        avg_ctr = float(sub["avg_ctr"].iloc[0]) if "avg_ctr" in sub.columns and not sub["avg_ctr"].isna().all() else math.nan
        avg_roas = float(sub["avg_roas"].iloc[0]) if "avg_roas" in sub.columns and not sub["avg_roas"].isna().all() else math.nan

        # Heuristic flags from lifts/baselines if available
        ctr_flag = "unknown"
        roas_flag = "unknown"
        if {"ctr_lift", "ctr_baseline"}.issubset(sub.columns):
            ctr_flag = "high" if sub["ctr_lift"].iloc[0] > 0 else ("low" if sub["ctr_lift"].iloc[0] < 0 else "medium")
        if {"roas_lift", "roas_baseline"}.issubset(sub.columns):
            roas_flag = "high" if sub["roas_lift"].iloc[0] > 0 else ("low" if sub["roas_lift"].iloc[0] < 0 else "medium")

        # Build prompt and call LLM (with offline fallback)
        prompt = _build_prompt(queries, brand_code or "brand", avg_ctr if not math.isnan(avg_ctr) else 0.0, avg_roas if not math.isnan(avg_roas) else 0.0, ctr_flag, roas_flag)
        result = _call_llm_safe(prompt) or _fallback_ad(brand_code or "brand", queries)

        # Normalize to standard columns
        ad_group_name = str(result.get("ad_group_name", f"{(brand_code or 'Brand').upper()} - Cluster {cid}"))[:80]
        headlines = result.get("headlines", [])
        h1_full = str(headlines[0]) if len(headlines) > 0 else f"{(brand_code or 'Brand').upper()} — Official"
        h2_full = str(headlines[1]) if len(headlines) > 1 else "Shop Today"
        desc_full = str(result.get("description", ""))

        headline_1 = _soft_clip(h1_full, 30)
        headline_2 = _soft_clip(h2_full, 30)
        # Produce only the full description; pipeline will keep 'descriptions_full'
        descriptions_full = _soft_clip(desc_full, 90)

        negatives = result.get("negatives", [])
        negatives_str = "; ".join(map(str, negatives)) if isinstance(negatives, list) else str(negatives)

        # Display paths (cosmetic), 15 chars each
        import re as rx
        path1 = rx.sub(r"[^a-z0-9-]", "", (queries[0] if queries else "shop").lower().replace(" ", "-"))[:15]
        path2 = rx.sub(r"[^a-z0-9-]", "", (queries[1] if len(queries) > 1 else "best-sellers").lower().replace(" ", "-"))[:15]

        # Final URL (real landing). Use brand home unless you have per-cluster mapping.
        base_url = BRAND_LANDING.get((brand_code or "").lower(), "https://example.com/")
        final_url = base_url

        ads_rows.append({
            "cluster_id": cid,
            "brand_code": brand_code,
            "ad_group_name": ad_group_name,
            "headline_1": headline_1,
            "headline_2": headline_2,
            "descriptions_full": descriptions_full,
            "headline_1_full": h1_full,
            "headline_2_full": h2_full,
            "negatives": negatives_str,
            "final_url": final_url,
            "path1": path1,
            "path2": path2,
            "sample_queries": "; ".join(queries[:5]),
            "ctr": avg_ctr,      # may be NaN when unknown
            "roas": avg_roas,    # may be NaN when unknown
            "ctr_flag": ctr_flag,
            "roas_flag": roas_flag,
        })

    ads_df = pd.DataFrame(ads_rows)
    rejected_df = pd.DataFrame(rejected_rows) if rejected_rows else pd.DataFrame(columns=["cluster_id","reason"])
    return ads_df, rejected_df
