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
    ChatAnthropic(model="claude-sonnet-4-5-20250929", anthropic_api_key=_claude_key)
    if (_claude_key and ChatAnthropic) else None
)
_gemini = (
    ChatGoogleGenerativeAI(model="gemini-1.0-pro", google_api_key=_gemini_key)
    if (_gemini_key and ChatGoogleGenerativeAI) else None
)


# --------------------------
# Utilities
# --------------------------

LLM_TIMEOUT_SEC = float(os.getenv("ADGEN_LLM_TIMEOUT", "20"))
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
# Enhanced Brand Voice System
# --------------------------
def _brand_voice_guide(brand_code: str) -> dict:
    """Return comprehensive brand voice guidelines"""
    guides = {
        "1md": {
            "tone": "authoritative, clinically grounded, empathetic, direct-response",
            "principles": [
                "Emphasize physician-formulated credibility",
                "Address hopes and lived experiences with empathy",
                "Use clear, direct language - avoid fluff and jargon",
                "Maintain human warmth without gimmicks",
                "Be future-focused but avoid trend-chasing",
                "Professional yet personal"
            ],
            "avoid": ["FDA/DSHEA disclaimers unless requested", "overly technical jargon", "gimmicky claims", "hype"],
            "hook_style": "Clinical authority with compassionate understanding",
            "benefit_focus": "Science-backed outcomes and physician expertise"
        },
        "lc": {
            "tone": "sassy and classy with substance, honest, direct, lighthearted",
            "principles": [
                "Conscious - move mindfully, embrace growth and wellness",
                "Authentic - keep it real, no gimmicks or false promises",
                "Curious - ask questions, seek answers, innovate",
                "Committed - care deeply about you, planet, and products",
                "Inclusive - wellness is for everyone",
                "Supportive - feed body, mind, and spirit"
            ],
            "voice_blend": "Vibrant blend of sassy and classy, rooted in substance",
            "tone_by_stage": {
                "pre_purchase": "honest, direct, lighthearted",
                "clinical": "empathetic and authoritative", 
                "post_purchase": "supportive, celebratory, community-driven"
            },
            "avoid": ["clinical coldness", "overly formal language", "boring corporate speak"],
            "hook_style": "Playful wit with genuine warmth and confidence",
            "benefit_focus": "Real results with joy - healthy living as daily celebration"
        },
        "tru": {
            "tone": "luxurious, empowering, self-care focused",
            "principles": [
                "Premium positioning and quality",
                "Empowerment through self-care",
                "Transformative experiences",
                "Sophisticated elegance"
            ],
            "avoid": ["mass-market language", "aggressive selling", "clinical terminology"],
            "hook_style": "Elegant and aspirational",
            "benefit_focus": "Transformative luxury and self-care rituals"
        },
        "ee": {
            "tone": "direct, energetic, results-driven",
            "principles": [
                "Clear focus on results",
                "Action-oriented messaging",
                "Straightforward benefits",
                "Energy and momentum"
            ],
            "avoid": ["vague claims", "passive language", "overcomplicated explanations"],
            "hook_style": "Bold and energetic",
            "benefit_focus": "Tangible results and measurable outcomes"
        }
    }
    return guides.get(str(brand_code).lower(), {
        "tone": "professional and clear",
        "principles": ["Clear communication", "Customer-focused", "Trust-building"],
        "avoid": ["jargon", "hype"],
        "hook_style": "Direct and benefit-focused",
        "benefit_focus": "Clear value proposition"
    })


def _generate_smart_negatives(queries: List[str], brand_code: str) -> List[str]:
    """Generate contextual negative keywords based on query intent"""
    base_negatives = ["free", "diy", "homemade", "cheap", "wholesale", "used", "jobs", "salary", "career"]
    
    # Add brand-specific negatives
    brand_negatives = {
        "1md": ["alternative", "substitute", "generic", "knockoff", "copy"],
        "lc": ["prescription", "medical", "doctor", "rx"],
        "tru": ["budget", "discount", "bargain", "cheap"],
        "ee": ["prescription", "medical"]
    }
    
    brand_specific = brand_negatives.get(brand_code.lower(), [])
    
    # Analyze query intent
    informational_keywords = ["what is", "how to", "why", "when", "guide", "tutorial", "definition", "meaning"]
    has_informational = any(any(kw in q.lower() for kw in informational_keywords) for q in queries)
    
    # Don't be too aggressive with negatives for informational queries
    if has_informational:
        return list(set(base_negatives[:4]))  # Keep minimal negatives
    
    all_negatives = base_negatives + brand_specific
    return list(set(all_negatives))


def _validate_ad_quality(ad_result: dict, brand_code: str, queries: List[str]) -> dict:
    """Validate ad against best practices checklist"""
    issues = []
    quality_score = 100
    
    # Check headline quality
    headlines = ad_result.get("headlines", [])
    if len(headlines) < 3:
        issues.append("Insufficient headline variations (need at least 3)")
        quality_score -= 20
    
    # Check for keyword inclusion from queries
    query_keywords = set()
    for q in queries[:10]:
        query_keywords.update(q.lower().split())
    
    headline_text = " ".join(headlines).lower()
    keyword_matches = sum(1 for kw in query_keywords if kw in headline_text and len(kw) > 3)
    
    if keyword_matches == 0:
        issues.append("Headlines don't reflect search query keywords")
        quality_score -= 25
    
    # Check description quality
    desc = ad_result.get("description", "")
    if len(desc) < 60:
        issues.append("Description too short - should be 70-90 chars for full impact")
        quality_score -= 15
    
    # Check for benefit/outcome language
    benefit_words = ["get", "discover", "achieve", "support", "improve", "boost", "enhance", 
                     "relief", "transform", "experience", "feel", "enjoy"]
    has_benefit = any(word in desc.lower() for word in benefit_words)
    
    if not has_benefit:
        issues.append("Description lacks clear benefit language")
        quality_score -= 15
    
    # Check for brand consistency markers
    brand_voice = _brand_voice_guide(brand_code)
    tone_words = brand_voice.get("tone", "").lower().split(", ")
    
    # Store quality metrics
    ad_result["quality_issues"] = issues
    ad_result["quality_score"] = max(0, quality_score)
    ad_result["keyword_match_count"] = keyword_matches
    
    return ad_result


# --------------------------
# Enhanced Prompting System
# --------------------------
def _build_prompt(
    queries: List[str],
    brand_code: str,
    ctr: float | None,
    roas: float | None,
    ctr_flag: str | None,
    roas_flag: str | None,
    variation_num: int = 0,
) -> str:
    """Build enhanced prompt with full brand voice integration"""
    
    brand_voice = _brand_voice_guide(brand_code)
    tone = brand_voice.get("tone", "professional")
    principles = brand_voice.get("principles", [])
    hook_style = brand_voice.get("hook_style", "Direct and clear")
    benefit_focus = brand_voice.get("benefit_focus", "Clear value proposition")
    
    formatted = "\n".join(f"- {q}" for q in queries[:50])
    ctr_percent = (ctr or 0.0) * 100.0

    # Performance-based guidance
    perf_insights = []
    hook_guidance = ""
    cta_guidance = ""
    
    if (ctr_flag or "unknown") == "high":
        perf_insights.append("- Strong CTR performance — emphasize what's working in your hook")
        hook_guidance = "Maintain successful attention-grabbing patterns while testing fresh angles"
    elif (ctr_flag or "unknown") == "low":
        perf_insights.append("- Low CTR — create punchier hook with explicit value and curiosity")
        hook_guidance = "Focus on immediate attention-grabbing headlines with clear benefits"
    else:
        perf_insights.append("- Average CTR — test new angles while keeping what works")
        hook_guidance = "Balance proven approaches with fresh perspectives"

    if (roas_flag or "unknown") == "high":
        perf_insights.append("- Excellent ROAS — lean into premium value and proof points")
        cta_guidance = "Emphasize premium quality and exclusive benefits"
    elif (roas_flag or "unknown") == "low":
        perf_insights.append("- Low ROAS — emphasize urgency, clear benefits, and strong CTA")
        cta_guidance = "Include urgency and compelling reason to act now"
    else:
        perf_insights.append("- Average ROAS — balance value with clear CTAs")
        cta_guidance = "Balance value proposition with action-driving elements"

    principles_text = "\n".join(f"  • {p}" for p in principles) if principles else "  • Professional and clear"
    
    variation_note = ""
    if variation_num > 0:
        variation_note = f"\n\nVARIATION #{variation_num + 1}: Create a distinct angle or approach from previous variations."

    return f"""
You are creating high-converting Google Search ad copy for a health & wellness brand using proven D2C advertising principles and the Ad Modules Framework.

BRAND: {str(brand_code).upper()}

BRAND VOICE: {tone}

Brand Principles:
{principles_text}

Hook Style: {hook_style}
Benefit Focus: {benefit_focus}

HISTORICAL PERFORMANCE:
- CTR: {ctr_percent:.2f}% ({(ctr_flag or 'unknown')})
- ROAS: {(roas or 0.0):.2f}x ({(roas_flag or 'unknown')})

Performance Insights:
{chr(10).join(perf_insights)}

SEARCH QUERIES ({len(queries)} total, first 50):
{formatted}

CREATE AD COPY USING THE AD MODULES FRAMEWORK:

1. HOOK (Headlines - Generate 5-10 variations):
   - {hook_guidance}
   - Make them instantly clear and specific to search intent
   - Include relevant keywords from queries naturally
   - Address core customer need or desire
   - Each headline should be unique and test different angles
   - Stay within 30 characters per headline
   - Use benefit-driven language that stops the scroll

2. PROBLEM → SOLUTION (Description):
   - Start with relatable pain point or desire from queries
   - Present product as the direct solution
   - Show tangible benefits and results clearly
   - Use the brand voice consistently
   - {cta_guidance}
   - Target 70-90 characters for full impact
   - End with clear call-to-action

3. PROOF & TRUST ELEMENTS:
   - For 1MD: Emphasize physician-formulated, science-backed
   - For LC: Highlight authentic, real results, no gimmicks
   - For TRU: Premium quality, transformative experience
   - For EE: Results-driven, measurable outcomes

4. QUALITY CHECKLIST:
   ✓ Original and different from generic competitors
   ✓ Instantly clear value proposition
   ✓ Benefits are tangible and convincing
   ✓ Emotionally relatable and authentic
   ✓ Sounds exactly like {str(brand_code).upper()} brand voice
   ✓ Strong, clear call-to-action

5. NEGATIVE KEYWORDS:
   - Include 3-5 contextually appropriate negative keywords
   - Consider query intent and brand positioning
   - Avoid overly broad negatives for informational queries
{variation_note}

Respond ONLY with valid JSON (no markdown, no code blocks):
{{
  "ad_group_name": "string (80 chars max, descriptive of query cluster)",
  "headlines": [
    "headline1 (30 chars max)",
    "headline2 (30 chars max)",
    "headline3 (30 chars max)",
    "headline4 (30 chars max)",
    "headline5 (30 chars max)"
  ],
  "description": "string (70-90 chars - follow Problem→Solution→CTA flow)",
  "negatives": ["neg1", "neg2", "neg3"],
  "reasoning": "2-3 sentence explanation of why this copy will perform well given search intent and brand voice"
}}
""".strip()


def _extract_json(text: str):
    if not isinstance(text, str):
        return None
    # Try to find JSON in markdown code blocks first
    code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1))
        except json.JSONDecodeError:
            pass
    
    # Fallback to finding any JSON object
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

    # Claude first (upgraded model)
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
# Column mapping utilities
# --------------------------
def _find_column(df: pd.DataFrame, possible_names: List[str]) -> Optional[str]:
    """Find first matching column name from a list of possibilities"""
    df_cols_lower = {col.lower(): col for col in df.columns}
    for name in possible_names:
        if name.lower() in df_cols_lower:
            return df_cols_lower[name.lower()]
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
# Enhanced Fallback Ad System
# --------------------------
def _fallback_ad(brand_code: str, queries: List[str]) -> dict:
    """Enhanced fallback with brand voice"""
    seed = (queries[0] if queries else "wellness")
    brand_uc = str(brand_code).upper()
    brand_voice = _brand_voice_guide(brand_code)
    
    # Brand-specific fallback messaging
    if brand_code.lower() == "1md":
        h1 = f"{brand_uc}: Physician-Formulated {seed.title()}"[:30]
        h2 = f"Science-Backed {seed.title()}"[:30]
        h3 = f"Clinical {seed.title()} Solutions"[:30]
        desc = f"Physician-formulated {seed} backed by science. Experience the {brand_uc} difference."[:90]
    elif brand_code.lower() == "lc":
        h1 = f"{seed.title()} That Actually Works"[:30]
        h2 = f"Real {seed.title()}, Real Results"[:30]
        h3 = f"Conscious {seed.title()} by {brand_uc}"[:30]
        desc = f"Authentic {seed} with real results. No gimmicks, just quality you can trust."[:90]
    elif brand_code.lower() == "tru":
        h1 = f"Luxury {seed.title()} by {brand_uc}"[:30]
        h2 = f"Transform with {brand_uc}"[:30]
        h3 = f"Premium {seed.title()} Solutions"[:30]
        desc = f"Luxurious {seed} that transforms. Experience premium self-care with {brand_uc}."[:90]
    elif brand_code.lower() == "ee":
        h1 = f"{seed.title()} That Delivers Results"[:30]
        h2 = f"Powerful {seed.title()} by {brand_uc}"[:30]
        h3 = f"Results-Driven {seed.title()}"[:30]
        desc = f"Get real results with {seed}. Direct, powerful, effective. Shop {brand_uc} today."[:90]
    else:
        h1 = f"{brand_uc}: {seed.title()} Solutions"[:30]
        h2 = f"Quality {seed.title()} by {brand_uc}"[:30]
        h3 = f"Shop {brand_uc} — {seed.title()}"[:30]
        desc = f"Discover quality {seed} with {brand_uc}. Trusted solutions, fast shipping."[:90]
    
    negatives = _generate_smart_negatives(queries, brand_code)
    
    return {
        "ad_group_name": f"{brand_uc} - {seed[:40]}",
        "headlines": [h1, h2, h3],
        "description": desc,
        "negatives": negatives,
        "reasoning": "Fallback ad using brand voice guidelines"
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
    variations_per_cluster: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Selects top clusters by performance and generates ad suggestions with quality validation.

    Args:
        variations_per_cluster: Number of ad variations to generate per cluster (1-3 recommended)

    Returns:
      ads_df: rows with columns
        ['cluster_id','brand_code','ad_group_name','headlines','headline_1','headline_2',
         'headline_3','descriptions_full','negatives','final_url','path1','path2',
         'sample_queries','ctr','roas','ctr_flag','roas_flag','reasoning',
         'quality_score','quality_issues','keyword_match_count','variation_num']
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

        # Pull metrics for prompt (robust to missing cols and alternate naming)
        sub = ranked[ranked["cluster_id"] == cid]
        if brand_code and "brand_code" in ranked.columns:
            sub = sub[sub["brand_code"].astype(str) == brand_code]

        # Try multiple column name patterns for CTR
        avg_ctr = math.nan
        for ctr_col in ["avg_ctr", "ctr", "ctr_perf", "click_through_rate"]:
            if ctr_col in sub.columns and not sub[ctr_col].isna().all():
                avg_ctr = float(sub[ctr_col].iloc[0])
                break
        
        # Try multiple column name patterns for ROAS
        avg_roas = math.nan
        for roas_col in ["avg_roas", "roas", "roas_perf", "return_on_ad_spend"]:
            if roas_col in sub.columns and not sub[roas_col].isna().all():
                avg_roas = float(sub[roas_col].iloc[0])
                break

        # Determine performance flags from multiple sources
        ctr_flag = "unknown"
        roas_flag = "unknown"
        
        # Method 1: From lift columns (preferred if available)
        if {"ctr_lift", "ctr_baseline"}.issubset(sub.columns):
            ctr_lift_val = sub["ctr_lift"].iloc[0]
            ctr_flag = "high" if ctr_lift_val > 0.1 else ("low" if ctr_lift_val < -0.1 else "medium")
        # Method 2: From significance/above columns
        elif "ctr_sig" in sub.columns:
            ctr_sig = sub["ctr_sig"].iloc[0]
            if pd.notna(ctr_sig):
                # If significant and CTR > baseline average (assume 0.05 = 5%)
                if ctr_sig and not math.isnan(avg_ctr):
                    ctr_flag = "high" if avg_ctr > 0.10 else ("medium" if avg_ctr > 0.05 else "low")
        # Method 3: From CTR value itself
        elif not math.isnan(avg_ctr):
            # Industry benchmarks: >10% = high, 5-10% = medium, <5% = low
            ctr_flag = "high" if avg_ctr > 0.10 else ("medium" if avg_ctr > 0.05 else "low")
        
        # Similar logic for ROAS
        if {"roas_lift", "roas_baseline"}.issubset(sub.columns):
            roas_lift_val = sub["roas_lift"].iloc[0]
            roas_flag = "high" if roas_lift_val > 0.2 else ("low" if roas_lift_val < -0.2 else "medium")
        elif "roas_above" in sub.columns:
            roas_above = sub["roas_above"].iloc[0]
            if pd.notna(roas_above):
                # If above average ROAS
                if roas_above and not math.isnan(avg_roas):
                    roas_flag = "high" if avg_roas > 3.0 else "medium"
                elif not math.isnan(avg_roas):
                    roas_flag = "low" if avg_roas < 1.5 else "medium"
        elif not math.isnan(avg_roas):
            # Industry benchmarks: >3.0 = high, 2.0-3.0 = medium, <2.0 = low
            roas_flag = "high" if avg_roas > 3.0 else ("medium" if avg_roas > 2.0 else "low")

        # Generate multiple variations
        for variation_num in range(variations_per_cluster):
            # Build prompt and call LLM (with offline fallback)
            prompt = _build_prompt(
                queries, 
                brand_code or "brand", 
                avg_ctr if not math.isnan(avg_ctr) else 0.0, 
                avg_roas if not math.isnan(avg_roas) else 0.0, 
                ctr_flag, 
                roas_flag,
                variation_num
            )
            result = _call_llm_safe(prompt) or _fallback_ad(brand_code or "brand", queries)
            
            # Validate quality
            result = _validate_ad_quality(result, brand_code or "brand", queries)

            # Normalize to standard columns
            ad_group_name = str(result.get("ad_group_name", f"{(brand_code or 'Brand').upper()} - Cluster {cid}"))[:80]
            
            # Handle multiple headlines
            headlines = result.get("headlines", [])
            while len(headlines) < 3:
                headlines.append(f"Shop {(brand_code or 'Brand').upper()}")
            
            # Store all headlines as semicolon-separated
            headlines_str = "; ".join([_soft_clip(h, 30) for h in headlines[:15]])
            
            # Individual headline columns (for backward compatibility)
            headline_1 = _soft_clip(headlines[0], 30) if len(headlines) > 0 else ""
            headline_2 = _soft_clip(headlines[1], 30) if len(headlines) > 1 else ""
            headline_3 = _soft_clip(headlines[2], 30) if len(headlines) > 2 else ""
            
            # Description
            desc_full = str(result.get("description", ""))
            description_full = desc_full
            descriptions_full = _soft_clip(desc_full, 90)
            description_90 = descriptions_full 
            
            # Enhance short descriptions
            if len(descriptions_full) < 70:
                extensions = {
                    "1md": " Physician-formulated. Science-backed.",
                    "lc": " Real ingredients. Real results.",
                    "tru": " Luxury that transforms.",
                    "ee": " Results you can feel."
                }
                extension = extensions.get((brand_code or "").lower(), " Quality guaranteed.")
                descriptions_full = _soft_clip(descriptions_full + extension, 90)
                description_90 = descriptions_full

            # Negatives
            negatives = result.get("negatives", [])
            if not negatives:
                negatives = _generate_smart_negatives(queries, brand_code or "brand")
            negatives_str = "; ".join(map(str, negatives)) if isinstance(negatives, list) else str(negatives)

            # Display paths — now preserve FULL versions, then clip for Ads
            import re as rx
            raw_path1 = (queries[0] if queries else "shop").lower().replace(" ", "-")
            raw_path2 = (queries[1] if len(queries) > 1 else "best-sellers").lower().replace(" ", "-")
            raw_path1 = rx.sub(r"[^a-z0-9-]", "", raw_path1)
            raw_path2 = rx.sub(r"[^a-z0-9-]", "", raw_path2)

            path1_full = raw_path1
            path2_full = raw_path2
            path1_15 = raw_path1[:15]
            path2_15 = raw_path2[:15]

            # Final URL (unchanged)
            base_url = BRAND_LANDING.get((brand_code or "").lower(), "https://example.com/")
            final_url = base_url

            ads_rows.append({
                "cluster_id": cid,
                "brand_code": brand_code,
                "ad_group_name": ad_group_name,
                "headlines": headlines_str,
                "headline_1": headline_1,
                "headline_2": headline_2,
                "headline_3": headline_3,

                # Keep your legacy column AND add explicit full/clipped columns
                "descriptions_full": descriptions_full,   # legacy clipped 90
                "description_full": description_full,     # NEW untruncated
                "description_90": description_90,         # NEW explicit clipped alias

                "negatives": negatives_str,
                "final_url": final_url,

                # Preserve + clipped paths
                "path1_full": path1_full,                 # NEW untruncated
                "path2_full": path2_full,                 # NEW untruncated
                "path1": path1_15,                       
                "path2": path2_15,                       
                "path1_15": path1_15,                   
                "path2_15": path2_15,                    

                "sample_queries": "; ".join(queries[:5]),
                "ctr": avg_ctr,
                "roas": avg_roas,
                "ctr_flag": ctr_flag,
                "roas_flag": roas_flag,
                "reasoning": result.get("reasoning", ""),
                "quality_score": result.get("quality_score", 0),
                "quality_issues": "; ".join(result.get("quality_issues", [])),
                "keyword_match_count": result.get("keyword_match_count", 0),
                "variation_num": variation_num + 1,
            })

    ads_df = pd.DataFrame(ads_rows)
    rejected_df = pd.DataFrame(rejected_rows) if rejected_rows else pd.DataFrame(columns=["cluster_id","reason"])
    
    # Sort by quality score within each cluster
    if not ads_df.empty and "quality_score" in ads_df.columns:
        ads_df = ads_df.sort_values(["cluster_id", "quality_score"], ascending=[True, False])
    
    return ads_df, rejected_df