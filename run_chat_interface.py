#!/usr/bin/env python3
"""
run_chat_interface.py - Interactive chat interface for Google Ads LLM Optimizer

Now supports:
- Free-form Q&A via LLM routing (narrative | Snowflake SQL | local data analysis)
- Safe SQL generation and execution against Snowflake (with guardrails)
- /sql power-user command
- Snowflake schema caching for whitelisted tables
- Overall performance summary helper (no placeholders)

Usage:
python run_chat_interface.py
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import re
import json
import matplotlib.pyplot as plt
import traceback
from typing import Dict, Any, List, Optional, Tuple, Set

# ------------------------------------------------------------------------------------
# Project path
# ------------------------------------------------------------------------------------
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

# ------------------------------------------------------------------------------------
# Optional LLM
# ------------------------------------------------------------------------------------
try:
    from llm_utils import analyze_trends  # your existing helper
    HAS_LLM = True
except ImportError:
    print("Warning: LLM utilities not available. Some features will be limited.")
    HAS_LLM = False

# ------------------------------------------------------------------------------------
# Optional Snowflake
# ------------------------------------------------------------------------------------
try:
    from config import (
        SNOWFLAKE_USER,
        SNOWFLAKE_PASSWORD,
        SNOWFLAKE_ACCOUNT,
        SNOWFLAKE_WAREHOUSE,
        SNOWFLAKE_DATABASE,
        SNOWFLAKE_SCHEMA,
    )
    import snowflake.connector
    HAS_SNOWFLAKE = True
except ImportError:
    print("Note: Snowflake connection not available. Using local data only.")
    HAS_SNOWFLAKE = False


# =====================================================================================
# Chat Class
# =====================================================================================

class GoogleAdsOptimizerChat:
    # Whitelist the tables/views you want the LLM to access
    SNOWFLAKE_WHITELIST = {
        "CORE.SANDBOX.JOINED_GSC_ADS",
        # add more FQNs if needed
    }

    # Forbidden keywords to block DDL/DML or risky SQL
    FORBIDDEN_SQL = {
        "insert", "update", "delete", "merge", "alter", "drop", "truncate",
        "create", "grant", "revoke", "copy", "call", "execute", "commit", "rollback"
    }

    def __init__(self, output_dir="output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        self.data: Dict[str, Any] = {}
        self.history: List[Dict[str, Any]] = []
        self.snowflake_enabled: bool = False
        self.schema_cache: Dict[str, List[Dict[str, str]]] = {}  # table -> [{column,type}, ...]

        self.context = {
            "current_brand": None,
            "current_cluster": None,
            "last_query": None,
            "session_start": datetime.now(),
        }

        self.load_available_data()
        if HAS_SNOWFLAKE:
            self.init_snowflake()
            if self.snowflake_enabled:
                self.refresh_schema_cache()

    # ---------------------------------------------------------------------------------
    # Snowflake setup + schema
    # ---------------------------------------------------------------------------------
    def init_snowflake(self):
        try:
            conn = self._connect_snowflake()
            cur = conn.cursor()
            cur.execute("SELECT current_warehouse(), current_database(), current_schema()")
            result = cur.fetchone()
            cur.close()
            conn.close()
            self.snowflake_enabled = True
            print(f"✓ Connected to Snowflake - {result[0]}.{result[1]}.{result[2]}")
        except Exception as e:
            print(f"\nFailed to connect to Snowflake: {e}")
            print("Chat will use local data files only.")
            self.snowflake_enabled = False

    def _connect_snowflake(self):
        return snowflake.connector.connect(
            user=SNOWFLAKE_USER,
            password=SNOWFLAKE_PASSWORD,
            account=SNOWFLAKE_ACCOUNT,
            warehouse=SNOWFLAKE_WAREHOUSE,
            database=SNOWFLAKE_DATABASE,
            schema=SNOWFLAKE_SCHEMA,
        )

    def refresh_schema_cache(self):
        """Pull column metadata for whitelisted tables."""
        if not self.snowflake_enabled:
            return
        print("Refreshing Snowflake schema cache...")
        try:
            conn = self._connect_snowflake()
            cur = conn.cursor()
            for fq_table in self.SNOWFLAKE_WHITELIST:
                parts = fq_table.split(".")
                if len(parts) == 3:
                    db, sch, tbl = parts
                elif len(parts) == 2:
                    db, sch, tbl = SNOWFLAKE_DATABASE, parts[0], parts[1]
                else:
                    db, sch, tbl = SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA, parts[0]

                cur.execute(
                    f"""
                    SELECT column_name, data_type
                    FROM {db}.information_schema.columns
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY ordinal_position
                    """,
                    (sch, tbl)
                )
                rows = cur.fetchall()
                self.schema_cache[fq_table] = [
                    {"column": r[0], "type": r[1]} for r in rows
                ]
            cur.close()
            conn.close()
            print("✓ Schema cached for:", ", ".join(self.schema_cache.keys()))
        except Exception as e:
            print("Schema cache refresh failed:", e)

    # ---------------------------------------------------------------------------------
    # Local data
    # ---------------------------------------------------------------------------------
    def load_available_data(self):
        print("Loading local data files...")
        file_mapping = {
            "clustered_queries": ["query_clusters.parquet", "clustered_queries.parquet"],
            "trends": ["trend_summaries.parquet", "cluster_summaries_langchain.parquet", "enriched_trend_summaries.parquet"],
            "performance": ["query_performance.parquet", "cluster_performance_summary.parquet"],
            "ads": ["llm_ad_recommendations.parquet", "final_ads.parquet"],
            "full_data": ["full_joined_ads_data.parquet"],
            "insights": ["pipeline_insights.json"],
        }

        for dt, names in file_mapping.items():
            for name in names:
                fp = self.output_dir / name
                if fp.exists():
                    try:
                        if name.endswith(".json"):
                            with open(fp, "r") as f:
                                self.data[dt] = json.load(f)
                        else:
                            self.data[dt] = pd.read_parquet(fp)
                        print(f"✓ Loaded {dt} from {name}")
                        break
                    except Exception as e:
                        print(f"  Could not load {name}: {e}")

        if not self.data:
            print("\nWarning: No data files found in the output directory.")
            print("Please run the pipeline first to generate output files.")
        else:
            print(f"Successfully loaded {len(self.data)} data objects.\n")

    # ---------------------------------------------------------------------------------
    # Snowflake execution (guarded)
    # ---------------------------------------------------------------------------------
    def fetch_from_snowflake(self, sql: str) -> Tuple[pd.DataFrame, Optional[str]]:
        if not self.snowflake_enabled:
            return pd.DataFrame(), "Snowflake connection not available"
        try:
            sql_valid, err = self._validate_sql(sql)
            if not sql_valid:
                return pd.DataFrame(), err

            # Auto-add LIMIT if missing and not an aggregate-only query
            if " limit " not in sql.lower() and " count(" not in sql.lower():
                sql += " LIMIT 1000"

            print("Querying Snowflake...")
            conn = self._connect_snowflake()
            cur = conn.cursor()
            cur.execute(sql)
            df = cur.fetch_pandas_all()
            cur.close()
            conn.close()
            print(f"Query returned {len(df)} rows")
            return df, None
        except Exception as e:
            return pd.DataFrame(), f"Snowflake query failed: {e}"

    def _validate_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        s = sql.strip().lower()
        if not s.startswith("select"):
            return False, "Only SELECT statements are allowed."
        if any(k in s for k in self.FORBIDDEN_SQL):
            return False, "This statement contains forbidden keywords."
        # find referenced tables (simple heuristic)
        referenced = self._extract_candidate_tables(sql)
        if referenced:
            for t in referenced:
                ok = any(t == w.split(".")[-1].lower() or t == w.lower() for w in self.SNOWFLAKE_WHITELIST)
                if not ok:
                    return False, f"Table `{t}` is not in the whitelist."
        return True, None

    def _extract_candidate_tables(self, sql: str) -> Set[str]:
        """
        Very simple table name extractor: looks after FROM and JOIN tokens.
        This is intentionally conservative; whitelist check is the real safety net.
        """
        tokens = re.split(r"[\s,();]+", sql.lower())
        tables = set()
        for i, tok in enumerate(tokens[:-1]):
            if tok in {"from", "join"}:
                tables.add(tokens[i+1])
        return tables

    # ---------------------------------------------------------------------------------
    # Any-question LLM router
    # ---------------------------------------------------------------------------------
    def llm_route_and_answer(self, user_q: str) -> Optional[str]:
        """
        Ask the LLM to decide: narrative | local-analysis | snowflake-sql
        and return the final string answer if it can handle it. Otherwise None.
        """
        if not HAS_LLM:
            return None

        # quick short-circuit: "overall performance summary" style prompts
        if re.search(r"\boverall\b.*\b(performance|summary)\b", user_q.lower()):
            return self.overall_performance_summary()

        # Build context about local data and Snowflake schema
        local_ctx_lines = []
        for k, v in self.data.items():
            if isinstance(v, pd.DataFrame):
                local_ctx_lines.append(f"- {k}: {len(v)} rows; cols: {', '.join(v.columns[:10])}{'...' if len(v.columns)>10 else ''}")
            elif isinstance(v, dict) and k == "insights":
                local_ctx_lines.append(f"- insights keys: {', '.join(list(v.keys())[:10])}")

        snowflake_tables = list(self.SNOWFLAKE_WHITELIST)
        schema_lines = []
        for tbl in snowflake_tables:
            cols = self.schema_cache.get(tbl, [])
            if cols:
                schema_lines.append(f"* {tbl}({', '.join([c['column'] for c in cols[:15]])}{'...' if len(cols)>15 else ''})")
            else:
                schema_lines.append(f"* {tbl}(columns unknown)")

        focus_line = ""
        if self.context["current_cluster"] is not None:
            focus_line = f"Current focus: Cluster {self.context['current_cluster']}"
        elif self.context["current_brand"] is not None:
            focus_line = f"Current focus: Brand {self.context['current_brand']}"

        router_prompt = f"""
You are a routing assistant for a Google Ads analytics chat.

Given the USER QUESTION, decide ONE of these actions and return strict JSON:

- "action": "narrative" -> You will answer directly in natural language.
- "action": "local" -> Use local output data (parquet/json) to answer. Provide a brief plan of which keys/tables to read and what to compute.
- "action": "sql" -> Generate a single safe SELECT statement for Snowflake to answer the question.
    Rules for SQL:
      - SELECT only (no DDL/DML).
      - Use ONLY these whitelisted tables: {snowflake_tables}.
      - Prefer fully-qualified names as listed above.
      - If unsure of columns, make best effort from schema hints.
      - Include WHERE filters reasonably inferred from the question.
      - Do NOT include comments.
      - If asking for "latest" or date-bounded, add a sensible date filter based on available date columns (e.g., event_date, created_at).
      - You may add ORDER BY and LIMIT.

Local data available:
{chr(10).join(local_ctx_lines) if local_ctx_lines else 'None'}

Snowflake schemas:
{chr(10).join(schema_lines) if schema_lines else 'None'}

{focus_line}

USER QUESTION:
{user_q}

Return JSON with fields:
- action: "narrative" | "local" | "sql"
- sql: string (for action=sql) else empty
- plan: short string (for action=local) else empty
- answer_hint: optional short bullet list of what the user seems to want (max 3 bullets)
"""
        try:
            raw = analyze_trends(router_prompt)
            try:
                obj = json.loads(raw)
            except Exception:
                m = re.search(r"\{.*\}", raw, flags=re.S)
                obj = json.loads(m.group(0)) if m else {}

            action = (obj.get("action") or "").lower().strip()
            if action == "narrative":
                return self._llm_narrative_answer(user_q, local_ctx_lines, schema_lines)
            elif action == "local":
                return self._llm_local_answer(user_q, obj.get("plan", ""), local_ctx_lines)
            elif action == "sql":
                sql = (obj.get("sql") or "").strip()
                if not sql:
                    return None
                if not self.snowflake_enabled:
                    return "I would answer this via Snowflake SQL, but Snowflake is currently unavailable."
                df, err = self.fetch_from_snowflake(sql)
                if err:
                    return f"SQL attempt:\n```\n{sql}\n```\n\nError: {err}"
                return self._format_df_answer(df, sql_hint=sql)
            else:
                return None
        except Exception as e:
            print("Router LLM error:", e)
            return None

    def _llm_narrative_answer(self, user_q: str, local_ctx_lines: List[str], schema_lines: List[str]) -> str:
        prompt = f"""
You are an expert Google Ads analyst. Provide a concise, insightful answer to the user's question.

User question:
{user_q}

Local outputs:
{chr(10).join(local_ctx_lines) if local_ctx_lines else 'None'}

Snowflake schemas:
{chr(10).join(schema_lines) if schema_lines else 'None'}

If data is necessary but missing, say what you'd check (briefly).
"""
        try:
            return analyze_trends(prompt)
        except Exception as e:
            return f"LLM error generating answer: {e}"

    def _llm_local_answer(self, user_q: str, plan: str, local_ctx_lines: List[str]) -> str:
        data_digest = {}
        for k, v in self.data.items():
            if isinstance(v, pd.DataFrame):
                data_digest[k] = {
                    "columns": list(v.columns),
                    "rows": len(v),
                }
            elif isinstance(v, dict):
                data_digest[k] = {"keys": list(v.keys())}

        prompt = f"""
You will answer the user's question using ONLY the local data description and sample rows we can provide.
If you need numbers, pick plausible columns in your reasoning and provide a concise answer.

User question:
{user_q}

Local data description:
{json.dumps(data_digest)[:5000]}

Plan to use local data:
{plan}

Write a short, clear answer. If exact values are uncertain because we didn't pass rows, say "approximate".
"""
        try:
            return analyze_trends(prompt)
        except Exception as e:
            return f"LLM error generating local-data answer: {e}"

    # ---------------------------------------------------------------------------------
    # Formatting helpers
    # ---------------------------------------------------------------------------------
    def _format_df_answer(self, df: pd.DataFrame, sql_hint: Optional[str] = None) -> str:
        if df.empty:
            ans = "No rows returned."
            if sql_hint:
                ans += f"\n\n(SQL)\n```\n{sql_hint}\n```"
            return ans

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        agg_lines = []
        if numeric_cols:
            agg = df[numeric_cols].agg(["count", "mean", "min", "max"]).T
            agg_lines.append("Numeric summary (count/mean/min/max):")
            for col in numeric_cols[:8]:
                row = agg.loc[col]
                agg_lines.append(f"  • {col}: {int(row['count'])} / {row['mean']:.4g} / {row['min']:.4g} / {row['max']:.4g}")

        sample = df.head(10)
        sample_str = sample.to_markdown(index=False)

        parts = []
        if sql_hint:
            parts.append("(SQL)\n```\n" + sql_hint + "\n```")
        if agg_lines:
            parts.append("\n".join(agg_lines))
        parts.append("\nSample rows (first 10):\n" + sample_str)
        if len(df) > 10:
            parts.append(f"\n… {len(df)-10} more rows. Use `/sql SELECT ... LIMIT N` to see more.")

        return "\n\n".join(parts)

    # ---------------------------------------------------------------------------------
    # Overall performance narrative (NEW)
    # ---------------------------------------------------------------------------------
    def overall_performance_summary(self) -> str:
        if 'performance' not in self.data or not isinstance(self.data['performance'], pd.DataFrame):
            return "No performance data available."

        perf = self.data['performance'].copy()

        # Column aliases for flexibility
        col_map = {
            'impr': ['ads_impressions', 'impressions', 'ads_impr', 'impr'],
            'ctr': ['ctr', 'click_through_rate'],
            'roas': ['roas', 'return_on_ad_spend'],
            'ctr_flag': ['ctr_flag', 'ctr_tier', 'ctr_status'],
            'roas_flag': ['roas_flag', 'roas_tier', 'roas_status'],
            'brand': ['brand_code', 'brand', 'brand_name']
        }

        def pick(colnames):
            for c in colnames:
                if c in perf.columns:
                    return c
            return None

        c_impr = pick(col_map['impr'])
        c_ctr = pick(col_map['ctr'])
        c_roas = pick(col_map['roas'])
        c_ctr_flag = pick(col_map['ctr_flag'])
        c_roas_flag = pick(col_map['roas_flag'])
        c_brand = pick(col_map['brand'])

        if not all([c_ctr, c_roas]):
            return "Performance table is missing required columns (CTR/ROAS)."

        brand_count = perf[c_brand].nunique() if c_brand else len(perf)

        # Clean numeric
        for c in [c_impr, c_ctr, c_roas]:
            if c and perf[c].dtype == object:
                perf[c] = pd.to_numeric(perf[c], errors='coerce')

        avg_impr = perf[c_impr].mean() if c_impr in perf else np.nan
        avg_ctr = perf[c_ctr].mean()
        avg_roas = perf[c_roas].mean()

        # Flag parsing
        def is_good(x):
            if isinstance(x, str):
                return x.strip().lower() in {"good", "high", "above_avg", "above average", "green"}
            if isinstance(x, (int, float, np.floating)):
                return x > 0
            return False

        good_ctr = int(perf[c_ctr_flag].apply(is_good).sum()) if c_ctr_flag in perf else None
        good_roas = int(perf[c_roas_flag].apply(is_good).sum()) if c_roas_flag in perf else None

        # Heuristic thresholds (tweak as needed)
        ctr_score = (avg_ctr >= 0.03) * 2 + (0.015 <= avg_ctr < 0.03) * 1  # 3% good, 1.5–3% average
        roas_score = (avg_roas >= 2.0) * 2 + (1.2 <= avg_roas < 2.0) * 1   # 2.0 good, 1.2–2.0 average
        total_score = ctr_score + roas_score
        overall = "GOOD" if total_score >= 3 else ("AVERAGE" if total_score >= 2 else "POOR")

        def fmt_pct(x):
            return "N/A" if pd.isna(x) else f"{x:.2%}"
        def fmt_num(x):
            return "N/A" if pd.isna(x) else f"{x:,.0f}"
        def fmt_roas(x):
            return "N/A" if pd.isna(x) else f"{x:.2f}"

        lines = []
        lines.append("Based on the 'performance' table in the local data, we can assess the overall ad performance as follows:\n")
        lines.append("The 'performance' table contains brand-level metrics for ad impressions, click-through rate (CTR), "
                     "and return on ad spend (ROAS). There are also flags indicating whether the CTR and ROAS for each brand "
                     "are considered good or bad.\n")

        lines.append(
            f"Across the {brand_count} brands in the 'performance' table, the approximate average ad impressions is "
            f"{fmt_num(avg_impr)}, the average CTR is {fmt_pct(avg_ctr)}, and the average ROAS is {fmt_roas(avg_roas)}."
        )

        if good_ctr is not None and good_roas is not None:
            lines.append(
                f"\nAdditionally, the data shows that {good_ctr} out of {brand_count} brands have a good CTR flag, "
                f"and {good_roas} out of {brand_count} have a good ROAS flag."
            )

        lines.append(
            f"\nSo in summary, the overall ad performance appears to be {overall}, with average CTR and ROAS metrics, "
            f"and roughly {'about half of the' if (good_ctr is None or good_roas is None) else 'a portion of the'} brands "
            f"performing well on these key metrics."
        )

        lines.append(
            "\nWithout the full raw data context, this is an approximate assessment based on aggregated brand-level information "
            "in the 'performance' table. Let me know if you want this broken out by brand, cluster, or date range."
        )

        return "\n".join(lines)

    # ---------------------------------------------------------------------------------
    # Existing handlers (kept, lightly touched)
    # ---------------------------------------------------------------------------------
    def handle_count_query(self, query):
        response = []
        # live counts if asked for "latest/current"
        if self.snowflake_enabled and any(t in query for t in ["latest", "current", "now"]):
            if 'ad' in query:
                sql = "SELECT COUNT(*) AS count FROM CORE.SANDBOX.JOINED_GSC_ADS WHERE source = 'ads'"
                df, err = self.fetch_from_snowflake(sql)
                if not err and not df.empty:
                    response.append(f"Latest count from Snowflake: {int(df.iloc[0,0]):,} ads")
                    return "\n".join(response)
            if 'cluster' in query:
                sql = "SELECT COUNT(DISTINCT cluster_id) AS count FROM CORE.SANDBOX.JOINED_GSC_ADS"
                df, err = self.fetch_from_snowflake(sql)
                if not err and not df.empty:
                    response.append(f"Latest count from Snowflake: {int(df.iloc[0,0]):,} clusters")
                    return "\n".join(response)
            if 'query' in query:
                sql = "SELECT COUNT(DISTINCT normalized_query) AS count FROM CORE.SANDBOX.JOINED_GSC_ADS"
                df, err = self.fetch_from_snowflake(sql)
                if not err and not df.empty:
                    response.append(f"Latest count from Snowflake: {int(df.iloc[0,0]):,} queries")
                    return "\n".join(response)

        # local fallback
        if 'ad' in query and 'ads' in self.data:
            total_ads = len(self.data['ads'])
            response.append(f"Total ads: {total_ads}")
            if 'cluster_id' in self.data['ads'].columns:
                u = self.data['ads']['cluster_id'].nunique()
                response.append(f"Clusters with ads: {u} (avg {total_ads/max(u,1):.1f}/cluster)")
        if 'cluster' in query and 'clustered_queries' in self.data:
            clusters = self.data['clustered_queries']
            response += [
                f"Total clusters: {clusters['cluster_id'].nunique()}",
                f"Total queries clustered: {len(clusters):,}"
            ]
        if 'performance' in query and 'performance' in self.data:
            response.append(f"Total performance segments tracked: {len(self.data['performance'])}")

        return "\n".join(response) if response else "I couldn't find count information for that query."

    def handle_performance_query(self, query):
        response = []
        if 'performance' not in self.data:
            return "No performance data available."
        perf = self.data['performance']
        if self.context["current_cluster"] is not None:
            perf = perf[perf['cluster_id'] == self.context["current_cluster"]]
            response.append(f"Performance for Cluster {self.context['current_cluster']}:")
        if self.context["current_brand"] is not None and 'brand_code' in perf.columns:
            perf = perf[perf['brand_code'] == self.context["current_brand"]]
            response.append(f"Performance for Brand {self.context['current_brand']}:")
        if 'ctr' in query and 'ctr' in perf.columns:
            response += [
                "CTR Metrics:",
                f"  • Average CTR: {perf['ctr'].mean():.2%}",
                f"  • Median CTR: {perf['ctr'].median():.2%}",
                f"  • CTR Range: {perf['ctr'].min():.2%} - {perf['ctr'].max():.2%}",
            ]
        if 'roas' in query and 'roas' in perf.columns:
            response += [
                "\nROAS Metrics:",
                f"  • Average ROAS: {perf['roas'].mean():.2f}",
                f"  • Median ROAS: {perf['roas'].median():.2f}",
                f"  • ROAS Range: {perf['roas'].min():.2f} - {perf['roas'].max():.2f}",
            ]
        if not response or ('overall' in query or 'general' in query or len(query.split()) < 4):
            response.insert(0, "Overall Performance Summary:")
            if 'ctr' in perf.columns:
                response.append(f"  • Average CTR: {perf['ctr'].mean():.2%}")
            if 'roas' in perf.columns:
                response.append(f"  • Average ROAS: {perf['roas'].mean():.2f}")
            if 'ads_impressions' in perf.columns:
                response.append(f"  • Total Impressions: {perf['ads_impressions'].sum():,}")
        return "\n".join(response)

    def handle_ranking_query(self, query):
        response = []
        n = 5
        nums = re.findall(r'\d+', query)
        if nums:
            n = min(int(nums[0]), 20)
        if 'cluster' in query and 'performance' in self.data:
            perf = self.data['performance']
            if any(k in query for k in ['best', 'top', 'highest']):
                response.append(f"Top {n} Performing Clusters:")
                if 'ctr' in query and 'ctr' in perf.columns:
                    top_ctr = perf.nlargest(n, 'ctr')[['cluster_id','ctr','brand_code']] if 'brand_code' in perf.columns else perf.nlargest(n, 'ctr')[['cluster_id','ctr']]
                    for _, r in top_ctr.iterrows():
                        label = f" ({r['brand_code']})" if 'brand_code' in r else ""
                        response.append(f"  • Cluster {r['cluster_id']}{label}: {r['ctr']:.2%} CTR")
                elif 'roas' in query and 'roas' in perf.columns:
                    top_r = perf.nlargest(n, 'roas')[['cluster_id','roas','brand_code']] if 'brand_code' in perf.columns else perf.nlargest(n, 'roas')[['cluster_id','roas']]
                    for _, r in top_r.iterrows():
                        label = f" ({r['brand_code']})" if 'brand_code' in r else ""
                        response.append(f"  • Cluster {r['cluster_id']}{label}: {r['roas']:.2f} ROAS")
        if 'brand' in query and 'ads' in self.data and 'brand_code' in self.data['ads'].columns:
            counts = self.data['ads']['brand_code'].value_counts()
            if any(k in query for k in ['most','top']):
                response.append(f"\nTop {n} Brands by Ad Count:")
                for b, c in counts.head(n).items():
                    response.append(f"  • {b}: {c} ads")
        return "\n".join(response) if response else "Please specify what to rank and by what metric."

    def handle_cluster_query(self, query):
        response = []
        ids = re.findall(r'cluster\s*(\d+)', query)
        if ids:
            cid = int(ids[0])
            self.context["current_cluster"] = cid
            response.append(f"Information for Cluster {cid}:")
            if 'clustered_queries' in self.data:
                c = self.data['clustered_queries']
                d = c[c['cluster_id'] == cid]
                response.append(f"  • Size: {len(d)} queries")
                qcol = next((col for col in d.columns if 'query' in col.lower()), None)
                if qcol and len(d) > 0:
                    samples = d[qcol].head(5).tolist()
                    response.append("\nSample Queries:")
                    response += [f"  • {s}" for s in samples]
            if 'performance' in self.data:
                p = self.data['performance']
                cp = p[p['cluster_id'] == cid]
                if not cp.empty:
                    if 'ctr' in cp.columns:
                        response.append(f"\n  • Avg CTR: {cp['ctr'].mean():.2%}")
                    if 'roas' in cp.columns:
                        response.append(f"  • Avg ROAS: {cp['roas'].mean():.2f}")
            if 'ads' in self.data:
                a = self.data['ads']
                ca = a[a['cluster_id'] == cid] if 'cluster_id' in a.columns else a.iloc[0:0]
                response.append(f"\nAd Recommendations: {len(ca)}")
        else:
            if 'clustered_queries' in self.data:
                c = self.data['clustered_queries']
                sizes = c.groupby('cluster_id').size()
                response += [
                    "Cluster Overview:",
                    f"  • Total clusters: {len(sizes)}",
                    f"  • Average size: {sizes.mean():.0f} queries",
                    f"  • Largest: {sizes.max()} (Cluster {sizes.idxmax()})",
                    f"  • Smallest: {sizes.min()} (Cluster {sizes.idxmin()})",
                ]
        return "\n".join(response) if response else "No cluster info found."

    def handle_ads_query(self, query):
        if 'ads' not in self.data:
            return "No ads data available."
        a = self.data['ads']
        lines = []
        if self.context["current_cluster"] is not None and 'cluster_id' in a.columns:
            a = a[a['cluster_id'] == self.context["current_cluster"]]
            lines.append(f"Ads for Cluster {self.context['current_cluster']}:")
        if self.context["current_brand"] is not None and 'brand_code' in a.columns:
            a = a[a['brand_code'] == self.context["current_brand"]]
            lines.append(f"Ads for Brand {self.context['current_brand']}:")
        lines.append(f"Total Ads: {len(a)}")
        hcol = next((c for c in a.columns if 'headline' in c.lower()), None)
        if hcol and len(a) > 0:
            lines.append("\nSample Headlines:")
            sample = a[hcol].head(3)
            for i, v in enumerate(sample, 1):
                if isinstance(v, list) and v:
                    v = v[0]
                lines.append(f"  {i}. \"{v}\"")
        return "\n".join(lines)

    def handle_insights_query(self, query):
        lines = []
        if 'insights' in self.data:
            ins = self.data['insights']
            if 'execution_summary' in ins:
                s = ins['execution_summary']
                lines += [
                    "Execution Summary:",
                    f"  • Goal: {s.get('goal','N/A')}",
                    f"  • Total time: {s.get('total_time',0):.1f}s",
                    f"  • Iterations: {s.get('total_iterations',0)}",
                    f"  • Confidence: {s.get('confidence',0):.0%}",
                ]
            if 'insights_discovered' in ins:
                lines.append("\nKey Findings:")
                for f in ins['insights_discovered'][-5:]:
                    lines.append(f"  • {f}")
        else:
            lines.append("No insights.json found. Quick local summary:")
            if 'ads' in self.data:
                lines.append(f"  • Ads: {len(self.data['ads'])}")
            if 'clustered_queries' in self.data:
                lines.append(f"  • Clusters: {self.data['clustered_queries']['cluster_id'].nunique()}")
            if 'performance' in self.data and 'ctr' in self.data['performance'].columns:
                lines.append(f"  • Avg CTR: {self.data['performance']['ctr'].mean():.2%}")
        return "\n".join(lines)

    def handle_recommendations_query(self, query):
        lines = ["Recommendations Based on Analysis:\n"]
        recs = []
        if 'performance' in self.data:
            p = self.data['performance']
            if 'ctr' in p.columns:
                low = p[p['ctr'] < p['ctr'].quantile(0.25)]
                if len(low) > 0:
                    recs.append(f"Improve {len(low)} low-CTR segments (bottom quartile).")
            if 'roas' in p.columns:
                high = p[p['roas'] > p['roas'].quantile(0.8)]
                if len(high) > 0:
                    recs.append(f"Scale {len(high)} high-ROAS segments (top quintile).")
        if 'clustered_queries' in self.data and 'ads' in self.data:
            allc = set(self.data['clustered_queries']['cluster_id'].unique())
            withads = set(self.data['ads']['cluster_id'].unique()) if 'cluster_id' in self.data['ads'].columns else set()
            missing = allc - withads
            if missing:
                recs.append(f"Create ads for {len(missing)} uncovered clusters.")
        if not recs:
            recs = [
                "A/B test headline variants from the generator.",
                "Monitor performance for a week and re-run.",
                "Try a different brand or goal focus."
            ]
        if any(k in query for k in ['next', 'priority', 'first']):
            lines.append("Priority Actions:")
            for i, r in enumerate(recs[:3], 1):
                lines.append(f"{i}. {r}")
        else:
            lines += recs
        return "\n".join(lines)

    def handle_visualization_query(self, query):
        if not any(k in self.data for k in ['performance','clustered_queries','ads']):
            return "No data available for visualization."
        plt.figure(figsize=(10,6))
        if 'ctr' in query and 'distribution' in query and 'performance' in self.data and 'ctr' in self.data['performance'].columns:
            p = self.data['performance']
            plt.hist(p['ctr'], bins=30, edgecolor='black')
            plt.xlabel('CTR'); plt.ylabel('Count'); plt.title('CTR Distribution')
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = self.output_dir / f"ctr_distribution_{ts}.png"
            plt.savefig(path); plt.close()
            return f"Visualization saved to: {path}"
        return "Please specify what you'd like to visualize (e.g., 'visualize CTR distribution')."

    # ---------------------------------------------------------------------------------
    # Focus + commands
    # ---------------------------------------------------------------------------------
    def handle_focus_command(self, query):
        q = query.lower()
        if 'cluster' in q:
            m = re.search(r'cluster\s*(\d+)', q)
            if m:
                cid = int(m.group(1))
                self.context["current_cluster"] = cid
                self.context["current_brand"] = None
                return f"Now focusing on Cluster {cid}."
        elif 'brand' in q:
            m = re.search(r'brand\s*([\w\-]+)', q)
            if m:
                b = m.group(1)
                self.context["current_brand"] = b
                self.context["current_cluster"] = None
                return f"Now focusing on Brand {b}."
        elif 'clear' in q:
            self.context["current_cluster"] = None
            self.context["current_brand"] = None
            return "Focus cleared."
        return "Specify what to focus on (e.g., 'focus cluster 3' or 'focus brand 1md')."

    def handle_sql_command(self, sql_text: str) -> str:
        """Run user-provided SQL with guardrails."""
        if not self.snowflake_enabled:
            return "Snowflake not available."
        df, err = self.fetch_from_snowflake(sql_text)
        if err:
            return f"Error: {err}"
        return self._format_df_answer(df, sql_hint=sql_text)

    # ---------------------------------------------------------------------------------
    # Main dispatcher
    # ---------------------------------------------------------------------------------
    def process_query(self, query: str) -> str:
        q = query.strip()
        ql = q.lower()
        self.context["last_query"] = q

        # Exit
        if ql in {'exit','quit','bye','q'}:
            return "exit"

        # Help
        if ql in {'help','?','commands'}:
            return self.show_help()

        # Focus
        if ql.startswith('focus'):
            return self.handle_focus_command(q)

        # Power user: raw SQL
        if ql.startswith('/sql '):
            sql = q[5:].strip()
            return self.handle_sql_command(sql)

        # 1) Try LLM router for ANY question (preferred path)
        try:
            routed = self.llm_route_and_answer(q)
            if routed:
                return routed
        except Exception as e:
            print("Router failed, falling back. Error:", e)

        # 2) Fall back to rule-based handlers
        try:
            if any(t in ql for t in ['how many','count','total','number']):
                return self.handle_count_query(ql)
            elif any(t in ql for t in ['overall performance', 'overall performance summary', 'performance summary']):
                return self.overall_performance_summary()
            elif any(t in ql for t in ['performance','ctr','roas','metrics']):
                return self.handle_performance_query(ql)
            elif any(t in ql for t in ['best','top','highest','worst','lowest']):
                return self.handle_ranking_query(ql)
            elif any(t in ql for t in ['cluster','segment']):
                return self.handle_cluster_query(ql)
            elif any(t in ql for t in ['ad','ads','creative','headline']):
                return self.handle_ads_query(ql)
            elif any(t in ql for t in ['insight','summary','overview']):
                return self.handle_insights_query(ql)
            elif any(t in ql for t in ['recommend','suggestion','what should','next step']):
                return self.handle_recommendations_query(ql)
            elif any(t in ql for t in ['visualize','plot','chart','graph','show me']):
                return self.handle_visualization_query(ql)
        except Exception as e:
            print("Error in handlers:", e, traceback.format_exc())
            return f"I hit an error handling that: {e}"

        # 3) Default fallback message
        return ("I didn't quite catch that. You can ask anything (natural language), "
                "or run a Snowflake query with `/sql SELECT ...`. Type 'help' for examples.")

    # ---------------------------------------------------------------------------------
    # Help
    # ---------------------------------------------------------------------------------
    def show_help(self):
        return """
 Google Ads LLM Optimizer Chat — Help

You can ask any question in natural language. The assistant will choose to:
 • answer directly,
 • analyze local output data, or
 • generate & run a safe Snowflake SQL query.

Examples:
 • "How many ad clusters do we have this month?"
 • "Top 10 clusters by CTR for 1MD last quarter"
 • "What’s driving low ROAS for TruAlchemy?"
 • "Show sample search queries for cluster 12"
 • "Summarize performance trends by brand"
 • "Current CTR vs ROAS correlation?"
 • "overall performance summary"

Power-user:
 • /sql SELECT COUNT(*) FROM CORE.SANDBOX.JOINED_GSC_ADS WHERE source='ads';
   (Only SELECT is allowed; dangerous statements are blocked automatically.)

Context:
 • focus cluster 12   | focus brand 1md   | clear focus

Type 'exit' to quit.
""".strip()


# =====================================================================================
# Main
# =====================================================================================

def main():
    print("\n" + "=" * 60)
    print("  Google Ads LLM Optimizer — Chat Interface (Free-form + Snowflake)")
    print("=" * 60)
    chat = GoogleAdsOptimizerChat()
    print("\nAsk me anything about your ads/clusters/performance.")
    print("Type 'help' for examples or 'exit' to quit.\n")
    while True:
        try:
            query = input("\nYou: ").strip()
            if not query:
                continue
            resp = chat.process_query(query)
            if resp == "exit":
                print("\nThanks for chatting. Goodbye!")
                break
            print(f"\nAssistant:\n{resp}")
        except KeyboardInterrupt:
            print("\n\nChat session ended by user. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\nPlease try again.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal error: {e}")
        traceback.print_exc()
