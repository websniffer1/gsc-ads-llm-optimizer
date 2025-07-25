# Google Ads LLM Optimizer: Architecture & Workflow

This repository contains the foundational code and architecture for leveraging Large Language Models (LLMs) to optimize Google Ads performance. The primary goal is to analyze current and historical search query performance, identify trends, and automatically generate new ad groups and ad copy based on semantic similarity and high-performing query sets.

## Project Overview

The system integrates data from Google Search Console (GSC) and Google Ads to provide a comprehensive view of search query performance. LLMs are then employed for advanced analysis, trend interpretation, and creative generation, aiming to enhance ad group granularity and campaign effectiveness.

## Proposed System Architecture

The following diagram illustrates the end-to-end data flow and LLM integration within the system:

```mermaid
graph TD
    A[Google Search Console - Snowflake] --> B{Data Ingestion}
    C[Google Ads API - Paid Search Queries] --> B
    B --> D[Raw Data Storage - Snowflake Tables]
    D --> E[Data Preprocessing & Feature Engineering]
    E --> F[Query Tokenization & Embedding Generation]
    F --> G[LLM for Trend Interpretation & Anomaly Detection]
    F --> H[Semantic Similarity Grouping]
    G --> I[LLM for Ad Group Naming & Copy Generation]
    H --> I
    I --> J[Ad Group & Keyword Recommendation Engine]
    J --> K[Google Ads API - Campaign Management]
    K --> L[Performance Monitoring & Feedback Loop]
```

<details>
<summary>Alternative: View as ASCII diagram</summary>

```
┌─────────────────────────┐     ┌──────────────────────────┐
│  Google Search Console  │     │    Google Ads API        │
│     (Snowflake)         │     │  (Paid Search Queries)   │
└───────────┬─────────────┘     └────────────┬─────────────┘
            │                                 │
            └────────────┬────────────────────┘
                         │
                    ┌────▼─────┐
                    │   Data   │
                    │ Ingestion│
                    └────┬─────┘
                         │
              ┌──────────▼──────────────┐
              │  Raw Data Storage       │
              │  (Snowflake Tables)     │
              └──────────┬──────────────┘
                         │
              ┌──────────▼──────────────┐
              │ Data Preprocessing &    │
              │ Feature Engineering     │
              └──────────┬──────────────┘
                         │
              ┌──────────▼──────────────┐
              │ Query Tokenization &    │
              │ Embedding Generation    │
              └─────┬──────────┬────────┘
                    │          │
        ┌───────────▼──┐   ┌───▼────────────────┐
        │ LLM for Trend│   │ Semantic Similarity│
        │ Interpretation│   │     Grouping       │
        └───────┬───────┘   └─────────┬──────────┘
                │                     │
                └──────────┬──────────┘
                           │
              ┌────────────▼────────────┐
              │ LLM for Ad Group Naming │
              │   & Copy Generation     │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │ Ad Group & Keyword      │
              │ Recommendation Engine   │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │ Google Ads API          │
              │ (Campaign Management)   │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │ Performance Monitoring  │
              │   & Feedback Loop       │
              └─────────────────────────┘
```
</details>

## Architectural Stages Breakdown

### 1. Data Ingestion

- **Google Search Console (Snowflake)**: Utilizes existing GSC data stored in Snowflake for organic search performance.

- **Google Ads API**: Pulls paid search query data (impressions, clicks, cost, conversions) from Google Ads accounts. Designed for daily/hourly incremental loads.

### 2. Raw Data Storage (Snowflake Tables)

Dedicated Snowflake tables store raw GSC and Google Ads data, preserving original schema and details.

### 3. Data Preprocessing & Feature Engineering

- **Cleaning & Merging**: Handles data inconsistencies, standardizes text, and joins GSC and Google Ads data (using `sql/join_gsc_ads.sql`) for a unified view.

- **Feature Creation**: Calculates key performance indicators (CTR, Conversion Rate, ROAS), time-based features, and historical aggregations for trend analysis.

### 4. Query Tokenization & Embedding Generation (`src/embeddings.py`)

- Transforms raw search queries into numerical vector embeddings using pre-trained models (e.g., Sentence-BERT) or Gemini's native embedding API. These embeddings capture the semantic meaning of queries.

- Embeddings are stored alongside processed data, potentially in Snowflake.

### 5. LLM for Trend Interpretation & Anomaly Detection (`src/llm_cluster_trend_analysis.py`)

- Feeds preprocessed query data and embeddings to an LLM (Claude/Gemini with fallback).

- Prompts the LLM to identify emerging trends, detect performance anomalies, and summarize insights from the data.

- Outputs textual summaries of trends and flagged anomalies.

### 6. Semantic Similarity Grouping

- Applies clustering algorithms (e.g., K-means from scikit-learn) to query embeddings to group semantically similar search queries.

- Overlays performance data onto these clusters to identify high-performing or underperforming groups.

### 7. LLM for Ad Group Naming & Copy Generation

- Takes clusters of high-performing, semantically similar queries.

- Prompts the LLM to suggest relevant ad group names, compelling ad headlines, descriptions, and potential negative keywords.

### 8. Ad Group & Keyword Recommendation Engine

- Combines LLM outputs with semantic groupings to generate prioritized recommendations for new ad groups, keywords, and ad copy.

- Recommendations are stored for review or direct implementation.

### 9. Google Ads API (Campaign Management)

- Enables programmatic creation of new ad groups, addition of keywords, and upload of ad copy.

- Supports bid adjustments and negative keyword additions.

- Designed for both automated and human-in-the-loop implementation.

### 10. Performance Monitoring & Feedback Loop

- Continuously tracks the performance of implemented changes.

- New performance data is fed back into the system, enabling iterative refinement and continuous optimization.

## Project Milestones / Ticket Mapping

### Completed Milestones

#### Business Logic Clarification & System Refinement
- Define performance level thresholds

- Clarify low-volume query exclusion criteria

- Define historical vs. brand average methodology

- Document seasonal factors

- Create system operation documentation

- Align system logic with business requirements

#### Google Ads Data Pipeline & Historical Analysis Setup
- Pull CTR, ROAS, CPC, conversions

- Calculate historical baselines (30–90 days)

- Aggregate data at brand, product, ad group level

- Test pipeline with sample ad groups

#### Performance Comparison Analysis Engine
- Deviation calculations from baseline

- Average performance benchmarks

- Statistical testing for significance

- Time-based trend analysis

- Alerting for low-volume outliers

- Scoring methodology

- End-to-end testing with mock data

#### Gemini LLM Integration for Query Analysis
- Gemini API integration

- Prompt design for recommendations

- Generate LLM-based performance explanations

- Validate recommendation logic

- Handle API errors & retries

- Test LLM on sample queries

- Optimize prompt engineering for ecommerce

### In Progress

#### Ad Group Optimization & Semantic Analysis
- Semantic similarity clustering

- Cluster-level performance evaluation

- Ad group recommendation engine logic (in progress)

- Validate with test campaigns (TBD)

#### Weekly Reporting System
- Weekly report template

- Automated generation system

- Include LLM explanations in report

- Report delivery via email/dashboard

- Final testing with live performance data

## Getting Started

*[Add installation instructions, requirements, and usage examples here]*

## License

*[Add license information here]*

## Contributing

*[Add contribution guidelines here]*