CREATE OR REPLACE TABLE CORE.SANDBOX.JOINED_GSC_ADS AS 
WITH deduped_ad_groups AS (
    SELECT
        resource_name,
        name AS adgroup,
        campaign_resource_name,
        ROW_NUMBER() OVER (PARTITION BY resource_name ORDER BY __hevo_report_date DESC) AS rn
    FROM
        apis_hevo.api_connections.google_ads_ad_group
    WHERE
        TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
),
deduped_campaigns AS (
    SELECT
        resource_name,
        name AS campaign_name,
        ROW_NUMBER() OVER (PARTITION BY resource_name ORDER BY __hevo_report_date DESC) AS rn
    FROM
        apis_hevo.api_connections.google_ads_campaign
    WHERE
        TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
),
ads_raw AS (
    SELECT
        LOWER(TRIM(search_term)) AS normalized_query,
        TRY_TO_DATE(__hevo_report_date, 'yyyy/mm/dd') AS date,
        ad_group_resource_name,
        SUM(clicks) AS ads_clicks,
        SUM(impressions) AS ads_impressions,
        SUM(conversions) AS ads_conversions,
        SUM(cost_micros) / 1e6 AS ads_cost_usd
    FROM
        core.sources.google_ads_search_term_view
    WHERE
        TO_DATE(__hevo_report_date, 'YYYY/MM/DD') >= DATEADD(MONTH, -4, CURRENT_DATE())
    GROUP BY
        1, 2, 3
),
ads_agg AS (
    SELECT
        a.normalized_query,
        a.date,
        ag.adgroup,
        c.campaign_name,
        CASE 
         WHEN c.campaign_name = 'BW | Search | Creatine' THEN 'ee'
         ELSE LOWER(SPLIT_PART(c.campaign_name, ' | ', 2)) END AS brand_code,
        NULL AS gsc_clicks,
        NULL AS gsc_impressions,
        NULL AS gsc_ctr,
        NULL AS gsc_device,
        NULL AS landing_page,
        a.ads_clicks,
        a.ads_impressions,
        a.ads_conversions,
        a.ads_cost_usd,
        CASE WHEN a.ads_clicks > 0 THEN a.ads_conversions / a.ads_clicks ELSE NULL END AS ads_cvr,
        CASE WHEN a.ads_cost_usd > 0 THEN a.ads_conversions / a.ads_cost_usd ELSE NULL END AS ads_roas,
        CASE WHEN a.ads_clicks > 0 THEN a.ads_cost_usd / a.ads_clicks ELSE NULL END AS ads_cpc,
        CASE WHEN a.ads_conversions > 0 THEN a.ads_cost_usd / a.ads_conversions ELSE NULL END AS ads_cpa,
        'ads' AS source
    FROM
        ads_raw a
    LEFT JOIN
        deduped_ad_groups ag ON a.ad_group_resource_name = ag.resource_name AND ag.rn = 1
    LEFT JOIN
        deduped_campaigns c ON ag.campaign_resource_name = c.resource_name AND c.rn = 1
),
gsc_agg AS (
    SELECT
        LOWER(TRIM(query)) AS normalized_query,
        TO_DATE(date) AS date,
        NULL AS adgroup,
        NULL AS campaign_name,
        LOWER(brand_code) AS brand_code,
        SUM(clicks) AS gsc_clicks,
        SUM(impressions) AS gsc_impressions,
        AVG(ctr) AS gsc_ctr,
        TO_VARCHAR(ARRAY_AGG(DISTINCT device)[0]) AS gsc_device,
        TO_VARCHAR(ARRAY_AGG(DISTINCT page)[0]) AS landing_page,
        NULL AS ads_clicks,
        NULL AS ads_impressions,
        NULL AS ads_conversions,
        NULL AS ads_cost_usd,
        NULL AS ads_cvr,
        NULL AS ads_roas,
        NULL AS ads_cpc,
        NULL AS ads_cpa,
        'gsc' AS source
    FROM
        core.sandbox.google_search_console
    GROUP BY
        1, 2, 5
),
unioned_data AS (
    SELECT * FROM ads_agg
    UNION ALL
    SELECT * FROM gsc_agg
),
-- Calculate the rolling averages
baselines_with_dups AS (
    SELECT
        brand_code,
        normalized_query,
        date,
        AVG(ads_cvr) OVER (
            PARTITION BY normalized_query, brand_code
            ORDER BY date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) AS cvr_30d_avg,
        AVG(ads_roas) OVER (
            PARTITION BY normalized_query, brand_code
            ORDER BY date
            ROWS BETWEEN 89 PRECEDING AND CURRENT ROW
        ) AS roas_90d_avg
    FROM
        unioned_data
    WHERE
        source = 'ads'
),
--- Dedup
baselines AS (
    SELECT
        brand_code,
        normalized_query,
        date,
        cvr_30d_avg,
        roas_90d_avg
    FROM
        baselines_with_dups
    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY normalized_query, brand_code, date
        ORDER BY cvr_30d_avg, roas_90d_avg 
    ) = 1
)
SELECT
    u.*,
    b.cvr_30d_avg,
    b.roas_90d_avg
FROM
    unioned_data u
LEFT JOIN
    baselines b
    ON u.normalized_query = b.normalized_query
    AND u.date = b.date
    AND u.source = 'ads'
    AND u.brand_code = b.brand_code 
ORDER BY
    u.date DESC;
