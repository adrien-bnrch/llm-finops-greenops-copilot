CREATE OR REPLACE VIEW v_model_unit_economics AS
SELECT
    m.model_id,
    m.params_billions,
    m.quality_score,
    h.gpu_id,
    g.region_code,
    g.country_name,
    b.tokens_per_second,
    b.is_empirical,
    ROUND((1000000.0 / NULLIF(b.tokens_per_second, 0) / 3600.0) * h.hourly_cost_usd, 4) AS cost_per_1m_tokens_usd,
    ROUND(b.energy_wh_per_1k_tokens * g.carbon_intensity_g_kwh, 2) AS co2_g_per_1m_tokens
FROM fact_benchmarks b
JOIN dim_models m ON b.model_id = m.model_id
JOIN dim_hardware_profiles h ON b.gpu_id = h.gpu_id
CROSS JOIN dim_carbon_grid g
WHERE m.estimated_vram_gb <= h.vram_capacity_gb;