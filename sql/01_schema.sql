CREATE TABLE IF NOT EXISTS dim_models (
    model_id VARCHAR PRIMARY KEY,
    architecture VARCHAR,
    params_billions DOUBLE NOT NULL,
    precision_dtype VARCHAR,
    quality_score DOUBLE,
    estimated_vram_gb DOUBLE
);

CREATE TABLE IF NOT EXISTS dim_hardware_profiles (
    gpu_id VARCHAR PRIMARY KEY,
    vram_capacity_gb DOUBLE NOT NULL,
    tdp_watts INTEGER NOT NULL,
    hourly_cost_usd DOUBLE NOT NULL,
    throughput_factor DOUBLE DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS dim_carbon_grid (
    region_code VARCHAR PRIMARY KEY,
    country_name VARCHAR NOT NULL,
    cloud_provider VARCHAR,
    carbon_intensity_g_kwh DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_benchmarks (
    benchmark_id INTEGER PRIMARY KEY,
    model_id VARCHAR REFERENCES dim_models(model_id),
    gpu_id VARCHAR REFERENCES dim_hardware_profiles(gpu_id),
    tokens_per_second DOUBLE NOT NULL,
    ttft_ms DOUBLE,
    energy_wh_per_1k_tokens DOUBLE NOT NULL,
    is_empirical BOOLEAN DEFAULT FALSE
);