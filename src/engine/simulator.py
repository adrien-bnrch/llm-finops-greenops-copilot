from dataclasses import dataclass
from pathlib import Path
import duckdb
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data" / "warehouse.duckdb"


@dataclass
class WorkloadConfig:
    daily_requests: int = 50_000
    avg_input_tokens: int = 400
    avg_output_tokens: int = 150
    region_code: str = "eu-west-3"
    min_quality_score: float = 35.0
    max_ttft_ms: float = 500.0
    api_reference_cost_per_1m: float = 2.50  # Tarif moyen API externe ($ / 1M tokens)


def get_available_regions(db_path: Path = DB_PATH) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    df = con.execute("""
        SELECT region_code, country_name, carbon_intensity_g_kwh
        FROM dim_carbon_grid
        ORDER BY carbon_intensity_g_kwh ASC
    """).df()
    con.close()
    return df


def run_simulation(config: WorkloadConfig, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Calcule le ROI financier, le point mort (break-even) et l'empreinte CO2 par modèle."""
    con = duckdb.connect(str(db_path), read_only=True)
    query = """
        SELECT
            v.model_id,
            v.params_billions,
            v.quality_score,
            v.gpu_id,
            v.region_code,
            v.country_name,
            v.tokens_per_second,
            b.ttft_ms,
            h.hourly_cost_usd,
            v.cost_per_1m_tokens_usd,
            v.co2_g_per_1m_tokens,
            v.is_empirical
        FROM v_model_unit_economics v
        JOIN fact_benchmarks b ON v.model_id = b.model_id AND v.gpu_id = b.gpu_id
        JOIN dim_hardware_profiles h ON v.gpu_id = h.gpu_id
        WHERE v.region_code = ?
          AND v.quality_score >= ?
          AND b.ttft_ms <= ?
    """
    df = con.execute(
        query, [config.region_code, config.min_quality_score, config.max_ttft_ms]
    ).df()
    con.close()

    if df.empty:
        return df

    total_tokens_per_req = config.avg_input_tokens + config.avg_output_tokens
    daily_tokens = config.daily_requests * total_tokens_per_req
    monthly_tokens = daily_tokens * 30
    annual_tokens = daily_tokens * 365

    # 1. Coût d'un GPU dédié 24/7 (730h/mois) vs API pay-per-token
    df["dedicated_monthly_cost_usd"] = (df["hourly_cost_usd"] * 730).round(2)
    df["api_monthly_cost_usd"] = round((monthly_tokens / 1_000_000) * config.api_reference_cost_per_1m, 2)
    df["monthly_savings_usd"] = (df["api_monthly_cost_usd"] - df["dedicated_monthly_cost_usd"]).round(2)

    # 2. Point mort (break-even) : nombre de requêtes/jour où le GPU devient moins cher que l'API
    cost_api_per_req = (total_tokens_per_req / 1_000_000) * config.api_reference_cost_per_1m
    daily_gpu_cost = df["hourly_cost_usd"] * 24
    df["breakeven_daily_requests"] = (daily_gpu_cost / cost_api_per_req).round(0).astype(int)

    # 3. Capacité maximale d'un seul GPU (requêtes/jour) et taux d'utilisation
    max_daily_output_tokens = df["tokens_per_second"] * 86_400
    daily_output_tokens = config.daily_requests * config.avg_output_tokens
    df["gpu_utilization_pct"] = ((daily_output_tokens / max_daily_output_tokens) * 100).round(1)

    # 4. Empreinte carbone annuelle (kg CO2eq) et équivalent km en voiture (~120g CO2/km)
    df["annual_co2_kg"] = (((annual_tokens / 1_000_000) * df["co2_g_per_1m_tokens"]) / 1000).round(2)
    df["equivalent_car_km"] = (df["annual_co2_kg"] * 1000 / 120).round(0).astype(int)

    # Score composite d'efficience (Qualité / Coût unitaire)
    df["efficiency_index"] = (df["quality_score"] / df["cost_per_1m_tokens_usd"]).round(2)

    return df.sort_values(by=["monthly_savings_usd", "quality_score"], ascending=[False, False])


if __name__ == "__main__":
    cfg = WorkloadConfig(daily_requests=100_000, region_code="eu-west-3")
    res = run_simulation(cfg)
    cols = ["model_id", "gpu_id", "quality_score", "dedicated_monthly_cost_usd", "monthly_savings_usd", "annual_co2_kg"]
    print(res[cols].head(5).to_string(index=False))