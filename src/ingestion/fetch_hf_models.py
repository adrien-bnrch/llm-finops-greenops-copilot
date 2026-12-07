from pathlib import Path
import duckdb
import pandas as pd
from datasets import load_dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data" / "warehouse.duckdb"
SQL_DIR = ROOT_DIR / "sql"


def load_hf_models(limit: int = 150) -> pd.DataFrame:
    print("Téléchargement du dataset Hugging Face (open-llm-leaderboard/contents)...")
    ds = load_dataset("open-llm-leaderboard/contents", split="train")
    df = ds.to_pandas()

    # Détection robuste des colonnes selon la version du dataset
    name_col = "fullname" if "fullname" in df.columns else df.columns[0]
    score_col = next((c for c in df.columns if "Average" in c), None)
    params_col = next((c for c in df.columns if "Params" in c), None)
    arch_col = next((c for c in df.columns if "Architecture" in c), None)
    prec_col = next((c for c in df.columns if "Precision" in c), None)

    cleaned = pd.DataFrame({
        "model_id": df[name_col].astype(str),
        "architecture": df[arch_col].astype(str) if arch_col else "Unknown",
        "params_billions": pd.to_numeric(df[params_col], errors="coerce"),
        "precision_dtype": df[prec_col].astype(str) if prec_col else "bfloat16",
        "quality_score": pd.to_numeric(df[score_col], errors="coerce"),
    })

    cleaned = (
        cleaned.dropna(subset=["model_id", "params_billions", "quality_score"])
        .query("0.5 <= params_billions <= 72.0")
        .drop_duplicates(subset=["model_id"])
        .sort_values(by="quality_score", ascending=False)
        .head(limit)
        .copy()
    )

    # Estimation VRAM : ~2 Go par milliard de paramètres en FP16/BF16 + 20% overhead KV-cache
    cleaned["estimated_vram_gb"] = (cleaned["params_billions"] * 2.0 * 1.2).round(2)
    return cleaned


def get_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    hardware_df = pd.DataFrame([
        {"gpu_id": "NVIDIA_T4_16GB", "vram_capacity_gb": 16.0, "tdp_watts": 70, "hourly_cost_usd": 0.53, "throughput_factor": 0.65},
        {"gpu_id": "NVIDIA_L4_24GB", "vram_capacity_gb": 24.0, "tdp_watts": 72, "hourly_cost_usd": 0.80, "throughput_factor": 1.00},
        {"gpu_id": "NVIDIA_A10G_24GB", "vram_capacity_gb": 24.0, "tdp_watts": 150, "hourly_cost_usd": 1.21, "throughput_factor": 1.15},
        {"gpu_id": "NVIDIA_A100_80GB", "vram_capacity_gb": 80.0, "tdp_watts": 400, "hourly_cost_usd": 3.67, "throughput_factor": 2.60},
        {"gpu_id": "NVIDIA_H100_80GB", "vram_capacity_gb": 80.0, "tdp_watts": 700, "hourly_cost_usd": 6.98, "throughput_factor": 4.80},
        {"gpu_id": "CPU_XEON_8VCPU", "vram_capacity_gb": 32.0, "tdp_watts": 85, "hourly_cost_usd": 0.34, "throughput_factor": 0.25},
    ])

    carbon_df = pd.DataFrame([
        {"region_code": "eu-west-3", "country_name": "France (Paris)", "cloud_provider": "AWS / GCP", "carbon_intensity_g_kwh": 52.0},
        {"region_code": "eu-north-1", "country_name": "Suède (Stockholm)", "cloud_provider": "AWS", "carbon_intensity_g_kwh": 28.0},
        {"region_code": "eu-central-1", "country_name": "Allemagne (Francfort)", "cloud_provider": "AWS / GCP", "carbon_intensity_g_kwh": 340.0},
        {"region_code": "us-east-1", "country_name": "États-Unis (Virginie)", "cloud_provider": "AWS", "carbon_intensity_g_kwh": 370.0},
        {"region_code": "ap-south-1", "country_name": "Inde (Mumbai)", "cloud_provider": "AWS", "carbon_intensity_g_kwh": 630.0},
    ])
    return hardware_df, carbon_df


def build_initial_benchmarks(models_df: pd.DataFrame, hardware_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bench_id = 1
    for _, m in models_df.iterrows():
        for _, h in hardware_df.iterrows():
            if m["estimated_vram_gb"] <= h["vram_capacity_gb"]:
                # Loi d'échelle initiale : débit inversement proportionnel à la taille du modèle
                tps = round((320.0 / max(m["params_billions"], 0.8)) * h["throughput_factor"], 2)
                ttft = round(45.0 + (m["params_billions"] * 12.0) / h["throughput_factor"], 1)
                # Énergie (Wh) pour 1000 tokens = Puissance (W) * Temps (h)
                hours_for_1k = (1000.0 / tps) / 3600.0
                energy_wh = round((h["tdp_watts"] * 0.85) * hours_for_1k, 4)

                rows.append({
                    "benchmark_id": bench_id,
                    "model_id": m["model_id"],
                    "gpu_id": h["gpu_id"],
                    "tokens_per_second": tps,
                    "ttft_ms": ttft,
                    "energy_wh_per_1k_tokens": energy_wh,
                    "is_empirical": False,
                })
                bench_id += 1
    return pd.DataFrame(rows)


def main() -> None:
    models_df = load_hf_models(limit=150)
    hardware_df, carbon_df = get_reference_tables()
    benchmarks_df = build_initial_benchmarks(models_df, hardware_df)

    con = duckdb.connect(str(DB_PATH))
    con.execute((SQL_DIR / "01_schema.sql").read_text(encoding="utf-8"))
    con.execute((SQL_DIR / "02_views.sql").read_text(encoding="utf-8"))

    # Réinitialisation propre des données
    con.execute("DELETE FROM fact_benchmarks")
    con.execute("DELETE FROM dim_models")
    con.execute("DELETE FROM dim_hardware_profiles")
    con.execute("DELETE FROM dim_carbon_grid")

    con.register("models_df", models_df)
    con.register("hardware_df", hardware_df)
    con.register("carbon_df", carbon_df)
    con.register("benchmarks_df", benchmarks_df)

    con.execute("INSERT INTO dim_models SELECT * FROM models_df")
    con.execute("INSERT INTO dim_hardware_profiles SELECT * FROM hardware_df")
    con.execute("INSERT INTO dim_carbon_grid SELECT * FROM carbon_df")
    con.execute("INSERT INTO fact_benchmarks SELECT * FROM benchmarks_df")

    empirical_csv = ROOT_DIR / "data" / "raw" / "empirical_benchmarks.csv"
    if empirical_csv.exists():
        emp_df = pd.read_csv(empirical_csv)
        max_id = con.execute("SELECT COALESCE(MAX(benchmark_id), 0) FROM fact_benchmarks").fetchone()[0]

        for idx, row in emp_df.iterrows():
            vram_est = round(row["params_billions"] * 2.0 * 1.2, 2)
            con.execute("""
                INSERT INTO dim_models VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (model_id) DO UPDATE SET quality_score = EXCLUDED.quality_score
            """, [row["model_id"], row["architecture"], row["params_billions"], row["precision_dtype"], row["quality_score"], vram_est])

            con.execute("DELETE FROM fact_benchmarks WHERE model_id = ? AND gpu_id = ?", [row["model_id"], row["gpu_id"]])
            con.execute("""
                INSERT INTO fact_benchmarks VALUES (?, ?, ?, ?, ?, ?, TRUE)
            """, [max_id + idx + 1, row["model_id"], row["gpu_id"], row["tokens_per_second"], row["ttft_ms"], row["energy_wh_per_1k_tokens"]])

        print(f"\nMesures empiriques CodeCarbon intégrées : {len(emp_df)} modèles calibrés (is_empirical = TRUE).")
    
    sample = con.execute("""
        SELECT model_id, gpu_id, country_name, quality_score, cost_per_1m_tokens_usd, co2_g_per_1m_tokens
        FROM v_model_unit_economics
        WHERE region_code = 'eu-west-3'
        ORDER BY quality_score DESC
        LIMIT 5
    """).df()

    print(f"\nBase DuckDB générée avec succès : {DB_PATH}")
    print(f"Modèles chargés : {len(models_df)} | Scénarios GPU : {len(benchmarks_df)}\n")
    print("Top 5 modèles (déploiement Paris - eu-west-3) :")
    print(sample.to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()