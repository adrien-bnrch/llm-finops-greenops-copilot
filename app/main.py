import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Permet d'importer src/ quelle que soit la façon dont Streamlit est lancé
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.engine.simulator import (
    WorkloadConfig,
    get_available_regions,
    run_simulation,
)

st.set_page_config(
    page_title="LLM FinOps & GreenOps Copilot",
    page_icon="⚡",
    layout="wide",
)


def build_architecture_memo(config: WorkloadConfig, best_row: pd.Series, region_label: str) -> str:
    """Génère une note de recommandation technique (Architecture Decision Record)."""
    verdict = (
        f"L'auto-hébergement sur **{best_row['gpu_id']}** génère une économie nette de "
        f"**${best_row['monthly_savings_usd']:,.2f}/mois** par rapport à une API externe."
        if best_row["monthly_savings_usd"] > 0
        else f"À ce volume ({config.daily_requests:,} req/jour), l'API externe reste plus économique "
        f"(point mort atteint à **{best_row['breakeven_daily_requests']:,} req/jour**)."
    )

    return f"""# Note de cadrage FinOps & GreenOps — Déploiement LLM
**Date :** {date.today().isoformat()}  
**Région cible :** {region_label} (`{config.region_code}`)

## 1. Hypothèses de charge (Workload)
- **Volume quotidien :** {config.daily_requests:,} requêtes / jour
- **Profil de tokens :** {config.avg_input_tokens} tokens entrée / {config.avg_output_tokens} tokens sortie
- **Exigence qualité minimale :** {config.min_quality_score} / 100 (Open LLM Leaderboard)
- **Latence TTFT maximale :** {config.max_ttft_ms} ms
- **Tarif API de référence :** ${config.api_reference_cost_per_1m:.2f} / 1M tokens

## 2. Architecture recommandée
- **Modèle sélectionné :** `{best_row['model_id']}` ({best_row['params_billions']}B paramètres)
- **Infrastructure GPU :** `{best_row['gpu_id']}` (taux d'utilisation estimé : {best_row['gpu_utilization_pct']}%)
- **Score qualité :** {best_row['quality_score']:.2f} / 100
- **Débit estimé :** {best_row['tokens_per_second']:.1f} tokens/s (TTFT : {best_row['ttft_ms']:.0f} ms)

## 3. Bilan Financier & Empreinte Carbone
- **Coût GPU dédié :** ${best_row['dedicated_monthly_cost_usd']:,.2f} / mois (vs ${best_row['api_monthly_cost_usd']:,.2f} / mois via API)
- **Diagnostic FinOps :** {verdict}
- **Empreinte carbone annuelle :** {best_row['annual_co2_kg']:,.2f} kg CO2eq (soit ~{best_row['equivalent_car_km']:,} km en voiture thermique)
"""


def main() -> None:
    st.title("⚡ LLM FinOps & GreenOps Copilot")
    st.markdown(
        "Simulateur d'aide à la décision pour arbitrer entre **qualité cognitive**, "
        "**coût d'infrastructure cloud** et **empreinte carbone** avant la mise en production d'un LLM."
    )

    db_file = ROOT_DIR / "data" / "warehouse.duckdb"
    if not db_file.exists():
        from src.ingestion.fetch_hf_models import main as init_db
        with st.spinner("Initialisation de la base analytique DuckDB..."):
            init_db()
    
    

    regions_df = get_available_regions()
    region_options = {
        f"{row['country_name']} ({row['carbon_intensity_g_kwh']:.0f} gCO₂/kWh)": row["region_code"]
        for _, row in regions_df.iterrows()
    }

    # --- BARRE LATÉRALE : PARAMÈTRES DU CAS D'USAGE ---
    with st.sidebar:
        st.header("1. Charge applicative")
        daily_requests = st.number_input(
            "Requêtes par jour",
            min_value=1_000,
            max_value=5_000_000,
            value=80_000,
            step=5_000,
        )
        col_in, col_out = st.columns(2)
        with col_in:
            avg_input = st.number_input("Tokens entrée", min_value=50, max_value=32_000, value=450, step=50)
        with col_out:
            avg_output = st.number_input("Tokens sortie", min_value=20, max_value=8_000, value=150, step=25)

        st.header("2. Contraintes & Cloud")
        selected_region_label = st.selectbox("Région d'hébergement", options=list(region_options.keys()), index=0)
        region_code = region_options[selected_region_label]

        min_quality = st.slider("Score qualité minimal (HF)", min_value=20.0, max_value=47.0, value=35.0, step=0.5)
        max_ttft = st.slider("Latence TTFT max (ms)", min_value=100, max_value=2000, value=600, step=50)
        api_cost = st.number_input(
            "Tarif API externe ($ / 1M tokens)",
            min_value=0.10,
            max_value=30.0,
            value=2.50,
            step=0.25,
            help="Permet de calculer le seuil de rentabilité (break-even) face à une API pay-per-token.",
        )

    config = WorkloadConfig(
        daily_requests=int(daily_requests),
        avg_input_tokens=int(avg_input),
        avg_output_tokens=int(avg_output),
        region_code=region_code,
        min_quality_score=float(min_quality),
        max_ttft_ms=float(max_ttft),
        api_reference_cost_per_1m=float(api_cost),
    )

    results_df = run_simulation(config)

    if results_df.empty:
        st.warning(
            "Aucune architecture ne satisfait simultanément ce score qualité et cette contrainte de latence. "
            "Assouplissez le seuil qualité ou augmentez la latence TTFT maximale."
        )
        return

    # Filtrer les configurations où un seul GPU suffit (< 100% d'utilisation) en priorité
    feasible_df = results_df[results_df["gpu_utilization_pct"] <= 100.0]
    display_df = feasible_df if not feasible_df.empty else results_df
    best = display_df.iloc[0]

    # --- SECTION 1 : SYNTHÈSE EXÉCUTIVE (KPI) ---
    st.subheader("Architecture recommandée pour ce cas d'usage")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Modèle & GPU optimal",
        best["model_id"].split("/")[-1],
        delta=f"{best['gpu_id']} • Qualité {best['quality_score']:.1f}",
    )
    k2.metric(
        "Coût GPU mensuel",
        f"${best['dedicated_monthly_cost_usd']:,.2f}",
        delta=f"{best['monthly_savings_usd']:+,.2f} $/mois vs API",
        delta_color="normal" if best["monthly_savings_usd"] >= 0 else "inverse",
    )
    k3.metric(
        "Point mort (Break-even)",
        f"{best['breakeven_daily_requests']:,} req/j",
        delta=f"Charge GPU : {best['gpu_utilization_pct']}%",
        delta_color="off",
    )
    k4.metric(
        "Empreinte carbone / an",
        f"{best['annual_co2_kg']:,.1f} kg CO₂",
        delta=f"≈ {best['equivalent_car_km']:,} km en voiture",
        delta_color="off",
    )

    if best["gpu_utilization_pct"] > 100.0:
        st.info(
            f"Note de dimensionnement : la charge demandée dépasse la capacité d'un seul GPU "
            f"({best['gpu_utilization_pct']}%). Prévoir une réplication horizontale (load balancing)."
        )

    st.divider()

    # --- SECTION 2 : ANALYSE VISUELLE (PARETO & IMPACT RÉGIONAL) ---
    col_chart1, col_chart2 = st.columns([3, 2])

    with col_chart1:
        st.markdown("#### Frontière d'efficience : Qualité vs Coût vs Carbone")
        fig_pareto = px.scatter(
            display_df.head(40),
            x="dedicated_monthly_cost_usd",
            y="quality_score",
            size="annual_co2_kg",
            color="gpu_id",
            hover_name="model_id",
            hover_data={
                "params_billions": True,
                "tokens_per_second": True,
                "annual_co2_kg": ":.2f",
                "monthly_savings_usd": ":+.2f",
            },
            labels={
                "dedicated_monthly_cost_usd": "Coût mensuel GPU dédié ($ USD)",
                "quality_score": "Score Qualité (Open LLM Leaderboard)",
                "gpu_id": "Profil GPU",
                "annual_co2_kg": "CO₂ annuel (kg)",
            },
            height=430,
        )
        fig_pareto.update_layout(margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_pareto, use_container_width="stretch")

    with col_chart2:
        st.markdown("#### Impact carbone selon la région Cloud")
        # Compare le modèle recommandé à travers toutes les régions disponibles
        regional_rows = []
        for _, r in regions_df.iterrows():
            sim_r = run_simulation(
                WorkloadConfig(
                    daily_requests=config.daily_requests,
                    avg_input_tokens=config.avg_input_tokens,
                    avg_output_tokens=config.avg_output_tokens,
                    region_code=r["region_code"],
                    min_quality_score=config.min_quality_score,
                    max_ttft_ms=config.max_ttft_ms,
                    api_reference_cost_per_1m=config.api_reference_cost_per_1m,
                )
            )
            match = sim_r[
                (sim_r["model_id"] == best["model_id"]) & (sim_r["gpu_id"] == best["gpu_id"])
            ]
            if not match.empty:
                regional_rows.append({
                    "Région": r["country_name"],
                    "CO₂ annuel (kg)": float(match.iloc[0]["annual_co2_kg"]),
                })

        if regional_rows:
            reg_comp_df = pd.DataFrame(regional_rows)
            fig_region = px.bar(
                reg_comp_df,
                x="CO₂ annuel (kg)",
                y="Région",
                orientation="h",
                color="CO₂ annuel (kg)",
                color_continuous_scale="Tealgrn",
                height=430,
            )
            fig_region.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_region, use_container_width="stretch")

    # --- SECTION 3 : TABLEAU DÉTAILLÉ & EXPORT DE NOTE D'ARCHITECTURE ---
    st.subheader("Comparatif détaillé des architectures candidates")
    table_cols = [
        "model_id",
        "params_billions",
        "quality_score",
        "gpu_id",
        "tokens_per_second",
        "ttft_ms",
        "dedicated_monthly_cost_usd",
        "monthly_savings_usd",
        "annual_co2_kg",
        "gpu_utilization_pct",
    ]
    st.dataframe(
        display_df[table_cols].head(25),
        use_container_width="stretch",
        hide_index=True,
    )

    st.subheader("Livrable client : Note de cadrage d'architecture")
    memo_md = build_architecture_memo(config, best, selected_region_label)
    with st.expander("Prévisualiser la note de recommandation générée"):
        st.markdown(memo_md)

    st.download_button(
        label="📥 Télécharger la note d'architecture (.md)",
        data=memo_md,
        file_name=f"adr_llm_{best['model_id'].split('/')[-1].lower()}.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()