from src.engine.simulator import WorkloadConfig, run_simulation


def test_simulation_returns_valid_metrics():
    cfg = WorkloadConfig(daily_requests=80_000, region_code="eu-west-3", min_quality_score=30.0)
    df = run_simulation(cfg)
    assert not df.empty, "La simulation doit retourner au moins un modèle compatible."
    assert (df["dedicated_monthly_cost_usd"] > 0).all()
    assert (df["annual_co2_kg"] >= 0).all()


def test_carbon_impact_lower_in_france_than_us():
    df_paris = run_simulation(WorkloadConfig(region_code="eu-west-3"))
    df_virginia = run_simulation(WorkloadConfig(region_code="us-east-1"))
    assert df_paris["annual_co2_kg"].mean() < df_virginia["annual_co2_kg"].mean()