from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "01_original_data"
OUT = ROOT / "04_prepared_data"
OUT.mkdir(exist_ok=True)

def load(name):
    path = RAW / name
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)

country = load("country.csv")
dates = load("date.csv")
systems = load("health_system.csv")
performance = load("fact_health_performance.csv")
workforce = load("workforce.csv")

# Basic structural checks
checks = []
def check(label, passed, detail):
    checks.append({"check": label, "status": "PASS" if passed else "FAIL", "detail": str(detail)})

for df, key, label in [
    (country, "country_id", "country primary key"),
    (dates, "date_id", "date primary key"),
    (systems, "system_id", "health system primary key"),
    (performance, "perf_id", "performance primary key"),
    (workforce, "workforce_id", "workforce primary key"),
]:
    check(label, df[key].notna().all() and df[key].is_unique,
          f"{df[key].nunique()} unique values; {df[key].isna().sum()} missing")

for df, key, ref, label in [
    (systems, "country_id", country, "health_system -> country"),
    (performance, "system_id", systems, "performance -> health_system"),
    (performance, "country_id", country, "performance -> country"),
    (performance, "date_id", dates, "performance -> date"),
    (workforce, "system_id", systems, "workforce -> health_system"),
    (workforce, "country_id", country, "workforce -> country"),
    (workforce, "date_id", dates, "workforce -> date"),
]:
    missing = (~df[key].isin(ref[key])).sum()
    check(label, missing == 0, f"{missing} unmatched keys")

# Check country consistency between system and fact tables
sys_country = systems[["system_id", "country_id"]]
pcheck = performance[["system_id", "country_id"]].merge(
    sys_country, on="system_id", suffixes=("_fact", "_system"), validate="many_to_one")
mismatch = (pcheck.country_id_fact != pcheck.country_id_system).sum()
check("performance/system country consistency", mismatch == 0, f"{mismatch} mismatches")

wcheck = workforce[["system_id", "country_id"]].merge(
    sys_country, on="system_id", suffixes=("_workforce", "_system"), validate="many_to_one")
wmismatch = (wcheck.country_id_workforce != wcheck.country_id_system).sum()
check("workforce/system country consistency", wmismatch == 0, f"{wmismatch} mismatches")

# Enrich performance with dimensions; one row remains one system-quarter
perf = (performance
        .merge(systems, on=["system_id", "country_id"], how="left", validate="many_to_one")
        .merge(country, on="country_id", how="left", validate="many_to_one")
        .merge(dates, on="date_id", how="left", validate="many_to_one"))
perf.to_csv(OUT / "performance_enriched.csv", index=False)

# Workforce is annual Q4: join its date only for year/phase metadata; preserve annual grain.
work = (workforce
        .merge(systems, on=["system_id", "country_id"], how="left", validate="many_to_one")
        .merge(country, on="country_id", how="left", validate="many_to_one")
        .merge(dates[["date_id", "year", "quarter", "year_quarter", "pandemic_phase"]],
               on="date_id", how="left", validate="many_to_one"))
work.to_csv(OUT / "workforce_enriched.csv", index=False)

# Static system-level infrastructure measures (do not sum after quarterly joins)
infrastructure = systems.merge(country, on="country_id", how="left", validate="many_to_one")
infrastructure["hospitals_per_100k"] = (
    infrastructure["hospitals_count"] /
    (infrastructure["population_thousands"] * 1000) * 100000
)
infrastructure["population_per_hospital"] = (
    infrastructure["population_thousands"] * 1000 /
    infrastructure["hospitals_count"].replace(0, pd.NA)
)
infrastructure.to_csv(OUT / "system_infrastructure.csv", index=False)

# Executive KPI checks: report values computed from source, not hard-coded targets.
kpis = {
    "total_population_millions_country_reference": float(country["population_millions"].sum()),
    "total_hospitals_health_system_dimension": int(systems["hospitals_count"].sum()),
    "mean_health_spend_per_capita_usd_performance_rows": float(performance["health_spend_per_capita_usd"].mean()),
    "mean_icu_occupancy_pct_performance_rows": float(performance["icu_occupancy_pct"].mean()),
    "mean_elective_wait_weeks_performance_rows": float(performance["elective_wait_weeks"].mean()),
    "performance_rows": int(len(performance)),
    "workforce_rows": int(len(workforce)),
    "workforce_years": sorted(workforce["survey_year"].dropna().astype(int).unique().tolist())
}
with open(OUT / "kpi_source_checks.json", "w") as f:
    json.dump(kpis, f, indent=2)

pd.DataFrame(checks).to_csv(OUT / "validation_checks.csv", index=False)
if any(c["status"] == "FAIL" for c in checks):
    print("VALIDATION HAS FAILURES. Inspect validation_checks.csv")
else:
    print("Structural validation passed.")

print("\nSOURCE KPI CHECKS")
for k, v in kpis.items():
    print(f"{k}: {v}")
print(f"\nPrepared files saved to: {OUT}")
