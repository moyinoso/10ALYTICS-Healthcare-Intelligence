from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "04_prepared_data"
OUT = ROOT / "06_analysis_outputs"
OUT.mkdir(exist_ok=True)

perf = pd.read_csv(DATA / "performance_enriched.csv")
work = pd.read_csv(DATA / "workforce_enriched.csv")
infra = pd.read_csv(DATA / "system_infrastructure.csv")

# Convert key numeric fields safely.
perf_cols = ["beds_per_1000", "icu_occupancy_pct", "ed_4hr_pct",
             "elective_wait_weeks", "excess_mortality_per_100k",
             "health_spend_per_capita_usd"]
work_cols = ["doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct",
             "burnout_index", "international_recruit_pct"]
for c in perf_cols:
    if c in perf:
        perf[c] = pd.to_numeric(perf[c], errors="coerce")
for c in work_cols:
    if c in work:
        work[c] = pd.to_numeric(work[c], errors="coerce")

# 1) Quarterly performance -> system-year summaries (do not mix workforce here).
perf_year = (perf.groupby(["system_id", "system_name", "country_id", "country_name", "year"], as_index=False)
             .agg(
                 beds_per_1000=("beds_per_1000", "mean"),
                 icu_occupancy_pct=("icu_occupancy_pct", "mean"),
                 ed_4hr_pct=("ed_4hr_pct", "mean"),
                 elective_wait_weeks=("elective_wait_weeks", "mean"),
                 excess_mortality_per_100k=("excess_mortality_per_100k", "mean"),
                 health_spend_per_capita_usd=("health_spend_per_capita_usd", "mean"),
             ))
perf_year.to_csv(OUT / "performance_system_year.csv", index=False)

# 2) Annual Q4 workforce stays annual. Use survey_year as the time field.
work_year = (work.groupby(["system_id", "system_name", "country_id", "country_name", "survey_year"], as_index=False)
             .agg(
                 doctors_per_1000=("doctors_per_1000", "mean"),
                 nurses_per_1000=("nurses_per_1000", "mean"),
                 vacancy_rate_pct=("vacancy_rate_pct", "mean"),
                 burnout_index=("burnout_index", "mean"),
                 international_recruit_pct=("international_recruit_pct", "mean"),
             ))
work_year = work_year.rename(columns={"survey_year": "year"})
work_year.to_csv(OUT / "workforce_system_year.csv", index=False)

# 3) Capacity analysis: annual workforce + static infrastructure.
infra_cols = ["system_id", "system_name", "country_id", "country_name",
              "population_thousands", "hospitals_count",
              "hospitals_per_100k", "population_per_hospital"]
infra_use = infra[[c for c in infra_cols if c in infra.columns]].drop_duplicates("system_id")
capacity = work_year.merge(
    infra_use,
    on=["system_id", "system_name", "country_id", "country_name"],
    how="left",
    validate="many_to_one"
)
capacity.to_csv(OUT / "capacity_by_system_year.csv", index=False)

# 4) Pandemic comparison: 2019 baseline, 2022 comparison point, 2024 latest.
# These are selected comparison years, not a claim that 2022 is the peak for every metric.
def year_slice(df, year, fields, year_col="year"):
    part = df[df[year_col] == year][["system_id"] + fields].copy()
    return part.drop_duplicates("system_id").set_index("system_id")

w_fields = ["vacancy_rate_pct", "burnout_index"]
w19 = year_slice(work_year, 2019, w_fields).add_suffix("_2019")
w22 = year_slice(work_year, 2022, w_fields).add_suffix("_2022")
w24 = year_slice(work_year, 2024, w_fields).add_suffix("_2024")
recovery = w19.join(w22, how="outer").join(w24, how="outer").reset_index()

recovery["vacancy_shock_2019_2022_pp"] = recovery["vacancy_rate_pct_2022"] - recovery["vacancy_rate_pct_2019"]
recovery["burnout_change_2019_2022_points"] = recovery["burnout_index_2022"] - recovery["burnout_index_2019"]
denom = recovery["vacancy_rate_pct_2022"] - recovery["vacancy_rate_pct_2019"]
numer = recovery["vacancy_rate_pct_2022"] - recovery["vacancy_rate_pct_2024"]
recovery["vacancy_recovery_rate_2022_2024"] = np.where(denom > 0, numer / denom, np.nan)
recovery["recovery_note"] = np.select(
    [denom.isna(), denom <= 0, recovery["vacancy_rate_pct_2024"] > recovery["vacancy_rate_pct_2022"]],
    ["Missing comparison year", "2022 vacancy was not above 2019 baseline; rate not interpretable", "2024 vacancy is higher than 2022"],
    default="Calculated from 2019 baseline, 2022 comparison and 2024 value"
)
recovery.to_csv(OUT / "pandemic_shock_recovery.csv", index=False)

# 5) Capacity Strain Index for 2024. Five equally weighted risk components.
# Min-max scores are relative to the systems in this dataset, not clinical thresholds.
w24_full = work_year[work_year["year"] == 2024].copy()
score = w24_full.merge(infra_use, on=["system_id", "system_name", "country_id", "country_name"],
                       how="left", validate="one_to_one")
components = {
    "doctor_shortage_risk": ("doctors_per_1000", True),
    "nurse_shortage_risk": ("nurses_per_1000", True),
    "vacancy_risk": ("vacancy_rate_pct", False),
    "burnout_risk": ("burnout_index", False),
    "infrastructure_pressure_risk": ("population_per_hospital", False),
}
for out_col, (source_col, inverse) in components.items():
    x = pd.to_numeric(score[source_col], errors="coerce")
    lo, hi = x.min(), x.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        score[out_col] = np.nan
    else:
        scaled = (x - lo) / (hi - lo) * 100
        score[out_col] = 100 - scaled if inverse else scaled

score_cols = list(components.keys())
score["capacity_strain_index"] = score[score_cols].mean(axis=1)
score["priority_rank"] = score["capacity_strain_index"].rank(method="min", ascending=False)
score["priority_category"] = np.select(
    [
        (score["capacity_strain_index"] >= 60) & (score["vacancy_rate_pct"].notna()),
    ],
    ["Review high-strain systems using recovery results"],
    default="Review"
)
score = score.merge(
    recovery[["system_id", "vacancy_recovery_rate_2022_2024", "recovery_note"]],
    on="system_id", how="left", validate="one_to_one"
)
score["priority_category"] = np.select(
    [
        (score["capacity_strain_index"] >= 60) & (score["vacancy_recovery_rate_2022_2024"] < 0.5),
        (score["capacity_strain_index"] >= 60) & (score["vacancy_recovery_rate_2022_2024"] >= 0.5),
        (score["capacity_strain_index"] < 60) & (score["vacancy_recovery_rate_2022_2024"] < 0.5),
    ],
    ["Critical Priority", "High Strain – Recovering", "Low Strain – Weak Recovery"],
    default="Resilient / review"
)
score = score.sort_values("capacity_strain_index", ascending=False)
score.to_csv(OUT / "capacity_strain_priority_2024.csv", index=False)

# 6) Simple analysis summary and data coverage.
summary = {
    "performance_system_year_rows": int(len(perf_year)),
    "workforce_system_year_rows": int(len(work_year)),
    "systems_with_2024_workforce": int(work_year.loc[work_year.year == 2024, "system_id"].nunique()),
    "systems_with_2019_2022_2024_vacancy": int(recovery.dropna(subset=[
        "vacancy_rate_pct_2019", "vacancy_rate_pct_2022", "vacancy_rate_pct_2024"
    ]).shape[0]),
    "systems_with_valid_vacancy_recovery_rate": int(recovery["vacancy_recovery_rate_2022_2024"].notna().sum()),
    "systems_ranked": int(score["capacity_strain_index"].notna().sum()),
    "capacity_strain_method": "Equal-weight mean of five 0-100 min-max risk scores, normalised across 2024 systems",
    "recovery_method": "(vacancy_2022 - vacancy_2024) / (vacancy_2022 - vacancy_2019); only calculated when 2022 > 2019"
}
pd.Series(summary).to_json(OUT / "analysis_summary.json", indent=2)

print("Analysis outputs created in:", OUT)
print(pd.Series(summary).to_string())
print("\nTop 10 systems by 2024 capacity strain:")
print(score[["system_name", "country_name", "capacity_strain_index", "priority_rank", "priority_category"]].head(10).to_string(index=False))
