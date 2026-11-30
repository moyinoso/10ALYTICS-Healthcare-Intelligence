# 10ALYTICS Health Hackathon — Fast Start

## Run
From this folder in PowerShell:

```powershell
python -m pip install pandas
python 05_scripts/prepare_data.py
```

## Outputs
- `04_prepared_data/performance_enriched.csv` — quarterly system performance joined to dimensions.
- `04_prepared_data/workforce_enriched.csv` — annual workforce records joined to dimensions. Kept at annual grain.
- `04_prepared_data/system_infrastructure.csv` — static hospital and population measures.
- `04_prepared_data/kpi_source_checks.json` — KPIs recalculated from source rows for comparison.
- `04_prepared_data/validation_checks.csv` — primary-key, foreign-key and consistency checks.

Important: Do not join performance and workforce facts directly. Do not sum static hospital counts after joining them to quarterly performance. Workforce data is annual Q4; do not interpolate it to quarters.
