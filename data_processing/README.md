# Survey preprocessing

Run the six scripts from the repository root to produce yearly report-level CSVs for the weekly modeling panel. Access to ONM reports is arranged through Global Flu View.

## Inputs

Set `GFV_SPARK_BASE_PATH` to a private working directory containing the following inputs, or leave it unset to use `data` in the current directory.

| File under the working directory | Required fields |
|---|---|
| `ZIP_code_1.xlsx` | `ZIP`, `State`, `USPS Default City for ZIP`, `Metro (CBSA)` |
| `ZIP_code_2.xlsx` | `ZIP`, `CBSA Code`, `Metro (CBSA)` |
| `weather/Merged weathers/<year>_merged_weather.csv` | `date`, `zipcode`, `ppt`, `tmax`, `tmin` |

The study used ZIP workbooks obtained from [Row Zero](https://rowzero.com/blog/zip-code-to-state-county-metro) and checked against the HUD–USPS ZIP Code Crosswalk Data and USPS City State Product. The weather inputs are prepared daily ZIP-level precipitation and temperature files derived from [PRISM](https://prism.oregonstate.edu/).

## Run

Set `GFV_SPARK_API_URL` to the authorized HTTPS endpoint template supplied for your access, including the literal `{date_range}`. It receives half-open date ranges in `YYYYMMDD-YYYYMMDD` format and returns a JSON `download_url`. If your access uses an Authorization header, set `GFV_SPARK_API_AUTHORIZATION` in your local environment, and the script sends that header with the initial API request. Alternatively, start at step 2 with the existing monthly exports in `step_1/step_1_<year>/step_1_<year>_<month>.csv`.

Run these commands in PowerShell with Python from the analysis environment.

```powershell
foreach ($year in 2020..2024) {
    python data_processing/01_ingest_api.py --year $year
    if ($LASTEXITCODE -ne 0) { throw "Download incomplete for $year" }
}
python data_processing/02_merge_to_yearly.py
python data_processing/03_clean_reports.py
python data_processing/04_standardize_geospatial_data.py
python data_processing/05_join_weather_and_validation.py
python data_processing/06_export_model_features.py
```

The first monthly interval begins in April 2020, and step 2 combines the available files for each year. After downloading, compare the monthly counts from step 2 with the months in the requested period.

Step 3 selects United States reports with recorded male or female gender and age from 0 to under 99 years. A symptom-positive report requires fever and at least one of fatigue, cough, sore throat, headache, shortness of breath, or aches and pains. The analysis codes a blank symptom flag as absent and only a “yes” vaccination response as vaccinated.

Step 4 standardizes ZIPs and attaches geographic labels. Step 5 joins daily precipitation, minimum temperature, and maximum temperature by ZIP and date. For reports missing all three ZIP-level values, it substitutes the same-day mean for each variable across ZIP codes in the Core Based Statistical Area (CBSA). Step 6 uses `WEATHER_POLICY = "drop"`, excludes reports still missing any of the three weather values, and removes duplicate rows on the nine exported fields.

Each yearly export is written to `step_6/step_6_<year>/step_6_<year>.csv`. Place the five yearly exports in one flat directory, set `GFV_SPARK_DATA_DIR` to it for modeling, and keep QA summaries in their separate `summary` directory.
