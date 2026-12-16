# Station AQI pilot studies

The early experiments compared a GRU forecasting the AQI level directly with a GRU forecasting the change from the last reading. Five city-year cases qualified for evaluation in 2024–25. The residual model gave a higher error at the 30-label budget and a lower error at 90 labels.

| Fine-tuned GRU | 30 labels, macro MAE | 90 labels, macro MAE |
| --- | ---: | ---: |
| [Level](evidence/official_experiments_corrected_v2/macro_summary.csv) | 23.73 | 26.59 |
| [Residual](evidence/core_residual_sensitivity/macro_summary.csv) | 28.70 | 22.23 |

Treat this comparison as exploratory. The [validation diagnostics](evidence/core_development_diagnostics/scope.json) reused validation windows after the pilot outcomes had been seen. The [Ridge probes](evidence/official_eda_2026_11_01/development_probes/) used observations through 2023. For the final benchmark, use the [project notebook](../AFML_Demo.ipynb).

## Check the evidence

From the repository root, run `python pilots/verify.py` with Python 3.12. It checks the one-day forecast horizon, detects repeated forecasts and reconstructs the per-run errors, city-year averages and macro averages from 8,680 daily predictions per experiment. It only needs the Python standard library.

## Rebuild the pilot data and run the models

Use the [project environment](../docs/REPRODUCE.md) and download [CPCB_AQI_Source_Release_v1.zip](https://github.com/arjunsrikanthh/afml-course-project/releases/download/study-v1.0.0/CPCB_AQI_Source_Release_v1.zip). The preparation script checks the release digest and restores the original names of the 37 pilot workbooks using [their checksums](workbooks.json).

```sh
python pilots/prepare.py /path/to/CPCB_AQI_Source_Release_v1.zip
python pilots/scripts/official_development_probes.py
python pilots/scripts/core_development_diagnostics.py
for model in official_experiments_corrected_v2 core_residual_sensitivity
do
    python "pilots/scripts/$model.py" --freeze-config
    python "pilots/scripts/$model.py"
done
```

The normalized `pilots/data/official/normalized/station_day_aqi.csv` has SHA-256 `c0841c20c40dc78616d9c7f0374c75066eb61d8c346839dd7119d7eb4d3885d0`. New runs write to `pilots/results/`. Compare those with `pilots/evidence/` to examine differences across environments.
