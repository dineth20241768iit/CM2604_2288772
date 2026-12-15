# <div align=center >CM2604 - Machine learning coursework </div>
## <div align=center >Telco Customer Churn Prediction</div>

---

## Project structure
``` powershell
data/raw/              original CSV (never edited)
data/processed/        cleaned data written by notebook 01
notebooks/             01 corpus preparation + EDA | 02 modelling + evaluation | 03 ethics + monitoring
src/_2288772/          reusable code: config, data (cleaning + feature engineering), modelling, fairness
reports/figures/       every figure used in the report (PNG, 200 dpi)
reports/results/       every table as CSV (metrics, tuning, fairness, drift ...)
models/                final_model.joblib (selected pipeline + threshold)
REPORT_GUIDE.md        how to write the report from these results
export_appendix.py     exports all source code as text for the report appendix
```
## Reproduce
This project was developed using jetbrains pyCharm. I recommend you open the project in pyCharm since the .idea files will automatically configure the environment for testing. this project alos uses uv instead of pip. the IDE will resolve the dependencies before testing. if in any case the IDE fails to do that, run:

```powershell
uv sync
```
in the integrated terminal to synchronize the packages from te packages.toml file. uv and its files are NOT to be changed.

## Testing
Execute the files in this order:
1. 01_eda_and_corpus_preparation.py
2. 02_modelling_and_evaluation.py
3. 03_ethics_and_monitoring.py
