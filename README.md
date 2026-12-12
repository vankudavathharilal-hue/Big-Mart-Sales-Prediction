# BigMart Retail Intelligence
Python 3.11 or 3.12 recommended. Original supplied dataset included. Regression on item-outlet records, not temporal forecasting.

## Windows / VS Code
Open this folder, then run in PowerShell:
```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```
Pretrained model and actual evaluation exports included. Only load trusted joblib files. To reproduce and log experiments:
```
.venv\Scripts\python.exe -m src.train --mlflow
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri ./mlruns
```
Open MLflow at http://localhost:5000. In another terminal launch JupyterLab with `.venv\Scripts\python.exe -m jupyterlab`. Run notebooks in order. Run tests with `.venv\Scripts\python.exe -m pytest`.

## Method
80/20 random holdout, 5-fold CV on training only, fold-local imputation and encoding, four regressors, best selected by CV RMSE. Holdout evaluated only for selected model. Mean baseline included. No future-time or new-outlet generalization claim. App clips negative predictions to zero for display; metrics use raw predictions. No currency assumed.

## Power BI
See powerbi/README.md. CSVs already populated; PBIX must be created in Power BI Desktop. MLflow logging is optional and requires installed dependencies. Streamlit and MLflow were not available in the build environment, so their runtime interfaces have not been tested there.
