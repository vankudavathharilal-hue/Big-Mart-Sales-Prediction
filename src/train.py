from pathlib import Path
import json, argparse, time
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
ROOT=Path(__file__).resolve().parents[1]
TARGET='Item_Outlet_Sales'
def clean(df):
    df=df.copy()
    df['Item_Fat_Content']=df['Item_Fat_Content'].replace({'LF':'Low Fat','low fat':'Low Fat','reg':'Regular'})
    df['Item_Visibility']=df['Item_Visibility'].replace(0,np.nan)
    df['Item_Prefix']=df['Item_Identifier'].str[:2]
    return df.drop(columns=['Item_Identifier'])
def metrics(y,p):
    return {'MAE':float(mean_absolute_error(y,p)), 'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'R2':float(r2_score(y,p))}
def run(track=False):
    raw=pd.read_csv(ROOT/'data/raw/bigmart.csv').drop_duplicates().reset_index(drop=True)
    assert raw[TARGET].notna().all()
    X=clean(raw.drop(columns=TARGET)); y=raw[TARGET]
    a,b=train_test_split(np.arange(len(raw)),test_size=.2,random_state=42)
    nums=X.select_dtypes(include='number').columns.tolist(); cats=X.select_dtypes(exclude='number').columns.tolist()
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)])
    candidates={'Linear Regression':LinearRegression(),'Random Forest':RandomForestRegressor(n_estimators=120,min_samples_leaf=5,random_state=42,n_jobs=2),'Histogram Gradient Boosting':HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,random_state=42),'XGBoost':XGBRegressor(n_estimators=200,max_depth=3,learning_rate=.05,random_state=42,n_jobs=2)}
    if track:
        import mlflow
        mlflow.set_tracking_uri((ROOT/'mlruns').as_uri()); mlflow.set_experiment('BigMart regression')
    rows=[]; fitted={}
    for name,est in candidates.items():
        start=time.time(); pipe=Pipeline([('preprocess',pre),('model',est)])
        from sklearn.base import clone
        pipe=clone(pipe)
        cv=cross_validate(pipe,X.iloc[a],y.iloc[a],cv=KFold(5,shuffle=True,random_state=42),scoring='neg_root_mean_squared_error',n_jobs=1)
        pipe.fit(X.iloc[a],y.iloc[a]); fitted[name]=pipe
        row={'Model':name,'CV_RMSE':float(-cv['test_score'].mean()),'CV_RMSE_SD':float(cv['test_score'].std()),'Seconds':time.time()-start}; rows.append(row)
        if track:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({'model':name,'seed':42,'folds':5}); mlflow.log_metrics({k:v for k,v in row.items() if k!='Model'})
    comparison=pd.DataFrame(rows).sort_values('CV_RMSE'); best=comparison.iloc[0]['Model']; model=fitted[best]
    pred=model.predict(X.iloc[b]); score=metrics(y.iloc[b],pred)
    joblib.dump(model,ROOT/'models/best_model.joblib')
    info={'best_model':best,'train_rows':len(a),'test_rows':len(b),'baseline':metrics(y.iloc[b],np.repeat(y.iloc[a].mean(),len(b))),**score}
    (ROOT/'reports/metrics.json').write_text(json.dumps(info,indent=2)); comparison.to_csv(ROOT/'reports/model_comparison.csv',index=False)
    sales=raw.copy(); sales.insert(0,'Row_ID',np.arange(len(raw))); sales['Item_Fat_Content']=sales['Item_Fat_Content'].replace({'LF':'Low Fat','low fat':'Low Fat','reg':'Regular'}); sales.to_csv(ROOT/'powerbi/sales.csv',index=False)
    hold=sales.iloc[b].copy(); hold['Predicted_Sales']=pred; hold['Residual']=hold[TARGET]-pred; hold['Absolute_Error']=hold.Residual.abs(); hold['Squared_Error']=hold.Residual**2; hold.to_csv(ROOT/'powerbi/test_predictions.csv',index=False)
    comparison.to_csv(ROOT/'powerbi/model_comparison.csv',index=False); pd.DataFrame([info|{'baseline':None}]).drop(columns='baseline').to_csv(ROOT/'powerbi/test_metrics.csv',index=False)
    clean(raw).assign(Split=np.where(np.isin(np.arange(len(raw)),b),'test','train')).to_csv(ROOT/'data/processed/cleaned.csv',index=False)
    if track:
        with mlflow.start_run(run_name='Selected model holdout'):
            mlflow.log_param('model',best); mlflow.log_metrics(score); mlflow.log_artifact(str(ROOT/'models/best_model.joblib')); mlflow.log_artifact(str(ROOT/'reports/metrics.json'))
    print(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mlflow',action='store_true'); run(p.parse_args().mlflow)
