import pandas as pd
import joblib
from src.train import ROOT,clean,TARGET

def test_prediction():
    raw=pd.read_csv(ROOT/'data/raw/bigmart.csv'); x=clean(raw.drop(columns=TARGET).head(5)); model=joblib.load(ROOT/'models/best_model.joblib'); assert len(model.predict(x))==5

def test_holdout():
    p=pd.read_csv(ROOT/'powerbi/test_predictions.csv'); assert p.Row_ID.is_unique; assert len(p)==1705
