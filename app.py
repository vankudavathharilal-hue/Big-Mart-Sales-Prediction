import streamlit as st
import pandas as pd
import joblib,json
from src.train import ROOT,clean,TARGET
st.set_page_config(page_title='BigMart Intelligence',layout='wide')
st.title('BigMart | Retail intelligence')
raw=pd.read_csv(ROOT/'data/raw/bigmart.csv')
@st.cache_resource
def load_model(): return joblib.load(ROOT/'models/best_model.joblib')
if not (ROOT/'models/best_model.joblib').exists(): st.error('Run python -m src.train first'); st.stop()
info=json.loads((ROOT/'reports/metrics.json').read_text())
a,b,c=st.tabs(['Retail overview','Sales prediction','Model evaluation'])
with a:
    x,y,z=st.columns(3); x.metric('Recorded sales',f'{raw[TARGET].sum():,.0f}'); y.metric('Products',raw.Item_Identifier.nunique()); z.metric('Outlets',raw.Outlet_Identifier.nunique())
    st.bar_chart(raw.groupby('Item_Type')[TARGET].sum().sort_values(ascending=False)); st.bar_chart(raw.groupby('Outlet_Identifier')[TARGET].sum()); st.dataframe(raw)
with b:
    st.caption('Estimate sales for an existing product and outlet profile; not a future-period forecast.')
    item=st.selectbox('Product',sorted(raw.Item_Identifier.unique())); outlet=st.selectbox('Outlet',sorted(raw.Outlet_Identifier.unique())); row=raw[raw.Item_Identifier==item].iloc[0].drop(TARGET).copy(); outletrow=raw[raw.Outlet_Identifier==outlet].iloc[0]
    for col in raw.columns:
        if col.startswith('Outlet_'): row[col]=outletrow[col]
    row['Item_MRP']=st.number_input('Item MRP',min_value=0.,value=float(row.Item_MRP)); row['Item_Visibility']=st.number_input('Visibility',min_value=0.,max_value=1.,value=float(row.Item_Visibility)); st.dataframe(pd.DataFrame([row]))
    if st.button('Predict sales',type='primary'): st.metric('Estimated sales',f'{max(0,load_model().predict(clean(pd.DataFrame([row])))[0]):,.2f}')
with c:
    st.subheader(info['best_model']); x,y,z=st.columns(3); x.metric('Test RMSE',f"{info['RMSE']:,.2f}"); y.metric('Test MAE',f"{info['MAE']:,.2f}"); z.metric('Test R²',f"{info['R2']:.3f}"); st.dataframe(pd.read_csv(ROOT/'reports/model_comparison.csv')); p=pd.read_csv(ROOT/'powerbi/test_predictions.csv'); st.scatter_chart(p,x=TARGET,y='Predicted_Sales'); st.scatter_chart(p,x='Predicted_Sales',y='Residual'); st.caption('Model selected by training-only five-fold CV; random holdout is not a future-time or unseen-outlet test.')
