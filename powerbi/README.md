# Power BI Desktop
Get Data > Text/CSV: import sales.csv, test_predictions.csv, model_comparison.csv, test_metrics.csv. Name tables exactly as file stems. Keep them separate (no automatic relationships needed). Set Row_ID to whole number, sales/error columns to decimal. Do not sum sales from both tables.

Create measures (one at a time):
```DAX
Total Sales = SUM(sales[Item_Outlet_Sales])
Products = DISTINCTCOUNT(sales[Item_Identifier])
Outlets = DISTINCTCOUNT(sales[Outlet_Identifier])
Test MAE = AVERAGE(test_predictions[Absolute_Error])
Test RMSE = SQRT(AVERAGE(test_predictions[Squared_Error]))
Test R2 = 1 - DIVIDE(SUM(test_predictions[Squared_Error]), SUMX(test_predictions, POWER(test_predictions[Item_Outlet_Sales] - AVERAGE(test_predictions[Item_Outlet_Sales]), 2)))
```
Page 1: executive overview, KPI cards, sales by item type and outlet, slicers for outlet type and location.
Page 2: product intelligence, MRP vs sales scatter, category and fat-content breakdown, outlet size matrix.
Page 3: model performance, MAE/RMSE/R2 cards, actual vs predicted scatter (Row_ID as detail), residual scatter, CV RMSE by model. Use a navy/teal theme, consistent typography and no 3D visuals. Save as BigMart.pbix locally. Refresh after training; file paths may need updating. No time-series charts: no transaction dates.
