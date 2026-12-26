import pandas as pd
import numpy as np
import joblib 
from src.feature_engineering import create_tenure_features
from src.preprocessing import split_features
best_model=joblib.load('models/best_attrition_model.joblib')
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
print(df.columns.tolist())
df=create_tenure_features(df)
X,y=split_features(df)
## generate attrition probabalities
y_prob=best_model.predict_proba(X)[:,1]
## convert probablity into percentage 
risk_percentage=y_prob*100
## assign risk percentage
risk_category=np.select(
    [
        y_prob<0.30,
        (y_prob>=0.30) & (y_prob<=0.60)
    ],
    [
        'Low',
        'Medium',

    ],
    default='High'
)
## create employe risk report
risk_report=pd.DataFrame({
    'Employee_ID':range(1,len(df)+1),
    'Attrition_Probabality':y_prob,
    'Risk_Percentage':risk_percentage,
    'Risk_Category':risk_category
})
risk_report['Risk_Percentage']=(
    risk_report['Risk_Percentage'].round(2)
)
risk_report['Department'] = df['Department'].values
## department wise risk analysis
department_risk = (
    risk_report.groupby('Department')
    .agg(
        Total_Employees=('Employee_ID', 'count'),
        Average_Risk=('Risk_Percentage', 'mean'),
        Low_Risk_Employees=('Risk_Category',
                            lambda x: (x == 'Low').sum()),
        Medium_Risk_Employees=('Risk_Category',
                               lambda x: (x == 'Medium').sum()),
        High_Risk_Employees=('Risk_Category',
                             lambda x: (x == 'High').sum())
    )
    .reset_index()
)

department_risk['Average_Risk'] = (
    department_risk['Average_Risk'].round(2)
)
## save reports
risk_report.to_csv(
    'data/processed/employee_risk_report.csv',
    index=False
)
department_risk.to_csv(
    'data/processed/department_risk_report.csv',
    index=False
)
## display the result
print('\n employee risk report :')
print(risk_report.head())
print('\n risk category distribution:')
print(risk_report['Risk_Category'].value_counts())
print('\n department risk analysis:')
print(department_risk)