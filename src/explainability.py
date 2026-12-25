import os
import shap
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.feature_engineering import create_tenure_features
from src.preprocessing import split_features
## load model and data
best_model=joblib.load(
    'models/best_attrition_model.joblib'
)
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
df=create_tenure_features(df)
X,y=split_features(df)
##cal attrition probablity
probabality=best_model.predict_proba(X)[:,1]
risk_percentage=probabality*100
risk_category=np.select(
    [
        probabality<0.30,
        (probabality>=0.30) & (probabality<=0.60)
    ],
    [
        'Low',
        'Medium'
    ],
    default='High'
)
## create employee risk report
risk_report=pd.DataFrame({
    'Employee_ID':range(1,len(X)+1),
    'Department':df['Department'].values,
    'Risk_Percentage':risk_percentage.round(2),
    'Risk_Category':risk_category
})
high_risk=risk_report[risk_report['Risk_Category']=='High'].copy()
high_risk=high_risk.sort_values(by='Risk_Percentage',ascending=False)
top_employees=high_risk.head(5)
## get the original feature rows of these employee
employee_position=top_employees['Employee_ID'].values-1
X_explain=X.iloc[employee_position]
## select background data for shap
background=shap.sample(
    X,
    30,
    random_state=42
)
def predict_attrition(data):
    data = pd.DataFrame(data, columns=X.columns)
    return best_model.predict_proba(data)
## create shap explainer
explainer=shap.KernelExplainer(
    predict_attrition,
    background
)
## calculate shap value
shap_values=explainer.shap_values(
    X_explain,
    nsamples=100
)
## select the shap values for attrition =1
if isinstance(shap_values,list):
    shap_values=shap_values[1]
else:
    shap_values=np.asarray(shap_values)

    if shap_values.ndim==3:
        shap_values=shap_values[:,:,1]
feature_names=X.columns
shap_df=pd.DataFrame(
    shap_values,
    columns=feature_names,
    index=X_explain.index

)
print(shap_values.shape)

top_feature=shap_df.apply(
    lambda x:x.nlargest(5),
    axis=1
)
print(top_feature)
top_explanations={}
for employee in shap_df.index:
    selected_features=top_feature.loc[employee].dropna().index
    top_explanations[employee]=shap_df.loc[employee,selected_features]
print(top_explanations)

## plot
employee_id=list(top_explanations.keys())[0]
values=top_explanations[employee_id]
values.plot(kind='bar',title='employee shap explanation')
plt.show()

### fro 5 employee plot
fig,axes=plt.subplots(1,5,figsize=(25,7))
for i, (employee_id,values) in enumerate(top_explanations.items()):

    values.plot(kind='bar',ax=axes[i],title=f'shap explanation - employee {employee_id}')
    axes[i].tick_params(axis='x',labelrotation=45)
plt.tight_layout(h_pad=3)
plt.show()
plt.savefig('data/processed/explanation_top5_attrition_Employee.png',dpi=300)
shap_result=pd.DataFrame(top_explanations).T
shap_result.to_csv('data/processed/top_employee_shap_explanation.csv')
hr_explanations=[]
for employee_id,values in top_explanations.items():
    for feature,shap_value in values.items():
        if shap_value>0:
            direction='Increase attrition risk'
        else:
            direction='Decrease attrition risk'
        hr_explanations.append({
            'Employee_ID':employee_id,
            'Feature':feature,
            'SHAP_Value':round(shap_value,4),
            'Impact':direction
        })




hr_report=pd.DataFrame(hr_explanations)
print(hr_report)
print(shap_df.loc[1060].sort_values().head(10))
print(shap_df.loc[1060].min())
print(shap_df.min(axis=1))4