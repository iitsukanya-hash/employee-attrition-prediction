"""
Feature Engineering functions for Employee Attrition Prediction
"""
import pandas as pd
import numpy as np
def create_tenure_features(df):
    df=df.copy()
    df['PriorCompanyExperience']=(df['TotalWorkingYears']-df['YearsAtCompany'])
    df['YearsBeforeCurrentRole']=(df['YearsAtCompany']-df['YearsInCurrentRole'])
    df['YearsBeforeCurrentManager']=(df['YearsAtCompany']-df['YearsWithCurrManager'])
    df['AverageYearsPerCompany']=(df['TotalWorkingYears']/df['NumCompaniesWorked'].replace(0,np.nan))

    df['AverageYearsPerCompany'] = (
    df['AverageYearsPerCompany'].fillna(0))
    
    return df
