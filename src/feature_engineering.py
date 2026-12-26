
"""
Feature Engineering functions for Employee Attrition Prediction
"""

import pandas as pd
import numpy as np


def create_tenure_features(df):
    df = df.copy()

    # 1. Existing tenure-based features
    df['PriorCompanyExperience'] = (
        df['TotalWorkingYears'] - df['YearsAtCompany']
    )

    df['YearsBeforeCurrentRole'] = (
        df['YearsAtCompany'] - df['YearsInCurrentRole']
    )

    df['YearsBeforeCurrentManager'] = (
        df['YearsAtCompany'] - df['YearsWithCurrManager']
    )

    df['AverageYearsPerCompany'] = (
        df['TotalWorkingYears'] /
        df['NumCompaniesWorked'].replace(0, np.nan)
    )

    df['AverageYearsPerCompany'] = (
        df['AverageYearsPerCompany'].fillna(0)
    )

    # 2. Income-to-experience ratio
    df['IncomeToExperienceRatio'] = (
        df['MonthlyIncome'] /
        (df['TotalWorkingYears'] + 1)
    )

    # 3. Promotion delay indicator
    # 1 = More than 3 years since last promotion
    # 0 = 3 years or less
    df['PromotionDelayIndicator'] = (
        df['YearsSinceLastPromotion'] > 3
    ).astype(int)

    # 4. Engagement composite score
    engagement_columns = [
        'JobInvolvement',
        'JobSatisfaction',
        'EnvironmentSatisfaction'
    ]

    df['EngagementCompositeScore'] = (
        df[engagement_columns].mean(axis=1)
    )

    # 5. Workload stress flag
    # 1 = Employee works overtime
    # 0 = Employee does not work overtime
    df['WorkloadStressFlag'] = (
        df['OverTime'].map({
            'Yes': 1,
            'No': 0
        })
    )

    return df
