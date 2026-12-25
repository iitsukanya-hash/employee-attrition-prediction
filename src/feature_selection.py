import pandas as pd
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.model_selection import RandomizedSearchCV,StratifiedKFold
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from src.feature_engineering import create_tenure_features
from src.preprocessing import(
    split_features,
    split_data,
    create_preprocessor,
    encode_categorical_data
)
## load data set
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
## feature engineering
df=create_tenure_features(df)
## separate feature and target
X,y=split_features(df)
## split the data
X_train,X_test,y_train,y_test=split_data(X,y)
## define best modle
model=SVC(
    probability=True,
    random_state=42,
    class_weight='balanced'
)
## hyper parameter search
parameters={
    'model__C':[0.1,1,10,100],
    'model__kernel':['rbf'],
    'model__gamma':['scale','auto']
}
## cross validation
cv=StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
# Candidate features from permutation importance
selected_features = [
    'OverTime',
    'NumCompaniesWorked',
    'DistanceFromHome',
    'WorkLifeBalance',
    'YearsSinceLastPromotion',
    'EnvironmentSatisfaction',
    'JobSatisfaction',
    'BusinessTravel',
    'RelationshipSatisfaction',
    'JobInvolvement',
    'StockOptionLevel',
    'Education',
    'MonthlyRate',
    'HourlyRate',
    'MaritalStatus',
    'Age',
    'TrainingTimesLastYear',
    'PercentSalaryHike',
    'DailyRate',
    'Gender',
    'EducationField',
    'JobRole',
    'PriorCompanyExperience',
    'Department',
    'PerformanceRating',
    'AverageYearsPerCompany',
    'YearsInCurrentRole'
]
## keep only selected features
X_train_selected=X_train[selected_features]
## create preprocessing
preprocessor,categorical_positions=create_preprocessor(
    X_train_selected
)
encoder=encode_categorical_data(categorical_positions)
## build pipeline
pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('encoder',encoder),
    ('model',model)
])
### hyperparameter tuning 
search=RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameters,
    n_iter=8,
    scoring='f1',
    cv=cv,
    random_state=42,
    n_jobs=-1,
    refit=True
)
## train using selected features
search.fit(X_train_selected,y_train)
## results
print('\n selected feature model results')
print('best cv f1:',search.best_score_)
print('best parameters:',search.best_params_)
print('number of feature:',len(selected_features))