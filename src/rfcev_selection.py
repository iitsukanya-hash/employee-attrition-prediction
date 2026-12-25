import pandas as pd
from sklearn.svm import SVC,LinearSVC
from sklearn.feature_selection import RFECV
from imblearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV,StratifiedKFold
from imblearn.pipeline import Pipeline
from src.feature_engineering import create_tenure_features
from src.preprocessing import (
    split_data,split_features,create_preprocessor,encode_categorical_data
)
## load data
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
## feature engineering
df=create_tenure_features(df)
#3 seperate traget and features
X,y=split_features(df)
## train test split
X_train,X_test,y_train,y_test=split_data(X,y)
print('traning shape:',X_train.shape)
print('testing shape:',X_test.shape)
## define our final classifier 
model=SVC(
    kernel='rbf',
    probability=True,
    random_state=42,
    class_weight='balanced'
)
# cross validation
cv=StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
##create preprocessing
preprocessor,categorical_positions=create_preprocessor(X_train)
## encode categorical features 
encoder=encode_categorical_data(categorical_positions)
## RFECV feature selcetion
rfecv=RFECV(
    estimator=LinearSVC(
        class_weight='balanced',
        max_iter=10000,
        random_state=42
    ),
    step=2,
    min_features_to_select=5,
    cv=cv,
    scoring='f1',
    n_jobs=-1
)
pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('encoder',encoder),
    ('selector',rfecv),
    ('model',model)
])
parameters={
    'model__C':[0.1,1,10,100],
    'model__gamma':['scale','auto']
}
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
## train the model
search.fit(X_train,y_train)
best_model=search.best_estimator_
print("\n   RFECV RESULTS.....")
print('best CV F1:', search.best_score_)
print('best parameters:',search.best_params_)
print('number of selected encoded features :', best_model.named_steps['selector'].n_features_)
preprocessor_names=best_model.named_steps[
    'preprocessor'
].get_feature_names_out()
features_names=best_model.named_steps['encoder'].get_feature_names_out(preprocessor_names)
selected_features=features_names[
    best_model.named_steps['selector'].support_
]
print('\n selected feature names:')
for feature in selected_features:
    print(feature)
removed_features = features_names[
    ~best_model.named_steps['selector'].support_
]

print("\nRemoved features:")
print(removed_features)