import pandas as pd
from sklearn.base import clone
import os
import numpy as np
from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.svm import SVC
from src.feature_engineering import create_tenure_features
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTENC
from sklearn.inspection import permutation_importance
from src.preprocessing import(split_features,split_data,create_preprocessor,encode_categorical_data)
from sklearn.model_selection import RandomizedSearchCV,StratifiedKFold
### load the data set
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
## feature engineering
df=create_tenure_features(df)
print(df.isnull().sum()[df.isnull().sum() > 0])
## separate X and y
X,y=split_features(df)
## split the data
X_train,X_test,y_train,y_test=split_data(X,y)
## create preprocessor transform traning and test data
preprocessor,categorical_positions=create_preprocessor(X_train)
encoder=encode_categorical_data(categorical_positions)
## define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=2000),
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'SVM': SVC(probability=True, random_state=42)
}


## hyperparameter search space
parameters={
    'Logistic Regression':{
        'model__C':[0.01,0.1,1,100]
    },
    'Random Forest':{
        'model__n_estimators':[100,200,300],
        'model__max_depth':[None,5,10,15],
        'model__min_samples_split':[2,5,10]
    },
    'Gradient Boosting':{
        'model__n_estimators':[100,200,300],
        'model__learning_rate':[0.01,0.05,0.1],
        'model__max_depth':[2,3,4]
    },
    'SVM':{
        'model__C':[0.1,1,10,100],
        'model__kernel':['rbf'],
        'model__gamma':['scale','auto']
    }
}
## cross validation 
cv=StratifiedKFold(
    n_splits=5,shuffle=True,random_state=42
)
### train and tune models
results=[]
best_models={}
for name, model in models.items():

    for strategy in ['SMOTENC', 'Class Weight']:

        current_model = clone(model)

        if strategy == 'Class Weight':
            if name == 'Gradient Boosting':
                continue

            current_model.set_params(class_weight='balanced')

        if strategy == 'SMOTENC':
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('smote', SMOTENC(
                    categorical_features=categorical_positions,
                    random_state=42
                )),
                ('encoder', encoder),
                ('model', current_model)
            ])

        else:
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('encoder', encoder),
                ('model', current_model)
            ])

        print('\nTraining:', name, '| Strategy:', strategy)

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameters[name],
            n_iter=8,
            scoring='f1',
            cv=cv,
            random_state=42,
            n_jobs=-1,
            refit=True
        )

        search.fit(X_train, y_train)

        best_models[(strategy, name)] = search.best_estimator_

        results.append({
            'Strategy': strategy,
            'Model': name,
            'Best CV F1': search.best_score_,
            'Best Parameters': search.best_params_
        })

        print('Best CV F1:', search.best_score_)
## compare best model
results_df=pd.DataFrame(results)

results_df=results_df.sort_values(by='Best CV F1',ascending=False)
print(results_df)


### select ebst model
best_row = results_df.iloc[0]

best_strategy = best_row['Strategy']
best_name = best_row['Model']

best_model = best_models[(best_strategy, best_name)]
importance=permutation_importance(
    best_model,
    X_train,
    y_train,
    scoring='f1',
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)
feature_importance=pd.DataFrame({
    'Feature':X_train.columns,
    'Importance Mean':importance.importances_mean,
    'Importance Std':importance.importances_std
})
feature_importance=feature_importance.sort_values(by='Importance Mean',ascending=False)
print('\n top 15 important features:')
print(feature_importance.head(15).to_string(index=False))
print('\n below 15 features:')
print(feature_importance.tail(15).to_string(index=False))
selected_features=feature_importance[
    feature_importance['Importance Mean']>0
]['Feature'].tolist()
print('\n number of selected features:',len(selected_features))
print(selected_features)
print('\nBest Strategy:', best_strategy)
print('Best Model:', best_name)
print('Best CV F1:', best_row['Best CV F1'])
### save the model
os.makedirs('models',exist_ok=True)
joblib.dump(
    best_model,'models/best_attrition_model.joblib'
)










