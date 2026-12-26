import pandas as pd
import joblib
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
    RocCurveDisplay
)
import seaborn as sns
import matplotlib.pyplot as plt
from src.feature_engineering import create_tenure_features
from src.preprocessing import split_features,split_data
## load data
df=pd.read_csv('data/raw/Palo Alto Networks.csv')
## feature engineering
df=create_tenure_features(df)
#3 split feature and target
X,y=split_features(df)
## split data
X_train,X_test,y_train,y_test=split_data(X,y)
## load train model
best_model=joblib.load('models/best_attrition_model.joblib')
## make prediction
y_pred=best_model.predict(X_test)
## predict probablities
y_prob=best_model.predict_proba(X_test)[:,1]

fpr,tpr,thresholds=roc_curve(y_test,y_prob)
roc_Auc=roc_auc_score(y_test,y_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr,
         tpr,
        label=f'Best Model (AUC={roc_Auc:.3f})')
plt.plot([0,1],[0,1],linestyle='--',label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Roc Curve')
plt.legend()
plt.savefig('data/processed/roc_curve.png',dpi=300,bbox_inches='tight')
plt.show()
plt.close()
## before tunning all metrics 
y_pred_baseline=best_model.predict(X_test)

y_prob_baseline=best_model.predict_proba(X_test)[:,1]
y_pred_baseline=(y_prob_baseline>=0.50).astype(int)
# evaluation metrics
print("\n========== BASELINE RESULTS (Threshold 0.50) ==========")
print('Accuracy:',accuracy_score(y_test,y_pred_baseline))
print('precision:',precision_score(y_test,y_pred_baseline))
print('Recall:',recall_score(y_test,y_pred_baseline))
print('F1 score:',f1_score(y_test,y_pred_baseline))
print('ROC-AUC:',roc_auc_score(y_test,y_prob_baseline))
### classisfication report
print('\n classification Report:')
print(classification_report(y_test,y_pred_baseline))
## confusion matrix 
print('\n confusion matrix:')
print(confusion_matrix(y_test,y_pred_baseline))
cm=confusion_matrix(y_test,y_pred_baseline)
plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Stayed','Left'],yticklabels=['Stayed','Left'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('data/processed/confusion_matrix_baseline.png',dpi=300,bbox_inches='tight')
plt.show()
plt.close()


#### after tuning accuracy 
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import numpy as np
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
y_prob_oof=cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method='predict_proba'
)[:,1]
thresholds=np.arange(0.1,0.9,0.01)
f1_scores=[]
for threshold in thresholds:
    y_pred_oof1=(y_prob_oof>=threshold).astype(int)
    score=f1_score(y_train,y_pred_oof1)
    f1_scores.append(score)
best_threshold=thresholds[np.argmax(f1_scores)]
y_prob_tune=best_model.predict_proba(X_test)[:,1]
y_pred_tune=(y_prob_tune>=best_threshold).astype(int)
print("\n========== TUNED RESULTS (OOF Threshold) ==========")
print('best thresholds:',best_threshold)
print('best f1 score:',max(f1_scores))
# evaluation metrics
print('Accuracy:',accuracy_score(y_test,y_pred_tune))
print('precision:',precision_score(y_test,y_pred_tune))
print('Recall:',recall_score(y_test,y_pred_tune))
print('F1 score:',f1_score(y_test,y_pred_tune))
print('ROC-AUC:',roc_auc_score(y_test,y_prob_tune))
### classisfication report
print('\n classification Report:')
print(classification_report(y_test,y_pred_tune))
## confusion matrix 
print('\n confusion matrix:')
print(confusion_matrix(y_test,y_pred_tune))
cm=confusion_matrix(y_test,y_pred_tune)
plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Stayed','Left'],yticklabels=['Stayed','Left'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('data/processed/confusion_matrix_tunning.png',dpi=300,bbox_inches='tight')
plt.show()
plt.close()