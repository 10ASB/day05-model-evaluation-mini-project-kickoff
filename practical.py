"""Install scikit-learn imbalanced-learn matplotlib. Synthetic prediction benchmark."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import cross_val_predict, StratifiedKFold, KFold, train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, RocCurveDisplay,
    PrecisionRecallDisplay, roc_auc_score, average_precision_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error)
from imblearn.pipeline import make_pipeline
from imblearn.over_sampling import SMOTE

def evaluate_model(y, probability, threshold):
    labels = probability >= threshold
    print(confusion_matrix(y, labels), classification_report(y, labels, zero_division=0))
    print('ROC AUC', roc_auc_score(y, probability), 'average precision', average_precision_score(y, probability))
    fig, ax = plt.subplots(1,2,figsize=(10,4))
    RocCurveDisplay.from_predictions(y, probability, ax=ax[0])
    PrecisionRecallDisplay.from_predictions(y, probability, ax=ax[1])
    fig.tight_layout()
    fig.savefig('evaluation.png')

X,y = make_classification(n_samples=700, weights=[.9,.1],random_state=42)
a,b,c,d = train_test_split(X,y,random_state=42,stratify=y)
cv = StratifiedKFold(5,shuffle=True,random_state=42)
options = []
for model in [LogisticRegression(), LogisticRegression(class_weight='balanced'),
              make_pipeline(SMOTE(random_state=42), LogisticRegression())]:
    probs = cross_val_predict(model,a,c,cv=cv,method='predict_proba')[:,1]
    options.extend((f1_score(c,probs>=t),t,model) for t in np.arange(.1,.95,.05))
score,t,best = max(options,key=lambda x:x[0])
print('CV F1',score,'threshold',t)
evaluate_model(d,best.fit(a,c).predict_proba(b)[:,1],t)
X,y = make_regression(n_samples=400,n_features=5,noise=10,random_state=42)
p = cross_val_predict(LinearRegression(),X,y,cv=KFold(5))
print('MAE MSE RMSE R2 MAPE',mean_absolute_error(y,p),mean_squared_error(y,p),
      np.sqrt(mean_squared_error(y,p)),r2_score(y,p),mean_absolute_percentage_error(y,p))
assert r2_score(y,p) > .8
