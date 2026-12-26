"""python recheck.py PATH_TO_DAY04. Use your trusted Day 4 checkout. Install numpy scikit-learn."""
import sys
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, f1_score

sys.path.insert(0,sys.argv[1])
import linear_regression_scratch as linear
import logistic_regression_scratch as logistic

x = np.linspace(0,10,120).reshape(-1,1)
y = 4 + 2.5*x[:,0] + np.random.default_rng(42).normal(0,1.2,len(x))
rng = np.random.default_rng(7)
z = rng.normal(size=(300,2))
labels = (rng.random(len(z))<logistic.sigmoid(z@[1.8,-1.2]+.3)).astype(int)
for X,target,cv,fit,predict,metric in [
    (x,y,KFold(5,shuffle=True,random_state=42),linear.fit_linear_regression,linear.predict,mean_squared_error),
    (z,labels,StratifiedKFold(5,shuffle=True,random_state=42),logistic.fit_logistic_regression,logistic.predict,f1_score)]:
    out = np.empty_like(target)
    for train,test in cv.split(X,target):
        scale = StandardScaler().fit(X[train])
        w,b,_ = fit(scale.transform(X[train]),target[train])
        out[test] = predict(scale.transform(X[test]),w,b)
    score = metric(target,out)
    print(metric.__name__,score)
    assert np.isfinite(score)
