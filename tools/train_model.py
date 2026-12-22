"""Reproduce the training-only model selection and export a portable logistic classifier."""
import argparse, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
CAT=['Dependents','Education','Self_Employed','Property_Area']
NUM=['ApplicantIncome','CoapplicantIncome','LoanAmount','Loan_Amount_Term','Credit_History']
def data(path):
    d=pd.read_csv(path)
    X=d[CAT+NUM].copy()
    X.Dependents=X.Dependents.replace('3+','3')
    y=d['Loan_Status (Approved)'].map({'Y':1,'N':0})
    return train_test_split(X,y,test_size=.2,random_state=42)
def train(X,y):
    pre=ColumnTransformer([('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT),('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM)])
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    candidates=[
      ('logistic',LogisticRegression(max_iter=2000),{'model__C':[.005,.01,.025,.05,.1,.3,1,3,10],'model__class_weight':[None,'balanced']}),
      ('SVC',SVC(),{'model__C':[.05,.1,.3,1,3,10,30,100],'model__kernel':['linear','rbf'],'model__gamma':['scale']}),
      ('tree',DecisionTreeClassifier(random_state=42),{'model__max_depth':[1,2,3,4,5,7,None],'model__min_samples_leaf':[5,10,20,35,50]}),
      ('forest',RandomForestClassifier(n_estimators=160,random_state=42,n_jobs=1),{'model__max_depth':[2,3,4,6,9],'model__min_samples_leaf':[3,10,20]}),
      ('histboost',HistGradientBoostingClassifier(random_state=42),{'model__max_iter':[30,80],'model__max_leaf_nodes':[3,7,15],'model__learning_rate':[.05,.1],'model__l2_regularization':[1,5]})]
    results=[]
    for name,model,params in candidates:
        g=GridSearchCV(Pipeline([('prep',pre),('model',model)]),params,cv=cv,scoring={'acc':'accuracy','bal':'balanced_accuracy'},refit='acc',n_jobs=2)
        g.fit(X,y)
        results.append((float(g.best_score_),float(g.cv_results_['mean_test_bal'][g.best_index_]),name,g.best_estimator_))
    best=max(results,key=lambda x:(x[0],x[1]))
    return best[3],best[:3],[(a,b,n) for a,b,n,_ in results]
def export(pipeline,best,comparisons,Xtr,Xte,yte,out,pkl):
    pre,m=pipeline.named_steps['prep'],pipeline.named_steps['model']
    assert isinstance(m,LogisticRegression)
    cat,num=pre.named_transformers_['cat'],pre.named_transformers_['num']
    pred=pipeline.predict(Xte)
    model={'format':'loanlens-logistic-v2','features':CAT+NUM,
       'oneHot':[{'field':f,'categories':a.tolist(),'default':d} for f,a,d in zip(CAT,cat['onehot'].categories_,cat['imputer'].statistics_)],
       'scaled':[{'field':f,'mean':float(mu),'scale':float(s),'default':float(d)} for f,mu,s,d in zip(NUM,num['scale'].mean_,num['scale'].scale_,num['imputer'].statistics_)],
       'weights':m.coef_[0].tolist(),'intercept':float(m.intercept_[0]),'classes':['N','Y'],
       'metrics':{'rows':len(Xtr)+len(Xte),'trainRows':len(Xtr),'testRows':len(Xte),'accuracy':accuracy_score(yte,pred),'balancedAccuracy':balanced_accuracy_score(yte,pred),'precision':precision_score(yte,pred),'recall':recall_score(yte,pred),'f1':f1_score(yte,pred),'confusionMatrix':confusion_matrix(yte,pred,labels=[0,1]).tolist(),'cvAccuracy':best[0],'previousAccuracy':0.7642276422764228,'C':float(m.C),'featureCount':len(m.coef_[0]),'algorithm':'Logistic regression','cvCandidates':[{'name':n,'accuracy':a,'balancedAccuracy':b} for a,b,n in comparisons]}}
    Path(out).write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
    with open(pkl,'wb') as f: pickle.dump(pipeline,f)
    print(json.dumps(model['metrics'],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--json',default='models/model.json');p.add_argument('--pkl',default='best_logistic_loan_model.pkl');a=p.parse_args()
    Xtr,Xte,ytr,yte=data(a.csv);pipeline,best,comparisons=train(Xtr,ytr)
    export(pipeline,best,comparisons,Xtr,Xte,yte,a.json,a.pkl)
