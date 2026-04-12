# train.py — Trains 6 models with Optuna, picks the best, registers on HF.
import pandas as pd
import numpy as np
import mlflow, mlflow.sklearn
import joblib, os, optuna, time
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, GradientBoostingClassifier
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from huggingface_hub import HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError

optuna.logging.set_verbosity(optuna.logging.WARNING)
mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('Engine_Predictive_Maintenance')

api = HfApi(token=os.getenv('HF_TOKEN'))
train = pd.read_csv('hf://datasets/Garg06/Predictive-Maintenance/train.csv')
test  = pd.read_csv('hf://datasets/Garg06/Predictive-Maintenance/test.csv')

fcols = [c for c in train.columns if c != 'Engine Condition']
X_tr, y_tr = train[fcols].values, train['Engine Condition'].values
X_te, y_te = test[fcols].values,  test['Engine Condition'].values

sc = StandardScaler()
X_trs = sc.fit_transform(X_tr); X_tes = sc.transform(X_te)
X_r, y_r = SMOTE(random_state=42).fit_resample(X_trs, y_tr)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def mk_obj(Cls, pfn, **fx):
    def obj(t):
        return cross_val_score(Cls(**pfn(t),**fx), X_r, y_r, cv=cv, scoring='f1_weighted').mean()
    return obj

M = [
 ('Decision_Tree', DecisionTreeClassifier,
  lambda t:{'max_depth':t.suggest_int('md',3,15),'min_samples_split':t.suggest_int('mss',2,20),
            'min_samples_leaf':t.suggest_int('msl',1,10),'criterion':t.suggest_categorical('c',['gini','entropy'])},
  {'random_state':42,'class_weight':'balanced'}),
 ('Bagging', BaggingClassifier,
  lambda t:{'n_estimators':t.suggest_int('ne',50,300),'max_samples':t.suggest_float('ms',0.5,1.0),
            'max_features':t.suggest_float('mf',0.5,1.0)}, {'random_state':42}),
 ('Random_Forest', RandomForestClassifier,
  lambda t:{'n_estimators':t.suggest_int('ne',100,400),'max_depth':t.suggest_int('md',5,20),
            'min_samples_split':t.suggest_int('mss',2,10),'max_features':t.suggest_categorical('mf',['sqrt','log2'])},
  {'random_state':42,'class_weight':'balanced'}),
 ('AdaBoost', AdaBoostClassifier,
  lambda t:{'n_estimators':t.suggest_int('ne',50,300),'learning_rate':t.suggest_float('lr',0.01,1.0,log=True)},
  {'random_state':42}),
 ('Gradient_Boosting', GradientBoostingClassifier,
  lambda t:{'n_estimators':t.suggest_int('ne',100,400),'learning_rate':t.suggest_float('lr',0.01,0.3,log=True),
            'max_depth':t.suggest_int('md',3,10),'subsample':t.suggest_float('ss',0.6,1.0)},
  {'random_state':42}),
 ('XGBoost', XGBClassifier,
  lambda t:{'n_estimators':t.suggest_int('ne',100,400),'learning_rate':t.suggest_float('lr',0.01,0.3,log=True),
            'max_depth':t.suggest_int('md',3,10),'subsample':t.suggest_float('ss',0.6,1.0),
            'colsample_bytree':t.suggest_float('cb',0.6,1.0)},
  {'random_state':42,'eval_metric':'logloss','use_label_encoder':False,'verbosity':0}),
]

best_s, best_n, best_m = 0, None, None
for nm, Cls, pfn, fx in M:
    st = optuna.create_study(direction='maximize')
    st.optimize(mk_obj(Cls, pfn, **fx), n_trials=30)
    mdl = Cls(**pfn(st.best_trial), **fx); mdl.fit(X_r, y_r)
    yp = mdl.predict(X_tes); yprob = mdl.predict_proba(X_tes)[:,1]
    tn,fp,fn,tp = confusion_matrix(y_te,yp).ravel()
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    gap=f1_score(y_tr,mdl.predict(X_trs),average='weighted')-f1_score(y_te,yp,average='weighted')
    cs=0.4*sens+0.2*spec+0.2*(1-max(0,gap))+0.2*roc_auc_score(y_te,yprob)
    with mlflow.start_run(run_name=nm):
        mlflow.log_params(st.best_params)
        mlflow.log_metrics({'sensitivity':sens,'specificity':spec,
            'test_f1':f1_score(y_te,yp,average='weighted'),'auc':roc_auc_score(y_te,yprob),'composite':cs})
        mlflow.sklearn.log_model(mdl,'model',registered_model_name=f'Engine_{nm}')
    print(f'{nm}: Sens={sens:.4f} Spec={spec:.4f} Composite={cs:.4f}')
    if cs > best_s: best_s, best_n, best_m = cs, nm, mdl

print(f'\nBest: {best_n} ({best_s:.4f})')
joblib.dump(best_m, 'best_engine_model.joblib')
repo = 'Garg06/Predictive-Maintenance-Model'
try: api.repo_info(repo_id=repo, repo_type='model')
except RepositoryNotFoundError: create_repo(repo_id=repo, repo_type='model', private=False)
api.upload_file(path_or_fileobj='best_engine_model.joblib',
    path_in_repo='best_engine_model.joblib', repo_id=repo, repo_type='model')
print('Model registered on Hugging Face.')
