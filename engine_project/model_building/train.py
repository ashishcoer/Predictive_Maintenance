# train.py — Trains 6 models with Optuna IN PARALLEL, picks the best, registers on HF.
import pandas as pd
import numpy as np
import mlflow, mlflow.sklearn
import joblib, os, optuna
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.pipeline import Pipeline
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

api   = HfApi(token=os.getenv('HF_TOKEN'))
train = pd.read_csv('hf://datasets/Garg06/Predictive-Maintenance/train.csv')
test  = pd.read_csv('hf://datasets/Garg06/Predictive-Maintenance/test.csv')

fcols = [c for c in train.columns if c != 'Engine Condition']
X_tr, y_tr = train[fcols].values, train['Engine Condition'].values
X_te, y_te = test[fcols].values,  test['Engine Condition'].values

sc    = StandardScaler()
X_trs = sc.fit_transform(X_tr)
X_tes = sc.transform(X_te)
X_r, y_r = SMOTE(random_state=42).fit_resample(X_trs, y_tr)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Named param functions — lambdas cannot be pickled across processes ────────
def dt_params(t):
    return {'max_depth':         t.suggest_int('md',  3, 15),
            'min_samples_split': t.suggest_int('mss', 2, 20),
            'min_samples_leaf':  t.suggest_int('msl', 1, 10),
            'criterion':         t.suggest_categorical('c', ['gini', 'entropy'])}

def bag_params(t):
    return {'n_estimators': t.suggest_int('ne',   50, 300),
            'max_samples':  t.suggest_float('ms',  0.5, 1.0),
            'max_features': t.suggest_float('mf',  0.5, 1.0)}

def rf_params(t):
    return {'n_estimators':      t.suggest_int('ne',  100, 400),
            'max_depth':         t.suggest_int('md',    5,  20),
            'min_samples_split': t.suggest_int('mss',   2,  10),
            'max_features':      t.suggest_categorical('mf', ['sqrt', 'log2'])}

def ada_params(t):
    return {'n_estimators':  t.suggest_int('ne',   50, 300),
            'learning_rate': t.suggest_float('lr', 0.01, 1.0, log=True)}

def gb_params(t):
    return {'n_estimators':  t.suggest_int('ne',   100, 400),
            'learning_rate': t.suggest_float('lr', 0.01, 0.3, log=True),
            'max_depth':     t.suggest_int('md',     3,  10),
            'subsample':     t.suggest_float('ss',  0.6, 1.0)}

def xgb_params(t):
    return {'n_estimators':     t.suggest_int('ne',   100, 400),
            'learning_rate':    t.suggest_float('lr', 0.01, 0.3, log=True),
            'max_depth':        t.suggest_int('md',     3,  10),
            'subsample':        t.suggest_float('ss',  0.6, 1.0),
            'colsample_bytree': t.suggest_float('cb',  0.6, 1.0)}

# Model registry — each entry: (name, Classifier, param_fn, fixed_kwargs)
M = [
    ('Decision_Tree',     DecisionTreeClassifier,     dt_params,
     {'random_state': 42, 'class_weight': 'balanced'}),
    ('Bagging',           BaggingClassifier,          bag_params,
     {'random_state': 42}),
    ('Random_Forest',     RandomForestClassifier,     rf_params,
     {'random_state': 42, 'class_weight': 'balanced'}),
    ('AdaBoost',          AdaBoostClassifier,         ada_params,
     {'random_state': 42}),
    ('Gradient_Boosting', GradientBoostingClassifier, gb_params,
     {'random_state': 42}),
    ('XGBoost',           XGBClassifier,              xgb_params,
     {'random_state': 42, 'eval_metric': 'logloss', 'use_label_encoder': False, 'verbosity': 0}),
]


def train_one(args):
    """Tune + train one model with Optuna. Must be module-level to be picklable.
    fork context inherits X_r, y_r, X_tes, y_te, X_tr, X_trs, y_tr, cv from parent."""
    nm, Cls, pfn, fx = args

    def obj(t):
        return cross_val_score(
            Cls(**pfn(t), **fx), X_r, y_r, cv=cv, scoring='f1_weighted'
        ).mean()

    st = optuna.create_study(direction='maximize')
    st.optimize(obj, n_trials=30)

    mdl = Cls(**pfn(st.best_trial), **fx)
    mdl.fit(X_r, y_r)

    yp    = mdl.predict(X_tes)
    yprob = mdl.predict_proba(X_tes)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, yp).ravel()
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    gap  = (f1_score(y_tr, mdl.predict(X_trs), average='weighted')
            - f1_score(y_te, yp, average='weighted'))
    cs   = 0.4*sens + 0.2*spec + 0.2*(1 - max(0, gap)) + 0.2*roc_auc_score(y_te, yprob)

    metrics = {
        'sensitivity': round(sens, 4),
        'specificity': round(spec, 4),
        'test_f1':     round(f1_score(y_te, yp, average='weighted'), 4),
        'auc':         round(roc_auc_score(y_te, yprob), 4),
        'composite':   round(cs, 4),
        'best_params': st.best_params,
    }
    print(f'{nm}: Sens={sens:.4f} Spec={spec:.4f} Composite={cs:.4f}', flush=True)
    return nm, mdl, metrics


if __name__ == '__main__':
    # ── Parallel training ──────────────────────────────────────────────────────
    # fork context lets child processes inherit preprocessed data without reloading.
    # max_workers adapts to available CPUs (github ubuntu-latest has 4).
    n_workers = min(len(M), os.cpu_count() or 2)
    print(f'Training {len(M)} models across {n_workers} parallel workers...', flush=True)

    ctx = mp.get_context('fork')
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futures = {ex.submit(train_one, cfg): cfg[0] for cfg in M}
        for fut in as_completed(futures):
            nm, mdl, metrics = fut.result()
            results[nm] = (mdl, metrics)

    # ── Log to MLflow in main process — avoids race conditions across workers ──
    best_s, best_n, best_m = 0, None, None
    for nm, (mdl, metrics) in results.items():
        with mlflow.start_run(run_name=nm):
            mlflow.log_params(metrics['best_params'])
            mlflow.log_metrics({k: v for k, v in metrics.items() if k != 'best_params'})
            mlflow.sklearn.log_model(mdl, 'model', registered_model_name=f'Engine_{nm}')
        if metrics['composite'] > best_s:
            best_s, best_n, best_m = metrics['composite'], nm, mdl
        print(f'{nm}: composite={metrics["composite"]}')

    print(f'\nBest model: {best_n} (composite={best_s:.4f})')

    # ── Save Pipeline(scaler + best model) and push to HF ─────────────────────
    pipeline = Pipeline([('scaler', sc), ('clf', best_m)])
    joblib.dump(pipeline, 'best_engine_model.joblib')

    repo = 'Garg06/Predictive-Maintenance-Model'
    try:
        api.repo_info(repo_id=repo, repo_type='model')
    except RepositoryNotFoundError:
        create_repo(repo_id=repo, repo_type='model', private=False)
    api.upload_file(
        path_or_fileobj='best_engine_model.joblib',
        path_in_repo='best_engine_model.joblib',
        repo_id=repo, repo_type='model',
    )
    print('Pipeline(scaler + best model) registered on Hugging Face.')
