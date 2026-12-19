"""AcME on tabular regression / classification, one entry point for what used to be ~10 notebooks
(regression, classification, categorical, wine, exams, banking, insurance, glass, NN, ...).

    python scripts/tabular.py <dataset> [--model rf|linear|catboost|mlp] [-K 20] [--shap]
    python scripts/tabular.py all            # every dataset with its default model

Each run: global explanation (table, summary plot, bar plot), feature exploration, local explanation of one row,
and optionally a rank-correlation check against SHAP.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor

from common import ACME, NB, ROOT, save, timed


# ----------------------------------------------------------------------------------------------------------------
# datasets: each returns (dataframe, target, numeric features, categorical features, task, default model)
# categorical features are label-encoded in run(), except for catboost which takes the raw strings
# ----------------------------------------------------------------------------------------------------------------
def encode(df, cats):
    df = df.copy()
    for c in cats:
        df[c] = df[c].astype('category').cat.codes
    return df


def wine():
    df = pd.read_csv(NB / 'dataset/wine.csv', sep=';').rename(columns={'quality': 'target'})
    return df, 'target', [c for c in df.columns if c != 'target'], [], 'regression', 'rf'


def exams():
    df = pd.read_csv(NB / 'dataset/exams.csv')
    num, target = ['reading score', 'writing score'], 'math score'
    cat = [c for c in df.columns if c not in num + [target]]
    return df, target, num, cat, 'regression', 'catboost'


def insurance():  # notebook/dataset/concrete.csv is actually the insurance-charges dataset
    df = pd.read_csv(NB / 'dataset/concrete.csv').rename(columns={'charges': 'target'})
    cat = ['sex', 'region', 'smoker']
    return df, 'target', ['age', 'bmi', 'children'], cat, 'regression', 'rf'


def banking():
    df = pd.read_csv(NB / 'dataset/bank-cat.csv', sep=';').rename(columns={'y': 'target'}).dropna()
    cat = ['default', 'job', 'marital', 'education']
    return df, 'target', ['age', 'campaign'], cat, 'classification', 'catboost'


def diabetes():  # replaces the Boston dataset, removed from scikit-learn; 'sex' has 2 values -> categorical
    d = load_diabetes(as_frame=True)
    df = d.frame.rename(columns={'target': 'target'})
    return df, 'target', [c for c in d.feature_names if c != 'sex'], ['sex'], 'regression', 'rf'


def glass():
    df = pd.read_csv(NB / 'anomaly_detection_notebook/ad_datasets/glass.data', index_col=0, header=None,
                     names=['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type'])
    return df, 'Type', [c for c in df.columns if c != 'Type'], [], 'classification', 'rf'


def synthetic_regression():  # ground truth: y = 4*x1 - 2*x2 + 1.5*c, x3 is noise
    df = pd.read_csv(ROOT / 'dataset/regression.csv').rename(columns={'y': 'target'})
    return df, 'target', ['x1', 'x2', 'x3'], ['c'], 'regression', 'linear'


def synthetic_classification():  # ground truth: class depends only on x1
    df = pd.read_csv(ROOT / 'dataset/classification.csv').rename(columns={'y': 'target'})
    return df, 'target', ['x1', 'x2', 'x3'], [], 'classification', 'linear'


DATASETS = {f.__name__: f for f in (wine, exams, insurance, banking, diabetes, glass, synthetic_regression, synthetic_classification)}


def build_model(kind, task, X, y, cat_idx):
    clf = task == 'classification'
    if kind == 'rf':
        model = (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=100, random_state=0)
    elif kind == 'linear':
        model = LogisticRegression(max_iter=1000) if clf else LinearRegression()
    elif kind == 'mlp':
        model = (MLPClassifier if clf else MLPRegressor)(hidden_layer_sizes=(15, 15), max_iter=2000, random_state=0)
    elif kind == 'catboost':
        from catboost import CatBoostClassifier, CatBoostRegressor
        model = (CatBoostClassifier if clf else CatBoostRegressor)(verbose=False, random_seed=0, cat_features=cat_idx)
    else:
        raise ValueError(kind)
    return model.fit(X, y)


def shap_check(model, task, X, class_idx, acme_importance):
    """Rank correlation between mean |SHAP| and the ACME importance."""
    import shap
    f = (lambda a: model.predict_proba(a)[:, class_idx]) if task == 'classification' else model.predict
    sample = X.sample(min(len(X), 100), random_state=0)
    values, secs = timed(lambda: shap.Explainer(f, X.sample(min(len(X), 50), random_state=0))(sample, silent=True).values)
    shap_imp = pd.Series(np.abs(values).mean(axis=0), index=X.columns)
    rho = shap_imp.corr(acme_importance.reindex(X.columns), method='spearman')
    print(f'  SHAP check: spearman(ACME, mean|SHAP|) = {rho:.3f}  (SHAP took {secs:.1f}s)')


def run(name, kind=None, K=20, with_shap=False):
    df, target, num, cat, task, default_kind = DATASETS[name]()
    kind = kind or default_kind
    if kind != 'catboost':
        df = encode(df, [c for c in cat if not pd.api.types.is_numeric_dtype(df[c])])
    features = cat + num
    X = df[features]
    model, secs = timed(build_model, kind, task, X.values, df[target].to_numpy(), [features.index(c) for c in cat] if kind == 'catboost' else None)
    print(f'\n=== {name} | {task} | {kind} | train score {model.score(X.values, df[target].to_numpy()):.3f} | {len(df)} rows ===')

    acme = ACME(model, target, features=features, cat_features=cat, K=K, task=task)
    if task == 'classification':
        acme.explain(df, robust=True)  # all classes
        print('importance (all classes):\n', acme.feature_importance().round(3).head(6))
        save(acme.summary_plot(), f'{name}_{kind}_all_classes')
        label = model.classes_[min(1, len(model.classes_) - 1)]
        _, class_idx = acme.explain(df, robust=True, label_class=label), list(model.classes_).index(label)
    else:
        label, class_idx = None, None
        _, explain_secs = timed(acme.explain, df, robust=True)
        print(f'explain: {explain_secs:.2f}s')

    imp = acme.feature_importance()['importance']
    print(f'importance (label_class={label}):\n', imp.round(3).head(6).to_string())
    save(acme.summary_plot(), f'{name}_{kind}_summary')
    save(acme.bar_plot(), f'{name}_{kind}_bar')
    print('baseline:', acme.baseline_values().iloc[0].to_dict())

    top = next(f for f in imp.index if f in num)  # plotting a string-valued categorical crashes ACME (see issues)
    print(f'feature_exploration({top!r}):\n', acme.feature_exploration(top)[['original', 'predict', 'effect', 'direction']].head(4).round(3))
    save(acme.feature_exploration(top, plot=True), f'{name}_{kind}_explore_{top}')

    row = df[features].iloc[0]
    acme.explain_local(row, label_class=label)
    print('local importance of row 0:\n', acme.feature_importance(local=True)['importance'].round(3).head(4).to_string())
    save(acme.summary_plot(local=True), f'{name}_{kind}_local')
    save(acme.bar_plot(local=True), f'{name}_{kind}_local_bar')

    if with_shap and X.select_dtypes(exclude='number').empty:
        shap_check(model, task, X, class_idx, imp)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset', choices=list(DATASETS) + ['all'])
    p.add_argument('--model', choices=['rf', 'linear', 'catboost', 'mlp'])
    p.add_argument('-K', type=int, default=20)
    p.add_argument('--shap', action='store_true')
    a = p.parse_args()
    for n in (DATASETS if a.dataset == 'all' else [a.dataset]):
        run(n, a.model, a.K, a.shap)
