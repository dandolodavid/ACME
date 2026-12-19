"""Benchmarks of AcME against KernelSHAP (replaces ACME_on_builded data, ACME_vs_SHAP, mse_top_k, shap_reducing_time).

    python scripts/benchmarks.py synthetic     # linear data with known coefficients: nDCG vs the truth, time vs SHAP
    python scripts/benchmarks.py models        # several regressors on diabetes: time vs SHAP + top-k feature MSE
    python scripts/benchmarks.py shap-cost     # how KernelSHAP time scales with coalitions / background size
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, ndcg_score
from sklearn.svm import SVR

from common import ACME, save, timed


def kernel_shap_importance(predict, X, n_background=50, n_explain=100, **kw):
    import shap
    explainer = shap.KernelExplainer(predict, shap.sample(X, n_background, random_state=0))
    values = explainer.shap_values(X.iloc[:n_explain], silent=True, **kw)
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns)


def spearman(a, b):
    return a.corr(b.reindex(a.index), method='spearman')


# ----------------------------------------------------------------------------------------------------------------
def synthetic(n=200):
    """y = X @ beta + noise. Truth for importance: |beta| (same scale) or |beta| * std (different scales).
    Model 3 adds 6 interaction columns that the fitted linear model does not see (no clean truth)."""
    rng = np.random.default_rng(0)
    cols = [f'x_{i}' for i in range(1, 9)]
    beta = np.array([10, 20, -10, 0.3, 1, 0, 0, -0.5])
    same = (np.full(8, 10.0), np.full(8, 10.0))
    diff = (np.array([100, 10, 10, 10, 100, 10, 10, 100.0]), np.array([100, 10, 10, 10, 100, 10, 10, 100.0]))

    for name, (mu, var), truth in [('model 1: same scale', same, np.abs(beta) * np.sqrt(same[1])),
                                   ('model 2: different scales', diff, np.abs(beta) * np.sqrt(diff[1])),
                                   ('model 3: interactions', diff, None)]:
        X = pd.DataFrame(rng.normal(mu, np.sqrt(var), size=(n, 8)), columns=cols)
        y = X.values @ beta + rng.normal(0, 10, n)
        if truth is None:
            inter = [('x_1', 'x_2'), ('x_1', 'x_7'), ('x_1', 'x_8'), ('x_2', 'x_6'), ('x_7', 'x_8'), ('x_6', 'x_8')]
            y = y + sum(c * X[a] * X[b] / 10 for c, (a, b) in zip([5, 5, 2, 2, 10, 10], inter))
        model = LinearRegression().fit(X.values, y)
        df = X.assign(target=y)

        acme = ACME(model, 'target', features=cols, K=50)
        _, t_acme = timed(acme.explain, df, robust=True)
        shap_imp, t_shap = timed(kernel_shap_importance, model.predict, X)
        imp = acme.feature_importance()['importance'].reindex(cols)
        line = f'{name}: R2={model.score(X.values, y):.3f} | ACME {t_acme:.2f}s vs KernelSHAP {t_shap:.2f}s | spearman(ACME,SHAP)={spearman(imp, shap_imp):.3f}'
        if truth is not None:
            line += f' | nDCG vs truth: ACME={ndcg_score([truth], [imp.values]):.3f} SHAP={ndcg_score([truth], [shap_imp.values]):.3f}'
        print(line)
        save(acme.summary_plot(), 'synthetic_' + name.split(':')[0].replace(' ', ''))


# ----------------------------------------------------------------------------------------------------------------
def make_models():
    from catboost import CatBoostRegressor
    found = {'linear': LinearRegression(), 'random_forest': RandomForestRegressor(n_estimators=100, random_state=0),
             'catboost': CatBoostRegressor(verbose=False, random_seed=0, allow_writing_files=False), 'svr': SVR()}
    try:  # optional: both need the OpenMP runtime (brew install libomp on macOS)
        import xgboost as xgb
        import lightgbm as lgb
        found.update(xgboost=xgb.XGBRegressor(random_state=0), lightgbm=lgb.LGBMRegressor(random_state=0, verbose=-1))
    except Exception as e:
        print('skipping xgboost/lightgbm:', str(e).strip().splitlines()[0])
    return found


def models(k=5):
    d = load_diabetes(as_frame=True)
    df, features = d.frame.rename(columns={'target': 'target'}), d.feature_names
    X, y = df[features], df['target']
    rows = []
    for name, model in make_models().items():
        model.fit(X, y)
        acme = ACME(model, 'target', features=features, K=50)
        _, t_acme = timed(acme.explain, df, robust=True)
        imp = acme.feature_importance()['importance']
        shap_imp, t_shap = timed(kernel_shap_importance, model.predict, X, n_explain=50, nsamples=100)
        top, rest = list(imp.index[:k]), [f for f in features if f not in imp.index[:k]]
        mse = lambda cols: mean_squared_error(y, type(model)(**model.get_params()).fit(X[cols], y).predict(X[cols]))
        rows.append({'model': name, 'mse_full': mean_squared_error(y, model.predict(X)), f'mse_top{k}': mse(top),
                     f'mse_without_top{k}': mse(rest), 'acme_s': t_acme, 'shap_s': t_shap, 'spearman_vs_shap': spearman(imp, shap_imp)})
    print(pd.DataFrame(rows).set_index('model').round(3).to_string())


# ----------------------------------------------------------------------------------------------------------------
def shap_cost():
    d = load_diabetes(as_frame=True)
    X, y = d.data, d.target
    rf = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, y)
    for nsamples in (5, 10, 20, 100):
        _, t = timed(kernel_shap_importance, rf.predict, X, n_explain=50, nsamples=nsamples)
        print(f'KernelSHAP nsamples={nsamples}: {t:.2f}s')
    for bg in (5, 10, 50):
        _, t = timed(kernel_shap_importance, rf.predict, X, n_background=bg, n_explain=50)
        print(f'KernelSHAP background={bg}: {t:.2f}s')
    _, t = timed(ACME(rf, 'target', features=list(X.columns), K=50).explain, d.frame, robust=True)
    print(f'AcME explain: {t:.2f}s')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('benchmark', choices=['synthetic', 'models', 'shap-cost'])
    a = p.parse_args()
    {'synthetic': synthetic, 'models': models, 'shap-cost': shap_cost}[a.benchmark]()
