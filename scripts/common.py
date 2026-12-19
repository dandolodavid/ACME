"""Helpers shared by the scripts (they replace what the notebooks copy-pasted).

Plotly figures are written as HTML in scripts/out/ instead of being shown, so every script also runs headless.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
NB = ROOT / 'notebook'
AD_DATA = NB / 'anomaly_detection_notebook' / 'ad_datasets'
IND_DATA = NB / 'industrial_anomaly_detection' / 'ad_industrial_datasets'
OUT = ROOT / 'scripts' / 'out'
OUT.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings('ignore')
np.random.seed(0)

from ACME.ACME import ACME  # noqa: E402,F401  (re-exported for the scripts)


def save(fig, name):
    path = OUT / (name + '.html')
    fig.write_html(path)
    print('  plot ->', path.relative_to(ROOT))


def timed(fn, *args, **kwargs):
    start = time.time()
    result = fn(*args, **kwargs)
    return result, time.time() - start


# ----------------------------------------------------------------------------------------------------------------
# Anomaly detection
# ----------------------------------------------------------------------------------------------------------------
DEFAULT_AD_WEIGHTS = {'delta': 0.3, 'ratio': 0.2, 'change': 0.3, 'distance': 0.2}


def if_score(model, X):
    """IsolationForest decision_function (higher = more normal) -> anomaly score in [0, 1], 0.5 = threshold."""
    return 0.5 * (-model.decision_function(X) + 1)


def pyod_score_function(model, eps=0.1):
    """Score function for a fitted pyod model, rescaled so that the model threshold maps to 0.5."""
    raw = model.decision_scores_
    half = max(abs(raw.max() - model.threshold_), abs(raw.min() - model.threshold_)) + eps
    lb, ub = model.threshold_ - half, model.threshold_ + half
    return lambda m, X: (m.decision_function(X) - lb) / (ub - lb)


def predicted_anomalies(model, data, features):
    """IsolationForest-style predict (-1 anomaly) -> 0/1."""
    return (model.predict(data[features]) == -1).astype(int)


def explain_anomalies(acme, anomalies, weights=None, sum_local=False):
    """Local AcME-AD explanation of every row of `anomalies`.

    Returns (rankings, sub_scores): rankings[i, f] is the rank of feature f for anomaly i (1 = most important),
    sub_scores maps ratio/delta/change/distance_to_change to the same (anomalies x features) layout.
    """
    rankings, sub = [], {k: [] for k in ('ratio', 'delta', 'change', 'distance_to_change')}
    for _, row in anomalies.iterrows():
        table = acme.explain_local(row).feature_importance(local=True, weights=weights or DEFAULT_AD_WEIGHTS, sum_local=sum_local)
        rankings.append(table['importance'].rank(ascending=False, method='min'))
        for k in sub:
            sub[k].append(table[k])
    return pd.DataFrame(rankings).reset_index(drop=True), {k: pd.DataFrame(v).reset_index(drop=True) for k, v in sub.items()}


def rank_distribution(rankings):
    """(position x feature) share of anomalies that rank each feature in each position."""
    counts = rankings.apply(pd.Series.value_counts).fillna(0)
    return counts / counts.sum()


def shap_rankings(score_fn, background, to_explain):
    """KernelSHAP |values| ranked per row (1 = most important), same layout as explain_anomalies()."""
    import shap
    values = shap.KernelExplainer(score_fn, background).shap_values(to_explain, silent=True)
    return pd.DataFrame(np.abs(values), columns=background.columns).rank(axis=1, ascending=False, method='min')


def prf(y_true, y_pred):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    return {'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f, 4)}


def load_glass_ad():
    """Glass as anomaly detection: types 1-4 inliers, 5-7 outliers."""
    data = pd.read_csv(AD_DATA / 'glass.data', index_col=0, header=None,
                       names=['RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type'])
    data['Target'] = (~data['Type'].isin([1, 2, 3, 4])).astype(int)
    return data, [c for c in data.columns if c not in ('Type', 'Target')]


def load_satellite():
    """Statlog satellite as anomaly detection: classes 2, 4, 5 are the outliers."""
    rows = []
    for name in ('sat.trn', 'sat.tst'):
        rows += [line.split() for line in (AD_DATA / 'satellite' / name).read_text().splitlines() if line.strip()]
    data = pd.DataFrame(rows).astype(int).rename(columns={36: 'Type'})
    data['Target'] = data['Type'].isin([2, 4, 5]).astype(int)
    return data, [c for c in data.columns if c not in ('Type', 'Target')]
