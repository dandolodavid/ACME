"""AcME-AD experiments (replaces the IF_*, time_comparison and industrial_anomaly_detection notebooks).

    python scripts/anomaly.py glass                       # explain the Type-7 anomalies of Glass with Isolation Forest
    python scripts/anomaly.py synthetic                   # x-axis / y-axis / bisector outliers, known ground truth
    python scripts/anomaly.py feature-selection glass     # top-k AcME features vs random features (or: satellite)
    python scripts/anomaly.py time [--background N]       # AcME-AD vs KernelSHAP time on Satellite
    python scripts/anomaly.py tep [--model if|loda|lof|ecod] [--fault 12]
    python scripts/anomaly.py piade [--model if|loda|lof] [--equipment 2]

Common options: --shap (compare with KernelSHAP rankings), --max-anomalies N (explain a random subset, for speed).
"""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from common import (ACME, AD_DATA, IND_DATA, explain_anomalies, if_score, load_glass_ad, load_satellite, prf,
                    pyod_score_function, rank_distribution, save, shap_rankings, timed)
from ACME.visual_utils import feature_importance_distribution_barplot, sub_scores_distributions


def fit_detector(kind, data, features, contamination='auto', **kw):
    """Fit an anomaly detector. Returns (model, score_function(model, X) in [0,1] with 0.5 = threshold, predictions 0/1)."""
    if kind == 'if':
        model = IsolationForest(random_state=0, contamination=contamination, **kw).fit(data[features])
        return model, if_score, (model.predict(data[features]) == -1).astype(int)
    from pyod.models.ecod import ECOD
    from pyod.models.loda import LODA
    from pyod.models.lof import LOF
    contamination = 0.1 if contamination == 'auto' else contamination
    model = {'loda': LODA, 'lof': LOF, 'ecod': ECOD}[kind](contamination=contamination).fit(data[features])
    return model, pyod_score_function(model), model.labels_.astype(int)


def explain_group(label, acme, to_explain, features, background=None, shap_too=False, max_anomalies=None, expected=None, plots=True):
    """Explain every anomaly of `to_explain`; print what the ranking looks like and save the standard plots.
    `expected`: features that should come first (known ground truth) -> prints the hit rate."""
    if max_anomalies and len(to_explain) > max_anomalies:
        to_explain = to_explain.sample(max_anomalies, random_state=0)
    (rankings, sub), secs = timed(explain_anomalies, acme, to_explain[features], sum_local=True)
    dist = rank_distribution(rankings)
    print(f'\n[{label}] {len(to_explain)} anomalies explained in {secs:.1f}s ({secs / max(len(to_explain), 1) * 1000:.0f} ms each)')
    print('  share of anomalies with each feature ranked 1st:', dist.loc[1].round(2).sort_values(ascending=False).head(5).to_dict())
    if expected:
        print(f'  ground truth: {expected} ranked first in {rankings[expected].min(axis=1).eq(1).mean():.0%} and in the top 5 in {rankings[expected].min(axis=1).le(5).mean():.0%} of anomalies')
    if plots:
        save(feature_importance_distribution_barplot(dist, title=label), f'ad_{label}_acme_ranking')
        save(sub_scores_distributions(sub['ratio'], sub['delta'], sub['change'], sub['distance_to_change']), f'ad_{label}_subscores')
        save(acme.bar_plot(), f'ad_{label}_bar')
    if shap_too:
        shap_rank, secs = timed(shap_rankings, lambda X: acme._score_function(acme._model, X), background[features], to_explain[features])
        print(f'  KernelSHAP: {secs:.1f}s; mean rank correlation with AcME-AD: '
              f'{np.mean([rankings.iloc[i].corr(shap_rank.iloc[i], method="spearman") for i in range(len(rankings))]):.3f}')
        if plots:
            save(feature_importance_distribution_barplot(rank_distribution(shap_rank), title=label + ' (SHAP)'), f'ad_{label}_shap_ranking')
    return rankings


def make_acme(model, score_fn, data, features, K=70):
    return ACME(model, 'Score', features=features, K=K, task='ad', score_function=score_fn).explain(data[features], robust=True)


# ----------------------------------------------------------------------------------------------------------------
def glass(a):
    data, features = load_glass_ad()
    model, score_fn, data['Prediction'] = fit_detector('if', data, features, n_estimators=100, max_samples=32)
    print('Glass | IF', prf(data['Target'], data['Prediction']))
    acme = make_acme(model, score_fn, data, features)
    to_explain = data[(data['Type'] == 7) & (data['Prediction'] == 1)]
    explain_group('glass_type7', acme, to_explain, features, data, a.shap, a.max_anomalies)
    row = to_explain.sample(1, random_state=0).iloc[0]
    local = acme.explain_local(row)
    save(local.summary_plot(local=True), 'ad_glass_local')
    save(local.feature_exploration('Al', local=True, plot=True), 'ad_glass_local_Al')


def synthetic(a):
    sys.path.insert(0, str(AD_DATA))
    from synthetic_data_generation import DIFFI_dataset, generate_axis, generate_bisec_2d
    np.random.seed(0)
    data = DIFFI_dataset(900, 100, [0, 3], [4, 30], 6)
    features = list(data.columns.drop('Target'))
    half = lambda axis: np.concatenate([generate_axis(50, axis, 10, 40, 6), generate_axis(50, axis, -40, -10, 6)])
    bisec = np.concatenate([generate_bisec_2d(50, 10, 40, np.pi / 4, 6), generate_bisec_2d(50, -40, -10, np.pi / 4, 6)])
    test = pd.concat([pd.DataFrame(m, columns=features).assign(Type=t) for m, t in [(half(0), 'x_axis'), (half(1), 'y_axis'), (bisec, 'bisec')]])
    model, score_fn, data['Prediction'] = fit_detector('if', data, features, n_estimators=100, max_samples=256)
    test['Score'] = score_fn(model, test[features])
    test['Prediction'] = (model.predict(test[features]) == -1).astype(int)
    print('Synthetic | train', prf(data['Target'], data['Prediction']), '| test (all outliers) recall', prf(np.ones(len(test)), test['Prediction'])['recall'])
    acme = make_acme(model, score_fn, data, features)
    for t, expected in [('x_axis', ['x0']), ('y_axis', ['x1']), ('bisec', ['x0', 'x1'])]:
        explain_group('synthetic_' + t, acme, test[(test['Type'] == t) & (test['Prediction'] == 1)], features, data,
                      a.shap, a.max_anomalies, expected=expected)


def feature_selection(a):
    """Rank features by aggregating AcME-AD local rankings over several IF seeds, then compare IF trained on the
    top-k features against IF on k random features."""
    data, features = load_glass_ad() if a.dataset == 'glass' else load_satellite()
    params = dict(n_estimators=200, max_samples=32) if a.dataset == 'glass' else dict(n_estimators=100, max_samples=64)
    s_agg = pd.Series(0.0, index=features)
    for seed in range(a.seeds):
        model = IsolationForest(random_state=seed, **params).fit(data[features])
        data_s = data.assign(Score=if_score(model, data[features]), Prediction=(model.predict(data[features]) == -1).astype(int))
        acme = make_acme(model, if_score, data_s, features)
        anomalies = data_s[data_s['Prediction'] == 1]
        if a.max_anomalies and len(anomalies) > a.max_anomalies:
            anomalies = anomalies.sample(a.max_anomalies, random_state=seed)
        importance = pd.concat([acme.explain_local(r).feature_importance(local=True)['importance'] for _, r in anomalies[features].iterrows()], axis=1).sum(axis=1)
        # an aggregation score that rewards a high rank: 1 - log(rank) / log(p)
        s_agg += 1 - np.log(importance.rank(ascending=False)) / np.log(len(features))
        print(f'seed {seed}: {len(anomalies)} anomalies explained')
    order = s_agg.sort_values(ascending=False).index.tolist()
    print('most important features:', order[:6])

    rng = np.random.default_rng(0)
    rows = []
    for k in range(1, len(features) + 1):
        res = {'acme': [], 'random': []}
        for s in range(a.runs):
            for name, cols in (('acme', order[:k]), ('random', list(rng.choice(features, k, replace=False)))):
                m = IsolationForest(random_state=s, **params).fit(data[cols])
                res[name].append(prf(data['Target'], (m.predict(data[cols]) == -1).astype(int))['f1'])
        rows.append({'k': k, 'f1_acme': np.median(res['acme']), 'f1_random': np.median(res['random'])})
    out = pd.DataFrame(rows).set_index('k').round(3)
    print(out.to_string())
    import plotly.graph_objects as go
    fig = go.Figure([go.Scatter(x=out.index, y=out[c], mode='lines+markers', name=c) for c in out.columns])
    save(fig.update_layout(xaxis_title='number of features', yaxis_title='median F1'), f'ad_feature_selection_{a.dataset}')


def time_comparison(a):
    data, features = load_satellite()
    model, score_fn, data['Prediction'] = fit_detector('if', data, features)
    print('Satellite | IF', prf(data['Target'], data['Prediction']))
    anomalies = data[data['Prediction'] == 1]
    import shap
    shap_fn = lambda X: if_score(model, X)  # same score as AcME (the notebook used the opposite sign)
    # the whole dataset as background (--background 0, as in the paper) makes KernelSHAP take hours
    background = (data[features] if not a.background else data[features].sample(min(a.background, len(data)), random_state=0)).values
    rows = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        sample = anomalies.sample(frac=frac, random_state=0)[features]
        sample = sample.head(a.max_anomalies) if a.max_anomalies else sample

        def with_acme():
            acme = make_acme(model, score_fn, data, features, K=50)
            for _, r in sample.iterrows():
                acme.explain_local(r).feature_importance(local=True)
        _, t_acme = timed(with_acme)
        _, t_shap = timed(lambda: shap.KernelExplainer(shap_fn, background).shap_values(sample.values, silent=True))
        rows.append({'anomalies': len(sample), 'acme_s': t_acme, 'kernelshap_s': t_shap})
        print(rows[-1])
    import plotly.graph_objects as go
    out = pd.DataFrame(rows).set_index('anomalies')
    save(go.Figure([go.Scatter(x=out.index, y=out[c], name=c, mode='lines+markers') for c in out.columns]).update_layout(
        yaxis_type='log', xaxis_title='anomalies explained', yaxis_title='seconds'), 'ad_time_satellite')


def tep(a):
    normal = pd.read_csv(IND_DATA / 'TEP_FaultFree_Training_subsample_70_3.csv')
    faulty = pd.read_csv(IND_DATA / 'TEP_Faulty_Training_subsample_70_3_removedfirst20.csv')
    features = list(normal.columns[3:-1])  # xmeas_* and xmv_*
    datasets = {}
    for i in range(1, 21):
        f = faulty[faulty['faultNumber'] == i].reset_index(drop=True)
        d = pd.concat([normal, f]).reset_index(drop=True)
        datasets[i] = (d, len(f) / len(d))

    rows = []
    for i, (d, cont) in datasets.items():
        if a.fault and i != a.fault:
            continue
        model, score_fn, pred = fit_detector(a.model, d, features, cont, **({'n_estimators': 200, 'max_samples': 128} if a.model == 'if' else {}))
        rows.append({'fault': i, **prf(d['Target'], pred), 'avg_precision': round(average_precision_score(d['Target'], score_fn(model, d[features])), 4)})
    print(pd.DataFrame(rows).set_index('fault').to_string())
    if not a.fault:
        return

    d, cont = datasets[a.fault]
    model, score_fn, d['Prediction'] = fit_detector(a.model, d, features, cont, **({'n_estimators': 200, 'max_samples': 128} if a.model == 'if' else {}))
    acme = make_acme(model, score_fn, d, features, K=50)
    explain_group(f'tep_fault{a.fault}_{a.model}', acme, d[d['Prediction'] == 1], features, d.sample(100, random_state=0),  # KernelSHAP cost grows with the background size
                  a.shap, a.max_anomalies, expected=['xmeas_11'] if a.fault == 12 else None)  # xmeas_11 is the known root cause of fault 12


def piade(a):
    data = pd.read_csv(IND_DATA / 'piade_sequences_1h_data.csv').drop(columns=['interval_start']).fillna(0)
    features = [c for c in data.columns if c != 'equipment_ID']
    equipments = list(data['equipment_ID'].unique())
    for n, eq in enumerate(equipments, 1):
        if a.equipment and n != a.equipment:
            continue
        d = data[data['equipment_ID'] == eq].copy()
        model, score_fn, d['Prediction'] = fit_detector(a.model, d, features, 'auto' if a.model == 'if' else 0.01)
        acme = make_acme(model, score_fn, d, features, K=50)
        explain_group(f'piade_eq{n}_{a.model}', acme, d[d['Prediction'] == 1], features, d, a.shap, a.max_anomalies)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, fn in [('glass', glass), ('synthetic', synthetic), ('feature-selection', feature_selection),
                     ('time', time_comparison), ('tep', tep), ('piade', piade)]:
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument('--shap', action='store_true')
        s.add_argument('--max-anomalies', type=int)
        if name == 'time':
            s.add_argument('--background', type=int, default=100, help='KernelSHAP background size, 0 = all the rows')
        if name == 'feature-selection':
            s.add_argument('dataset', choices=['glass', 'satellite'])
            s.add_argument('--seeds', type=int, default=5)
            s.add_argument('--runs', type=int, default=10, help='IF retrainings per k (the notebook used 50)')
        if name in ('tep', 'piade'):
            s.add_argument('--model', choices=['if', 'loda', 'lof', 'ecod'], default='if')
        if name == 'tep':
            s.add_argument('--fault', type=int)
        if name == 'piade':
            s.add_argument('--equipment', type=int)
    args = p.parse_args()
    args.fn(args)
