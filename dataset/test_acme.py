"""
End-to-end checks of ACME on the synthetic datasets of make_datasets.py, where the right answer is known.

Run:  python -m pytest dataset/test_acme.py -q      (needs scikit-learn and pytest)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from ACME.ACME import ACME  # noqa: E402
import make_datasets  # noqa: E402


def load(name):
    if not (HERE / f'{name}.csv').exists():
        make_datasets.main()
    return pd.read_csv(HERE / f'{name}.csv')


def spearman(a, b):
    return pd.Series(np.asarray(a, dtype=float)).corr(pd.Series(np.asarray(b, dtype=float)), method='spearman')


# ----------------------------------------------------------------------------------------------------------------
# Regression: y = 4*x1 - 2*x2 + 1.5*c + 0*x3
# ----------------------------------------------------------------------------------------------------------------
REG_FEATURES = ['x1', 'x2', 'x3', 'c']


@pytest.fixture(scope='module')
def reg():
    df = load('regression')
    model = LinearRegression().fit(df[REG_FEATURES].values, df['y'])
    data = df[REG_FEATURES].copy()
    data['pred'] = model.predict(data.values)
    acme = ACME(model, 'pred', features=REG_FEATURES, cat_features=['c'], K=50).explain(data)
    return model, data, acme


def test_reg_ranking(reg):
    _, _, acme = reg
    imp = acme.feature_importance()['importance']
    assert list(imp.index) == ['x1', 'x2', 'c', 'x3']
    assert imp['x3'] < 0.01 * imp['x1']  # noise feature


def test_reg_direction(reg):
    _, _, acme = reg
    table = acme.summary_table()
    assert spearman(table.loc['x1', 'quantile'], table.loc['x1', 'effect']) > 0.99
    assert spearman(table.loc['x2', 'quantile'], table.loc['x2', 'effect']) < -0.99


def test_reg_effect_relative_to_baseline(reg):
    # paper Eq. 2: effect = (predict - baseline_prediction) / std * range, so it keeps the sign of the change from the baseline
    _, _, acme = reg
    table = acme.summary_table()
    for feature in REG_FEATURES:
        rows = table.loc[feature]
        delta = rows['predict'] - rows['baseline_prediction']
        scale = (rows['predict'].max() - rows['predict'].min()) / np.std(delta)
        assert np.allclose(rows['effect'], delta * scale)


def test_reg_baseline(reg):
    model, data, acme = reg
    baseline = acme.baseline_values()
    assert np.allclose(baseline[['x1', 'x2', 'x3']].values[0], data[['x1', 'x2', 'x3']].mean().values)
    assert baseline['c'].values[0] == data['c'].mode()[0]
    expected = model.predict(baseline[REG_FEATURES].values.astype(float))[0]
    assert np.allclose(acme.summary_table()['baseline_prediction'], expected)


def test_reg_local_matches_linear_model(reg):
    # for a linear model, moving feature f from the observed value v to value w changes the prediction by coef_f * (w - v)
    model, data, acme = reg
    obs = data.loc[7, REG_FEATURES]
    acme.explain_local(obs)
    table = acme.summary_table(local=True)
    assert np.isclose(table['baseline_prediction'].iloc[0], model.predict(obs.values.reshape(1, -1))[0])
    for feature, coef in zip(REG_FEATURES, model.coef_):
        rows = table.loc[feature]
        assert np.allclose(rows['predict'] - rows['baseline_prediction'], coef * (rows['original'] - obs[feature]), atol=1e-8)
    assert acme.feature_importance(local=True).index[0] == 'x1'


def test_reg_column_order_does_not_matter(reg):
    model, data, acme = reg
    shuffled = data[REG_FEATURES[::-1] + ['pred']]
    other = ACME(model, 'pred', features=REG_FEATURES, cat_features=['c'], K=50).explain(shuffled)
    pd.testing.assert_frame_equal(other.feature_importance(), acme.feature_importance())


def test_reg_features_inferred_from_dataframe(reg):
    model, data, acme = reg
    other = ACME(model, 'pred', cat_features=['c'], K=50).explain(data)
    pd.testing.assert_frame_equal(other.feature_importance(), acme.feature_importance())


def test_reg_robust_grid(reg):
    model, data, _ = reg
    table = ACME(model, 'pred', features=REG_FEATURES, cat_features=['c'], K=20).explain(data, robust=True).summary_table()
    numeric = table[table['type_feature'] == 'numeric']
    # the grid spans [0.05, 0.95]; the extra exact baseline quantile lies inside it
    assert numeric['quantile'].min() >= 0.05 - 1e-9 and numeric['quantile'].max() <= 0.95 + 1e-9


def test_reg_plots(reg):
    _, data, acme = reg
    acme.explain_local(data.loc[3, REG_FEATURES])
    for fig in [acme.summary_plot(), acme.summary_plot(local=True), acme.summary_plot(n_features=2),
                acme.bar_plot(), acme.bar_plot(local=True), acme.feature_exploration('x1', plot=True),
                acme.feature_exploration('x1', local=True, plot=True)]:
        assert len(fig.data) > 0
    assert len(acme.bar_plot(n_features=2).data[0].y) == 2


# ----------------------------------------------------------------------------------------------------------------
# Classification: class 0 / 1 / 2 by x1 thresholds, x2 and x3 noise
# ----------------------------------------------------------------------------------------------------------------
CLS_FEATURES = ['x1', 'x2', 'x3']


@pytest.fixture(scope='module')
def cls():
    df = load('classification')
    model = LogisticRegression(max_iter=1000).fit(df[CLS_FEATURES].values, df['y'])
    data = df[CLS_FEATURES].copy()
    data['pred'] = model.predict(data.values)
    return model, data


@pytest.mark.parametrize('label', [0, 1, 2])
def test_cls_x1_most_important_for_every_class(cls, label):
    model, data = cls
    acme = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=30).explain(data, label_class=label)
    imp = acme.feature_importance()['importance']
    assert imp.index[0] == 'x1'
    assert imp['x1'] > 10 * imp[['x2', 'x3']].max()
    predict = acme.summary_table()['predict']
    assert predict.between(0, 1).all()


def test_cls_direction(cls):
    model, data = cls
    up = ACME(model, 'pred', features=CLS_FEATURES, task='class').explain(data, label_class=2).summary_table().loc['x1']
    down = ACME(model, 'pred', features=CLS_FEATURES, task='class').explain(data, label_class=0).summary_table().loc['x1']
    assert spearman(up['quantile'], up['predict']) > 0.99
    assert spearman(down['quantile'], down['predict']) < -0.99


def test_cls_label_as_string(cls):
    model, data = cls
    a = ACME(model, 'pred', features=CLS_FEATURES, task='class').explain(data, label_class=2)
    b = ACME(model, 'pred', features=CLS_FEATURES, task='class').explain(data, label_class='2')
    pd.testing.assert_frame_equal(a.feature_importance(), b.feature_importance())
    with pytest.raises(ValueError):
        ACME(model, 'pred', features=CLS_FEATURES, task='class').explain(data, label_class=7)


def test_cls_multiclass(cls):
    model, data = cls
    acme = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=20).explain(data)
    imp = acme.feature_importance()
    per_class = imp[['importance_class_0', 'importance_class_1', 'importance_class_2']]
    assert np.allclose(per_class.sum(axis=1), imp['importance'])
    assert imp.index[0] == 'x1'
    assert acme.summary_plot().data[0].type == 'bar'

    # a local explanation must not change the global plot, and must equal the one from a single-class fit
    obs = data.loc[0, CLS_FEATURES]
    acme.explain_local(obs, label_class=2)
    assert acme.summary_plot().data[0].type == 'bar'
    single = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=20).explain(data, label_class=2)
    single.explain_local(obs, label_class=2)
    pd.testing.assert_frame_equal(acme.feature_importance(local=True), single.feature_importance(local=True))
    assert len(acme.summary_table(local=True).loc['x1']) == len(single.summary_table(local=True).loc['x1'])
    assert np.isclose(acme.summary_table(local=True)['baseline_prediction'].iloc[0],
                      model.predict_proba(obs.values.reshape(1, -1))[0, 2])
    assert len(acme.summary_plot(local=True).data) > 0


# ----------------------------------------------------------------------------------------------------------------
# Anomaly detection: Isolation Forest, anomalies shifted only in a1 (type 1) or only in a2 (type 2)
# ----------------------------------------------------------------------------------------------------------------
AD_FEATURES = ['a1', 'a2', 'a3', 'a4']


def score_function(model, data):
    # map decision_function to [0, 1]: > 0.5 means anomaly
    return (-model.decision_function(data.reshape(-1, len(AD_FEATURES))) + 1) / 2


@pytest.fixture(scope='module')
def ad():
    df = load('anomaly')
    model = IsolationForest(random_state=0).fit(df[AD_FEATURES].values)
    data = df[AD_FEATURES].copy()
    data['score'] = score_function(model, data.values)
    acme = ACME(model, 'score', features=AD_FEATURES, task='ad', score_function=score_function, K=50)
    acme.explain(data, robust=True)
    return df['anomaly_type'], data, acme


def test_ad_scores_separate_anomalies(ad):
    kind, data, _ = ad
    assert data['score'].between(0, 1).all()
    assert (data.loc[kind > 0, 'score'] > 0.5).mean() > 0.9
    assert (data.loc[kind == 0, 'score'] > 0.5).mean() < 0.1


@pytest.mark.parametrize('anomaly_type, feature', [(1, 'a1'), (2, 'a2')])
def test_ad_local_explanation_finds_shifted_feature(ad, anomaly_type, feature):
    kind, data, acme = ad
    anomalies = data.loc[kind == anomaly_type]
    others = [f for f in AD_FEATURES if f != feature]
    # "pure" anomalies: only the shifted feature is unusual. Others can be extreme by chance in a second feature too
    # (e.g. a3 = -3.3), and then fixing the shifted feature alone correctly does NOT make them normal (change = 0)
    pure = (anomalies[others].abs() < 2).all(axis=1)
    top, change = [], []
    for idx in anomalies.index:
        acme.explain_local(data.loc[idx, AD_FEATURES])
        imp = acme.feature_importance(local=True)
        top.append(imp.index[0] == feature)
        change.append(imp.loc[feature, 'change'] == 1)
    assert np.mean(top) >= 0.9
    assert np.mean(np.array(change)[pure.values]) >= 0.9  # bringing the feature back to typical values makes it normal

    # detailed checks on a typical anomaly (median score)
    idx = (anomalies['score'] - anomalies['score'].median()).abs().idxmin()
    acme.explain_local(data.loc[idx, AD_FEATURES])
    assert acme.feature_importance(local=True).index[0] == feature
    exploration = acme.feature_exploration(feature, local=True)
    assert {'normal', 'anomalies'} <= set(exploration['direction'])
    fig = acme.summary_plot(local=True)
    assert fig.layout.shapes[0].line.color == 'red'


@pytest.mark.parametrize('anomaly_type, feature', [(1, 'a1'), (2, 'a2')])
def test_ad_aggregated_local_importance(ad, anomaly_type, feature):
    kind, data, acme = ad
    acme.reset_local_sum_importance()
    acme.sum_local_scores(data.loc[kind == anomaly_type])
    bars = acme.bar_plot().data[0]
    assert bars.y[-1] == feature  # bars are sorted ascending: the last one is the most important
    acme.reset_local_sum_importance()


def test_ad_weights(ad):
    kind, data, acme = ad
    acme.explain_local(data.loc[data['score'].idxmax(), AD_FEATURES])
    only_delta = acme.feature_importance(local=True, weights={'ratio': 0, 'distance': 0, 'change': 0, 'delta': 1})
    assert np.allclose(only_delta['importance'], only_delta['delta'])
    with pytest.raises(ValueError):
        acme.feature_importance(local=True, weights={'change': 1})
    with pytest.raises(AttributeError):
        acme.feature_importance(local=True, weights={'ratio': 0.5, 'distance': 0.5, 'change': 0.5, 'delta': 0.5})


def test_ad_global_plots(ad):
    _, _, acme = ad
    for fig in [acme.summary_plot(), acme.bar_plot(), acme.feature_exploration('a1', plot=True)]:
        assert len(fig.data) > 0


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))


# ----------------------------------------------------------------------------------------------------------------
# Regressions for reported issues
# ----------------------------------------------------------------------------------------------------------------
class StringCatModel:
    """y = 2*a + 3*(s == 'x'); column 1 holds strings."""
    def predict(self, A):
        return 2 * A[:, 0].astype(float) + 3.0 * (A[:, 1] == 'x')


@pytest.fixture(scope='module')
def string_cat():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=300), 's': rng.choice(['x', 'y'], 300)})
    return df, ACME(StringCatModel(), 'y', features=['a', 's'], cat_features=['s'], K=10).explain(df)


def test_feature_exploration_plot_with_string_categorical(string_cat):  # issue #7
    df, acme = string_cat
    assert len(acme.feature_exploration('s', plot=True).data) > 0
    acme.explain_local(df.iloc[0][['a', 's']])
    assert len(acme.feature_exploration('s', local=True, plot=True).data) > 0


class NamedColumnsModel:
    """Fails unless it is called with a DataFrame; categorical column 'c' must keep its integer dtype."""
    def predict(self, X):
        assert isinstance(X, pd.DataFrame) and list(X.columns) == ['a', 'c']
        assert pd.api.types.is_integer_dtype(X['c'])
        return 2 * X['a'].values + X['c'].values


def test_input_as_dataframe():  # issue #8
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=200), 'c': rng.integers(0, 3, 200)})
    acme = ACME(NamedColumnsModel(), 'y', features=['a', 'c'], cat_features=['c'], K=10, input_as='dataframe').explain(df)
    acme.explain_local(df.iloc[0])
    assert acme.feature_importance().index[0] == 'a'
    assert acme.feature_importance(local=True).index[0] in ('a', 'c')


def test_input_as_dataframe_sklearn_pipeline_by_column_name():  # issue #8
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=200), 'b': rng.normal(size=200)})
    df['y'] = 2 * df['a'] - df['b']
    pipe = Pipeline([('ct', ColumnTransformer([('s', StandardScaler(), ['a', 'b'])])), ('lr', LinearRegression())]).fit(df[['a', 'b']], df['y'])
    acme = ACME(pipe, 'y', features=['a', 'b'], K=10, input_as='dataframe').explain(df)
    assert list(acme.feature_importance().index) == ['a', 'b']
    with pytest.raises(ValueError):  # the default still sends a bare array
        ACME(pipe, 'y', features=['a', 'b'], K=10).explain(df)


def test_input_as_is_validated():
    with pytest.raises(ValueError):
        ACME(LinearRegression(), 'y', input_as='frame')


def test_local_explanation_with_single_level_categorical():  # issue #9
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=200), 'b': rng.normal(size=200), 'const': 5})
    features = ['a', 'b', 'const']
    model = LinearRegression().fit(df[features].values, 2 * df['a'] - df['b'])
    acme = ACME(model, 'y', features=features, cat_features=['const'], K=10).explain(df)
    acme.explain_local(df.iloc[0][features])
    imp = acme.feature_importance(local=True)['importance']
    assert np.isclose(imp['const'], 0, atol=1e-9) and imp['a'] > 0


def test_numeric_feature_with_missing_values():  # issue #10
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=300), 'b': rng.normal(size=300)})
    df['y'] = 2 * df['a'] - df['b']
    df.loc[df.sample(30, random_state=0).index, 'a'] = np.nan
    model = HistGradientBoostingRegressor().fit(df[['a', 'b']], df['y'])
    acme = ACME(model, 'y', features=['a', 'b'], K=10).explain(df)
    table = acme.summary_table()
    assert table['quantile'].between(0, 1).all() and table['original'].notna().all()
    assert acme.feature_importance()['importance'].notna().all()
    assert acme.feature_importance().index[0] == 'a'
    acme.explain_local(df.dropna().iloc[0][['a', 'b']])
    with pytest.raises(ValueError, match='missing values'):
        acme.explain_local(df[df['a'].isna()].iloc[0][['a', 'b']])
    with pytest.raises(ValueError):
        ACME(model, 'y', features=['a', 'b'], K=10).explain(df.assign(a=np.nan))


def test_invalid_inputs_raise_clear_errors():  # issue #11
    model = LinearRegression().fit(np.random.default_rng(0).normal(size=(50, 2)), np.arange(50))
    with pytest.raises(ValueError, match='K must be'):
        ACME(model, 'y', K=1)
    with pytest.raises(ValueError, match='task must be'):
        ACME(model, 'y', task='regresion')
    from sklearn.linear_model import LogisticRegression as LR
    clf = LR().fit(np.random.default_rng(0).normal(size=(50, 2)), np.arange(50) % 2)
    with pytest.warns(UserWarning, match='classifier'):
        ACME(clf, 'y')


def test_model_returning_a_column_vector():  # issue #11
    class Column:
        def predict(self, X):
            return (2 * X[:, 0] + X[:, 1]).reshape(-1, 1)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=100), 'b': rng.normal(size=100)})
    acme = ACME(Column(), 'y', features=['a', 'b'], K=10).explain(df)
    assert list(acme.feature_importance().index) == ['a', 'b']
    acme.explain_local(df.iloc[0])


def test_distribution_plots_on_current_plotly_and_pandas():  # issue #12
    from ACME.visual_utils import feature_importance_distribution_barplot, sub_scores_distributions
    table = pd.DataFrame(np.array([[.6, .4], [.4, .6]]), columns=['a', 'b'], index=[1, 2])
    assert len(feature_importance_distribution_barplot(table).data) == 2
    assert len(feature_importance_distribution_barplot(table, threshold=0.5, n_positions=2).data) >= 2
    sub = pd.DataFrame(np.random.default_rng(0).random((5, 2)), columns=['a', 'b'])
    assert len(sub_scores_distributions(sub, sub, sub.round(), sub).data) > 0


def test_ad_default_weights_warn_instead_of_print(ad):  # issue #14
    _, data, acme = ad
    acme.explain_local(data.iloc[0][AD_FEATURES])
    with pytest.warns(UserWarning, match='default weights'):
        acme.feature_importance(local=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        acme.feature_importance(local=True, weights={'ratio': 0.2, 'distance': 0.2, 'change': 0.3, 'delta': 0.3})


def test_ad_local_bar_plot_ranks_like_the_summary_plot(ad):  # issue #14
    kind, data, acme = ad
    acme.explain_local(data.loc[kind == 1].iloc[0][AD_FEATURES])
    weights = {'ratio': 0.2, 'distance': 0.2, 'change': 0.3, 'delta': 0.3}
    bars = acme.bar_plot(local=True, weights=weights).data[0]
    expected = acme.feature_importance(local=True, weights=weights)['importance']
    assert list(bars.y[::-1]) == list(expected.index)  # bar_plot sorts ascending


def test_sum_local_scores_only_for_anomaly_detection(reg):  # issue #14
    _, data, acme = reg
    with pytest.raises(ValueError, match='anomaly detection'):
        acme.sum_local_scores(data.head(2))


def test_exploration_plot_hover_text(reg):  # issue #14
    _, _, acme = reg
    fig = acme.feature_exploration('x1', plot=True)
    assert [t.hovertemplate for t in fig.data if t.name == 'actual score'] == ['Actual prediction']


def _y_order(fig):
    return list(fig.layout.yaxis.ticktext)  # features from the bottom to the top of the plot


def test_summary_plot_order_global(reg):  # issue #4
    _, data, acme = reg
    global_order = list(acme.feature_importance().index[::-1])  # bottom -> top
    # an observation whose local ranking differs from the global one: x2 is far from the grid centre, x1 is at it
    obs = data.loc[0, REG_FEATURES].copy()
    obs['x1'], obs['x2'] = data['x1'].mean(), data['x2'].max()
    acme.explain_local(obs)
    assert _y_order(acme.summary_plot(local=True, order='global')) == global_order
    assert _y_order(acme.summary_plot(local=True)) != global_order
    assert _y_order(acme.summary_plot(local=True, order='global', n_features=2)) == global_order[-2:]
    bars = acme.bar_plot(local=True, order='global').data[0]
    assert list(bars.y) == global_order and list(bars.x) != sorted(bars.x)
    with pytest.raises(ValueError, match='order'):
        acme.summary_plot(local=True, order='both')
    with pytest.raises(ValueError, match='order'):
        acme.bar_plot(order='both')


def test_summary_plot_order_global_anomaly_detection(ad):  # issue #4
    kind, data, acme = ad
    acme.explain_local(data.loc[kind == 1].iloc[0][AD_FEATURES])
    weights = {'ratio': 0.2, 'distance': 0.2, 'change': 0.3, 'delta': 0.3}
    expected = list(acme.feature_importance().index[::-1])
    assert _y_order(acme.summary_plot(local=True, order='global', weights=weights)) == expected


def test_plot_style(reg, ad):  # clean template, height that follows the number of features, labelled AD threshold
    _, data, acme = reg
    fig = acme.summary_plot()
    assert fig.layout.template.layout.plot_bgcolor == 'white'
    assert fig.layout.height >= 450 and list(fig.layout.yaxis.ticktext) == list(acme.feature_importance().index[::-1])
    assert acme.bar_plot().layout.height == fig.layout.height  # same number of features
    kind, ad_data, ad_acme = ad
    ad_acme.explain_local(ad_data.loc[kind == 1].iloc[0][AD_FEATURES])
    local = ad_acme.summary_plot(local=True, weights={'ratio': 0.2, 'distance': 0.2, 'change': 0.3, 'delta': 0.3})
    assert local.layout.xaxis.range[0] < 0.5 < local.layout.xaxis.range[1]
    assert any(a.text == 'threshold 0.5' for a in local.layout.annotations)


class NoPredict:
    """Only usable through a score_function."""


@pytest.fixture(scope='module')
def abc():
    return pd.DataFrame(np.random.default_rng(0).normal(size=(200, 3)), columns=['a', 'b', 'c'])


def linear_score(model, X):
    return 3 * X[:, 0] + 2 * X[:, 1] + X[:, 2]


def test_score_function_returning_a_column_vector(abc):  # issue #32
    column = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=lambda m, X: linear_score(m, X).reshape(-1, 1)).explain(abc)
    flat = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=linear_score).explain(abc)
    pd.testing.assert_frame_equal(column.summary_table(), flat.summary_table())
    column.explain_local(abc.iloc[0])
    flat.explain_local(abc.iloc[0])
    pd.testing.assert_frame_equal(column.summary_table(local=True), flat.summary_table(local=True))


@pytest.mark.parametrize('n_outputs', [2, 3])
def test_multi_output_models_are_refused(abc, n_outputs):  # issue #33
    outputs = lambda X: np.column_stack([linear_score(None, X)] * n_outputs)

    class MultiOutput:
        def predict(self, X):
            return outputs(X)
    with pytest.raises(ValueError, match='one prediction per row'):
        ACME(MultiOutput(), 'y', features=['a', 'b', 'c'], K=10).explain(abc)
    with pytest.raises(ValueError, match='one prediction per row'):
        ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=lambda m, X: outputs(X)).explain(abc)
    # the way out suggested by the message
    ACME(MultiOutput(), 'y', features=['a', 'b', 'c'], K=10, score_function=lambda m, X: m.predict(X)[:, 1]).explain(abc)


def test_score_function_with_string_categories(string_cat):  # issue #34
    df, by_predict = string_cat
    acme = ACME(StringCatModel(), 'y', features=['a', 's'], cat_features=['s'], K=10, score_function=lambda m, X: m.predict(X)).explain(df)
    pd.testing.assert_frame_equal(acme.summary_table(), by_predict.summary_table())
    acme.explain_local(df.iloc[0][['a', 's']])
    assert np.isclose(acme.summary_table(local=True)['baseline_prediction'].iloc[0], 2 * df['a'][0] + 3 * (df['s'][0] == 'x'))


def test_the_model_is_called_once(abc, cls):  # issue #45
    calls = []

    def score(m, X):
        calls.append(len(X))
        return linear_score(m, X)
    acme = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=score).explain(abc)
    assert calls == [1 + 3 * 10]
    acme.explain_local(abc.iloc[0])
    assert len(calls) == 2

    model, data = cls

    class Counting:
        classes_ = model.classes_

        def predict_proba(self, X):
            calls.append(len(X))
            return model.predict_proba(X)
    calls.clear()
    ACME(Counting(), 'pred', features=CLS_FEATURES, task='class', K=10).explain(data)
    assert calls == [1 + 3 * 10]  # one call for all the classes


@pytest.mark.parametrize('name', ['quantile', 'feature', 'type_feature', 'original', 'effect'])
def test_features_named_like_internal_columns(abc, name):  # issue #41
    expected = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=linear_score).explain(abc)
    renamed = abc.rename(columns={'a': name})
    acme = ACME(NoPredict(), 'y', features=[name, 'b', 'c'], K=10, score_function=linear_score).explain(renamed)
    assert list(acme.feature_importance().index) == [name, 'b', 'c']
    assert np.allclose(acme.feature_importance()['importance'], expected.feature_importance()['importance'])
    acme.explain_local(renamed.iloc[0])
    expected.explain_local(abc.iloc[0])
    assert np.allclose(acme.feature_importance(local=True)['importance'], expected.feature_importance(local=True)['importance'])
    for local in (False, True):
        assert len(acme.summary_plot(local=local).data) > 0 and len(acme.feature_exploration(name, local=local, plot=True).data) > 0


def test_importance_is_scale_invariant(abc):  # issue #30
    def importance(s):
        acme = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=20, score_function=lambda m, X: s * linear_score(m, X)).explain(abc)
        return acme.feature_importance()['importance'] / s
    for s in (1e-2, 1e-4, 1e4):
        assert np.allclose(importance(s), importance(1))


def test_constant_prediction_has_zero_importance(abc):  # issue #30: no 0/0
    acme = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=20, score_function=lambda m, X: X[:, 0]).explain(abc)
    assert (acme.feature_importance()['importance'][['b', 'c']] == 0).all()


@pytest.mark.parametrize('dtype', ['bool', 'boolean'])
@pytest.mark.parametrize('input_as', ['array', 'dataframe'])
def test_boolean_features_are_used_as_0_1(abc, dtype, input_as):  # issue #39
    class Linear:
        def predict(self, X):
            return linear_score(None, np.asarray(X, dtype=float))
    as_bool, as_float = abc.copy(), abc.copy()
    as_bool['c'] = (abc['c'] > 0).astype(dtype)
    as_float['c'] = (abc['c'] > 0).astype(float)
    a, b = [ACME(Linear(), 'y', features=['a', 'b', 'c'], K=10, input_as=input_as).explain(df) for df in (as_bool, as_float)]
    pd.testing.assert_frame_equal(a.summary_table(), b.summary_table())
    before = as_bool.iloc[0].copy()
    a.explain_local(as_bool.iloc[0])
    b.explain_local(as_float.iloc[0])
    pd.testing.assert_frame_equal(a.feature_importance(local=True), b.feature_importance(local=True))
    pd.testing.assert_series_equal(as_bool.iloc[0], before)  # the caller's data is not touched


def test_missing_category_is_not_a_level(string_cat):  # issue #40
    df, _ = string_cat
    df = df.copy()
    df.loc[df.index[:20], 's'] = np.nan
    acme = ACME(StringCatModel(), 'y', features=['a', 's'], cat_features=['s'], K=10).explain(df)
    assert list(acme.summary_table().loc['s', 'original']) == ['x', 'y']
    with pytest.raises(ValueError, match='only missing values'):
        ACME(StringCatModel(), 'y', features=['a', 's'], cat_features=['s'], K=10).explain(df.head(20))


@pytest.mark.parametrize('kind', [pd.Index, np.array, tuple])
def test_features_can_be_any_sequence(reg, kind):  # issue #42
    model, data, acme = reg
    other = ACME(model, 'pred', features=kind(REG_FEATURES), cat_features=kind(['c']), K=50).explain(data)
    pd.testing.assert_frame_equal(other.feature_importance(), acme.feature_importance())
    other.explain_local(data.iloc[0])


def test_methods_called_too_early_say_what_to_call(abc):  # issue #44
    acme = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=linear_score)

    def calls(local):
        return [lambda: acme.feature_importance(local=local), lambda: acme.summary_plot(local=local), lambda: acme.bar_plot(local=local),
                lambda: acme.feature_exploration('a', local=local), lambda: acme.summary_table(local=local), lambda: acme.baseline_values(local=local)]
    for call in calls(False) + calls(True) + [lambda: acme.explain_local(abc.iloc[0])]:
        with pytest.raises(RuntimeError, match=r'call explain\(\)'):
            call()
    acme.explain(abc)
    for call in calls(True):
        with pytest.raises(RuntimeError, match=r'call explain_local\(\)'):
            call()


def test_sum_local_scores_with_duplicated_index_and_weights(ad):  # issue #43
    kind, data, acme = ad
    rows = data.loc[kind == 1].head(3)
    weights = {'ratio': 0, 'distance': 0, 'change': 0, 'delta': 1}
    expected = sum(acme.explain_local(r).feature_importance(local=True, weights=weights)['importance'][AD_FEATURES] for _, r in rows[AD_FEATURES].iterrows())
    acme.reset_local_sum_importance()
    acme.sum_local_scores(rows.set_axis([5, 5, 6]), weights=weights)
    bars = acme.bar_plot().data[0]
    acme.reset_local_sum_importance()
    assert np.allclose(pd.Series(bars.x, index=bars.y)[AD_FEATURES], expected, atol=1e-3)


def test_plots_do_not_round_the_data(abc, cls):  # issue #31
    acme = ACME(NoPredict(), 'y', features=['a', 'b', 'c'], K=10, score_function=lambda m, X: 1e-6 * linear_score(m, X)).explain(abc)
    acme.explain_local(abc.iloc[0])
    for local in (False, True):
        bars = acme.bar_plot(local=local).data[0]
        assert np.allclose(bars.x[::-1], acme.feature_importance(local=local)['importance'], rtol=1e-9, atol=0) and min(bars.x) > 0
    points = acme.summary_plot(local=True).data[0]
    assert np.allclose(np.sort(points.x), np.sort(acme.summary_table(local=True)['predict']), rtol=1e-9, atol=0)

    model, data = cls
    multi = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=10).explain(data)
    first_class = multi.summary_plot().data[-1]
    assert np.allclose(np.sort(first_class.x), np.sort(multi.feature_importance()['importance_class_0']), rtol=1e-9, atol=0)


def test_multiclass_feature_exploration_is_per_class(cls):  # issue #35
    model, data = cls
    acme = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=10).explain(data)
    baselines = acme.metadata()['global_explain']['baseline_pred']
    assert np.isclose(sum(baselines.values()), 1)
    for label in (0, 1, 2):
        single = ACME(model, 'pred', features=CLS_FEATURES, task='class', K=10).explain(data, label_class=label)
        table = acme.feature_exploration('x1', label_class=str(label))
        expected = single.feature_exploration('x1')
        assert np.allclose(table[['predict', 'effect', 'baseline_prediction']], expected[['predict', 'effect', 'baseline_prediction']])
        assert np.isclose(baselines[label], single.metadata()['global_explain']['baseline_pred'])
        assert acme.feature_exploration('x1', label_class=label, plot=True).data[0].base == expected['baseline_prediction'].iloc[0]
    with pytest.raises(ValueError, match='label_class'):
        acme.feature_exploration('x1')
    with pytest.raises(ValueError, match='not found'):
        acme.feature_exploration('x1', label_class=7)
    acme.explain_local(data.iloc[0], label_class=2)
    assert len(acme.feature_exploration('x1', local=True)) == 11


@pytest.mark.skipif(int(pd.__version__.split('.')[0]) >= 3, reason='the option does nothing since pandas 3')
def test_import_leaves_the_pandas_options_alone():  # issue #50
    assert pd.options.mode.chained_assignment == 'warn'


def test_ad_score_of_exactly_half_is_an_anomaly_everywhere():  # issue #36
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.uniform(size=2000), 'b': rng.normal(size=2000)})
    steps = lambda m, X: np.select([X[:, 0] > 0.5, X[:, 0] > 0.2], [0.7, 0.5], 0.3)
    acme = ACME(NoPredict(), 'y', features=['a', 'b'], task='ad', score_function=steps).explain(df)
    acme.explain_local(pd.Series({'a': 0.52, 'b': 0.0}))
    imp = acme.feature_importance(local=True).loc['a']
    assert imp['change'] == 1 and 0.3 < imp['distance_to_change'] < 0.35  # the flip is at a = 0.2, not at 0.5
    table = acme.feature_exploration('a', local=True)
    assert (table.loc[table['predict'] == 0.5, 'direction'] == 'anomalies').all()
    # from a score of exactly 0.5, only going below is a flip
    acme.explain_local(pd.Series({'a': 0.4, 'b': 0.0}))
    assert 0.18 < acme.feature_importance(local=True).loc['a', 'distance_to_change'] < 0.23


def test_ad_needs_a_score_in_0_1(ad):  # issue #38
    _, data, acme = ad
    model = acme.metadata()['model']
    with pytest.raises(ValueError, match='needs a score_function'):
        ACME(model, 'score', features=AD_FEATURES, task='ad')
    raw = ACME(model, 'score', features=AD_FEATURES, task='ad', K=10, score_function=lambda m, X: m.predict(X))  # -1 / 1
    with pytest.warns(UserWarning, match=r'should be in \[0, 1\]'):
        raw.explain(data)
    with pytest.warns(UserWarning, match=r'should be in \[0, 1\]'):
        raw.explain_local(data.iloc[0])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        acme.explain(data, robust=True).explain_local(data.iloc[0])


@pytest.mark.parametrize('names', ['pqrst', 'ptqrs', 'tsrqp'])
def test_ad_categorical_importance_does_not_depend_on_the_labels(names):  # issue #37
    # same data and model, only the labels change: level 1 is the only one that makes the observation (level 0) normal
    codes = np.random.default_rng(0).integers(0, 5, 500)
    df = pd.DataFrame({'a': np.linspace(-1, 1, 500), 'g': [names[i] for i in codes]})
    score = lambda m, X: np.where(X[:, 1] == names[0], 0.8, np.where(X[:, 1] == names[1], 0.2, 0.7))
    acme = ACME(NoPredict(), 'y', features=['a', 'g'], cat_features=['g'], task='ad', K=10, score_function=score).explain(df)
    acme.explain_local(pd.Series({'a': 0.0, 'g': names[0]}))
    imp = acme.feature_importance(local=True).loc['g']
    assert imp['change'] == 1 and imp['distance_to_change'] == 1
    assert np.isclose(imp['importance'], 0.3 * 0.6 + 0.2 * 1 + 0.3 * 1)  # delta, ratio, change; nothing from the distance
