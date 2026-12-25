import pandas as pd
import numpy as np
from scipy import stats
from functools import partial


def _percentileofscore(dataframe, feature):
    # NaN is not a value of the distribution: scipy would return nan
    return partial( stats.percentileofscore, a = dataframe[feature].dropna() )

def get_exact_quantile(percentile_function, baseline_value):
    return percentile_function(score = baseline_value)/100

def _one_score_per_row(predictions):
    '''Flatten (n,1) predictions. More columns are refused: keeping one would silently ignore the others.'''
    predictions = np.asarray(predictions)
    if predictions.ndim == 2:
        if predictions.shape[1] != 1:
            raise ValueError('ACME needs one prediction per row, got ' + str(predictions.shape[1]) + ' columns: '
                             'use a score_function that returns the output to explain')
        return predictions[:, 0]
    return predictions

def model_input(X, cat_dtypes=None):
    '''
    What the model receives: a bare numpy array (default) or, when cat_dtypes is given, a DataFrame with
    the feature names as columns and the original dtype of the categorical features.
    '''
    if cat_dtypes is None:
        return X.values
    return X.infer_objects().astype(cat_dtypes.to_dict())

def _score_input(df):
    '''What score_function receives: a float array, or an object array when some category is not a number.'''
    try:
        return df.values.astype(np.float64)
    except ValueError:
        return df.values.astype(object)

def compute_predictions(model, Z, task, score_function, cat_dtypes=None):
    '''
    One prediction per row of Z; for classification (without a score_function) one column per class.
    '''
    if score_function:
        return _one_score_per_row(score_function(model, _score_input(Z)))
    if task in ['c','class','classification']:
        # asarray also covers models whose predict_proba returns a DataFrame
        return np.asarray(model.predict_proba(model_input(Z, cat_dtypes)))
    return _one_score_per_row(model.predict(model_input(Z, cat_dtypes)))

def _select_class(predictions, class_to_analyze):
    return predictions[:, class_to_analyze] if predictions.ndim == 2 else predictions

def perturbed_rows(baseline, grids):
    '''
    Everything the model has to predict: the baseline (row 0) followed, for each feature of `grids`
    ({feature: values}), by one copy of the baseline per value with that feature replaced.
    '''
    blocks = [baseline]
    for feature, values in grids.items():
        block = baseline.loc[baseline.index.repeat(len(values))].reset_index(drop=True)
        block[feature] = values
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)

def build_feature_exploration_table(table, feature):
    '''
    Params:
    ---------
    - table : pd.DataFrame
        table generate from computeACME
    - feature: str
        name of the feature to explore

    Returns:
    --------
    - feature_table : pd.DataFrame
    '''
    # calculate the effect 
    feature_table = table.loc[feature].copy()
    
    feature_table['direction'] = 'lower'
    feature_table.loc[feature_table['predict'] >= feature_table['baseline_prediction'],'direction'] = 'upper'

    feature_table['effect'] = np.abs(feature_table['baseline_prediction'] - feature_table['predict']) 
    feature_table['effect'] = feature_table['effect']*feature_table['direction'].map({'lower':-1,'upper':1})

    return feature_table

def quantile_grid(dataframe, feature, K, robust = False):
    '''
    K quantiles of the empirical distribution of a numeric feature, the one of its mean (the baseline) included.

    Params:
    ------
    - dataframe : pd.DataFrame
        input dataframe
    - feature : str
        name of the feature
    - K : int
        number of quantile to use
    - robust : bool
        if True then use only quantile from 0.05 to 0.95, if false use quantile from 0 to 1

    Returns:
    -------
    - values, quantile levels, percentile function of the feature
    '''
    x_j = dataframe[feature].dropna().values

    if robust:
        min_q = 0.05
        max_q = 0.95
    else:
        min_q = 0
        max_q = 1
    
    if K > 2:
        quantile = np.linspace(min_q,max_q,K-1)
    if K == 2:
        quantile = [ min_q, max_q ]
    
    percentile_function = _percentileofscore(dataframe,feature)
    baseline_exact_quantile = get_exact_quantile(percentile_function=percentile_function, baseline_value=dataframe[feature].mean())
    quantile = np.sort(list(quantile) + [baseline_exact_quantile])

    return np.quantile(x_j,quantile), quantile, percentile_function

def level_grid(dataframe, feature):
    '''
    Levels of a categorical feature, and their position in [0,1].
    '''
    # NaN is not a level (np.unique would turn it into the string 'nan')
    levels = np.unique(dataframe[feature].dropna().to_list())
    return levels, np.linspace(0,1,len(levels))

def nearest_quantile(dataframe, local_value, cat_features):
    '''
    Find the local values nearest quantile in the importance table.

    Params:
    ------
    - dataframe : pd.DataFrame
        input dataframe
    - local_value : int,str
        local value
    - cat_features : bool
        True if the feature is a categorical features
    
    Returns:
    -------
    - quantile values : float
    '''
    original_list = dataframe['original'].unique()
    if cat_features:
        quantile = dataframe.loc[ dataframe['original'] == local_value,  'quantile']
        if len(quantile) == 0:
            raise ValueError('categorical value ' + str(local_value) + ' was not seen in the data passed to explain()')
    else:
        quantile = dataframe.loc[ dataframe['original'] == original_list[np.argmin(np.abs(original_list - local_value))],  'quantile']
    
    return quantile.values[0]

def computeACME(model, features, numeric_df, cat_df, task, K, robust = False, classes = (None,), score_function = None, cat_dtypes = None ):
    '''
    Params:
    -------
    - model: object
        the object of the model
    - features: [str] 
        list of the features name in SAME ORDER as the the model input
    - numeric_df: pd.DataFrame
        splitted dataframe with only numerical (numeric) features
    - cat_df: pd.DataFrame
        splitted dataframe with only numerical (numeric) features
    - task: str
        type of model task {'regression','reg','r', 'c','class','classification', 'ad','anomaly detection'}
    - K: int
        number of quantiles to use
    - robust : bool (default False)
        if uses the range [0.05, 0.95] for the quantiles instead fo [0,1]
    - classes: [int]
        positions in model.classes_ of the classes to analyze in case of classification
    - score_function: fun(model, x)
        a function that has in input the model and the input data to realize the prediction. It must return a numeric score
    - cat_dtypes: pd.Series (default None)
        dtype of each categorical feature. If given the model receives a DataFrame instead of a numpy array

    Returns:
    -------
    - results : [(table, importance_table, baseline_pred)], one for each class
        * table : pd.DataFrame
            table with computation done on each feature
        * importance_table : pd.DataFrame
            table with importance score
        * baseline_pred : float
            predictions on the baseline
    - baseline : pd.DataFrame
        baseline feature values
    - percentile_functions : dict
        percentile function of each numeric feature
    '''    

    numeric_features = numeric_df.columns.to_list() if numeric_df is not None else []
    cat_features = cat_df.columns.to_list() if cat_df is not None else []

    for df in (numeric_df, cat_df):
        if df is not None and df.isna().all().any():
            raise ValueError('features with only missing values: ' + str(df.columns[df.isna().all()].tolist()))

    ## baseline: mean of the numeric features, mode of the categorical ones
    ## (mode() returns one row per tied mode: keep only the first)
    numeric_baseline = pd.DataFrame(numeric_df.mean()).T if numeric_features else pd.DataFrame()
    cat_baseline = cat_df.mode().iloc[[0]] if cat_features else pd.DataFrame()
    baseline = pd.concat([numeric_baseline, cat_baseline],axis=1)[features]

    ## grid of every feature: the quantiles of the numeric ones, the levels of the categorical ones
    grids = {}
    percentile_functions = {}
    meta = []
    for feature in features:
        is_cat = feature in cat_features
        if is_cat:
            grids[feature], quantile = level_grid(cat_df, feature)
        else:
            grids[feature], quantile, percentile_functions[feature] = quantile_grid(numeric_df, feature, K, robust = robust)
        feature_meta = pd.DataFrame({'original': grids[feature], 'quantile': quantile}, index = np.repeat(feature, len(quantile)))
        feature_meta['type_feature'] = 'categorical' if is_cat else 'numeric'
        feature_meta['baseline_quantile'] = nearest_quantile(feature_meta, baseline[feature].values[0], is_cat)
        meta.append(feature_meta)
    meta = pd.concat(meta).rename_axis('feature')
    meta['size'] = 0.05

    ## a single call to the model, whatever the number of features and classes
    all_predictions = compute_predictions(model=model, Z=perturbed_rows(baseline, grids), task=task, score_function=score_function, cat_dtypes=cat_dtypes)

    results = []
    for class_to_analyze in classes:
        predictions = _select_class(all_predictions, class_to_analyze)
        baseline_pred, predictions = predictions[0], predictions[1:]

        # paper Eq. 2: effect relative to the baseline prediction (not to the grid mean)
        effects = []
        start = 0
        for feature in features:
            feature_predictions = predictions[start:start + len(grids[feature])]
            start += len(grids[feature])
            effect = feature_predictions - baseline_pred
            std = np.std(effect)
            # a feature that never moves the prediction has no spread to standardize by: its effect is 0
            effects.append( effect / std * np.ptp(feature_predictions) if std > 0 else np.zeros(len(effect)) )

        table = meta.copy()
        table.insert(0, 'effect', np.concatenate(effects))
        table.insert(1, 'predict', predictions)
        table.insert(2, 'baseline_prediction', baseline_pred)
        if task in ['c','class','classification']:
            table.insert(5, 'class', class_to_analyze)

        # calculate importance and merge with the table
        importance_table = table[['effect']].abs().reset_index().groupby('feature')[['effect']].mean().sort_values('effect',ascending=False).rename(columns={'effect':'importance'})
        table = table.merge(importance_table, how = 'left', right_index=True, left_index=True)
        results.append((table, importance_table, baseline_pred))

    #### TBD : at the moment, importance given in local interpretability and saved in local table is not the same obtained by global interpretability
    return results, baseline, percentile_functions

def predictACME(model, series, features, percentile_functions, meta_table, task, score_function, class_to_analyze, cat_dtypes=None):
    '''
    '''

    # cat and num features
    cat_features = meta_table.loc[meta_table['type_feature']=='categorical'].index.unique().tolist()
    num_features = meta_table.loc[meta_table['type_feature']=='numeric'].index.unique().tolist()

    baseline = pd.DataFrame(series[features]).T
    
    # take the necessary info from the table
    # the quantile grid depends only on the data: a multiclass meta table repeats it once per class
    grid = meta_table[['original','quantile','type_feature']]
    predict_meta_table = grid[~grid.reset_index().duplicated().values].copy()
    
    # for each feature we are:
    # 1) compute the quantile associated to the local feature value
    # 2) generate the perturbated observations using the quantile learned in the fit procedure
    # 3) generating metadata
    # Then we are calculating the associated predictions and save the output in the format required for the plot

    grids = {}
    meta = {'feature': [], 'quantile': [], 'original': [], 'type_feature': []}

    for feature in features:
        feature_table = predict_meta_table.loc[[feature]]
        originals = feature_table['original'].tolist()
        quantiles = feature_table['quantile'].tolist()
        if feature in num_features:
            # the unperturbated observation is the first row of the feature
            originals = [baseline[feature].values[0]] + originals
            quantiles = [get_exact_quantile(percentile_functions[feature], baseline[feature])[0]] + quantiles

        grids[feature] = originals
        meta['feature'] += [feature] * len(originals)
        meta['quantile'] += quantiles
        meta['original'] += originals
        meta['type_feature'] += [feature_table['type_feature'].iloc[0]] * len(originals)

    table = pd.DataFrame(meta)
    predictions = compute_predictions(model=model, Z=perturbed_rows(baseline, grids), task=task, score_function=score_function, cat_dtypes=cat_dtypes)
    predictions = _select_class(predictions, class_to_analyze)
    baseline_pred, predictions = predictions[0], predictions[1:]
    
    table['predict'] = predictions
    table['baseline_prediction'] = baseline_pred
    table['effect'] = table['predict'] - table['baseline_prediction']
    table['baseline_quantile'] = None
    table['class'] = class_to_analyze
    table['size'] = 0.05

    for feature in features:
        features_df = table.loc[table['feature']==feature]
        near_quantile = nearest_quantile(features_df, baseline[feature].values[0], feature in cat_features)
        table.loc[table['feature']==feature,'baseline_quantile'] = near_quantile
        table.loc[np.logical_and(table['quantile'] == near_quantile,
                                table['feature']==feature),'size'] = 0.3

    table = table.set_index('feature')
    # calculate importance and merge with the table
    importance_table = table[['effect']].abs().reset_index().groupby('feature')[['effect']].mean().sort_values('effect',ascending=False).rename(columns={'effect':'importance'})
    table = table.merge(importance_table, how = 'left', right_index=True, left_index=True)

    return table, importance_table, baseline_pred, baseline