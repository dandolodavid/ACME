import warnings
import pandas as pd
import numpy as np
from ACME.ACME_plot import ACME_summary_plot, feature_exploration_plot
from ACME.utils import is_anomaly
TOL = 1e-6

def build_anomaly_detection_feature_exploration_table(local_table, feature):
    '''
    Params:
    ---------
    - local_table : pd.DataFrame
        local table generate from computeACME
    - feature: str
        name of the feature to explore

    Returns:
    --------
    - feature_table : pd.DataFrame
    '''
    # calculate the effect 
    feature_table = local_table.loc[feature].copy()
    feature_table['direction'] = 'normal'
    feature_table.loc[is_anomaly(feature_table['predict']),'direction'] = 'anomalies'
    feature_table['effect'] = feature_table['predict'] - feature_table['baseline_prediction']

    return feature_table

def computeAnomalyDetectionImportance(local_table, weights={}):
    '''
    Compute the anomaly detection importance.

    Params:
    -------
    - local_table: pd.DataFrame
        local table generate from computeACME
    - weights : dict 
        Dictionary with the importance fo each element. Sum must be 1
        * ratio : float
            importance of local score position 
        * distance : float
            importance of interquanitle distance necessary to change 
        * change : float
            importance of the possibility to change prediction
        * delta : float
            importance of the score delta

    Returns:
    -------
    - importance_df: pd.DataFrame
    '''

    importance = {}

    expected_keys = {'ratio','distance','change','delta'}
    if weights and set(weights.keys()) != expected_keys:
        raise ValueError('weights must contain exactly the keys ' + str(sorted(expected_keys)) + ', got ' + str(sorted(weights.keys())))

    if weights:
        if not abs(sum(list(weights.values()))-1) < TOL:
            raise AttributeError('weights value must sum to 1')
    else:
        warnings.warn('Using default weights for anomaly detection feature importance: pass weights={...} to choose them', stacklevel=3)
        weights = {'ratio':0.2,
            'distance':0.2,
            'change':0.3,
            'delta':0.3}
    
    # for each specific feaure
    for feature in local_table.index.unique():
        
        importance[feature] = {}

        tmp = local_table.loc[feature].copy()

        # search when the sign changes
        tmp['state_pred_change'] = (is_anomaly(tmp['baseline_prediction']) != is_anomaly(tmp['predict'])).astype(int)

        tmp = tmp.reset_index(drop=True)
        # calculate quantile distance
        tmp['quantile_distance'] = np.abs(tmp['quantile']-tmp['baseline_quantile'])
        # the levels of a categorical feature have no order: any other level is at distance 1, as it always was with two levels
        if tmp['type_feature'].iloc[0] == 'categorical':
            tmp['quantile_distance'] = (tmp['quantile_distance'] > 0).astype(float)

        # local actual score
        local_score = tmp['baseline_prediction'].values[0]

        # min and max score possible altering the current feature values
        min_score = min(tmp['predict'].min(),local_score)
        max_score = max(tmp['predict'].max(),local_score)

        #delta of the score
        delta = np.abs( max_score - min_score )

        #ratio 
        ratio = (local_score - min_score)/(delta+1e-8)
        
        # change
        if is_anomaly(min_score) != is_anomaly(max_score):
            change=1
        else:
            change=0
        
        # number of quantile required to change the state 
        if change == 1:
            distance = tmp.loc[tmp['state_pred_change']==1,'quantile_distance'].min() 
        else:
            distance = 1

        importance[feature]['ratio'] = ratio
        importance[feature]['delta'] = delta
        importance[feature]['change'] = change
        importance[feature]['distance_to_change'] = distance
        importance[feature]['max_score'] = max_score
        importance[feature]['min_score'] = min_score
        importance[feature]['local_score'] = local_score
    
    importance_df = pd.DataFrame.from_dict(importance, orient='index').astype(float)

    # weighted linear combination of each store
    importance_df['importance'] = importance_df['delta'] * weights['delta'] + importance_df['ratio'] * weights['ratio'] + importance_df['change'] * weights['change'] + (1-importance_df['distance_to_change']) * weights['distance']
    # sorting
    importance_df = importance_df.sort_values('importance',ascending=False)

    return importance_df
    


