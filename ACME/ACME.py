import warnings
import pandas as pd
import numpy as np
from ACME.utils import clean_list
from ACME.ACME_function import computeACME, build_feature_exploration_table, predictACME
from ACME.ACME_plot import ACME_summary_plot, feature_exploration_plot, ACME_barplot_multicalss, TEMPLATE, PALETTE, _plot_height
from ACME.ACME_anomaly_detection import build_anomaly_detection_feature_exploration_table, computeAnomalyDetectionImportance
import plotly.express as px
import plotly.graph_objects as go

def _class_index(class_map, label_class):
    '''Position of label_class in model.classes_, compared as strings so that 1 and '1' match.'''
    match = np.where(class_map.astype(str) == str(label_class))[0]
    if len(match) > 0:
        return match[0]
    raise ValueError('label_class ' + repr(label_class) + ' not found in the classes ' + str(class_map.tolist()))

REGRESSION_TASKS = ['r', 'reg', 'regression']
CLASSIFICATION_TASKS = ['c', 'class', 'classification']
AD_TASKS = ['ad', 'anomaly detection']

def _check_order(order):
    if order not in ('local', 'global'):
        raise ValueError("order must be 'local' or 'global', got " + repr(order))

def _check_ad_scores(predictions):
    # a warning and not an error: detectors rescaled on the training scores may slightly exceed the range on perturbed rows
    if not predictions.between(0, 1).all():
        warnings.warn('anomaly scores should be in [0, 1] with the threshold at 0.5, got values in [' + f'{predictions.min():.4g}, {predictions.max():.4g}'
                      + ']: check score_function, the importance may be meaningless', stacklevel=3)

class ACME():
    
    def __init__(self, model, target, features=[], cat_features=[], K=50, task='regression', score_function=None, input_as='array'):
        '''
        Initialization
        
        Params:
        ------
        - model: object
            the object of the model
        - target: str
            name of the target_feature
        - features: [str] 
            list of the features name in SAME ORDER as the the model input
        - cat_features: [str]
            categorical features name
        - K: int
            number of quantiles to use
        - task: str
            type of model task {'regression','reg','r', 'c','class','classification', 'ad','anomaly detection'}
        - score_function: fun(model, x)
            a function that has in input the model and the input data to realize the prediction. It must return a numeric score
        - input_as: str {'array','dataframe'}
            how the model is called. 'array' (default) passes a numpy array. 'dataframe' passes a pd.DataFrame with the
            feature names as columns and the original dtype of the categorical features: use it for models that select
            columns by name (e.g. sklearn Pipelines with ColumnTransformer) or that need typed categoricals (e.g. CatBoost
            with integer-coded cat_features). It does not apply to score_function, which always receives an array.

        '''
        if task not in REGRESSION_TASKS + CLASSIFICATION_TASKS + AD_TASKS:
            raise ValueError('task must be one of ' + str(REGRESSION_TASKS + CLASSIFICATION_TASKS + AD_TASKS) + ', got ' + repr(task))
        if not isinstance(K, (int, np.integer)) or K < 2:
            raise ValueError('K must be an integer >= 2, got ' + repr(K))
        if task in REGRESSION_TASKS and hasattr(model, 'classes_'):
            warnings.warn("the model looks like a classifier but task='" + task + "': use task='classification' to explain its probabilities")
        if task in AD_TASKS and score_function is None:
            raise ValueError("task='" + task + "' needs a score_function returning an anomaly score in [0, 1] (0 = normal, 1 = anomaly, threshold at 0.5)")
        if input_as not in ('array', 'dataframe'):
            raise ValueError("input_as must be 'array' or 'dataframe', got " + repr(input_as))

        # any sequence is accepted (e.g. df.columns), and the caller's list is never shared
        features, cat_features = list(features), list(cat_features)

        self._model = model
        self._target = target
        self._features = features
        self._numeric_features = list(np.setdiff1d(features, cat_features))
        self._cat_features = cat_features
        self._task = task
        self._global_explain = {}
        self._local_explain = {}
        self._K = K
        self._score_function = score_function
        self._input_as = input_as
        self._cat_dtypes = None
        self._class_to_analyze = None
        self._label_class = None
        self._sum_local_scores = pd.Series(0, index=self._features)

    def _explanation(self, local):
        '''The stored explanation, or a clear error if the method that computes it was not called yet.'''
        if not self._global_explain:
            raise RuntimeError('call explain() first, on the data used to train the model')
        if local and not self._local_explain:
            raise RuntimeError('call explain_local() first, on the observation to explain')
        return self._local_explain if local else self._global_explain

    def explain(self, dataframe, robust = False, label_class = None):    
        '''
        Fit the acme explainability.

        Params:
        -------
        - dataframe : pd.DataFrame
            input dataframe
        - robust : bool (default False)
            if True use only quantile from 0.05 and 0.95, if False use from 0 to 1
        - label_class : str,int (default None)
            if task is classification, specify the class of interest
        '''

        # if cat features and numeric features are not specified then all the columns of the dataset (not the target) are used as numeric feature
        if self._numeric_features == [] and self._cat_features == []:
            self._numeric_features = dataframe.drop(columns=self._target).columns.to_list()

        # create the dataframe of numeric feature
        if self._numeric_features == []:
            if self._cat_features == [] :
                self._numeric_features = dataframe.drop(columns= [self._target]).columns.to_list()
            else:
                # numeric features = all candidate features that are not categorical
                candidates = self._features if self._features else dataframe.drop(columns=[self._target]).columns.to_list()
                self._numeric_features = [f for f in candidates if f not in self._cat_features]
        self._numeric_df = dataframe[ self._numeric_features ].copy()
        # booleans have no mean/quantiles: use them as 0/1
        bool_features = self._numeric_df.select_dtypes(['bool', 'boolean']).columns
        self._numeric_df = self._numeric_df.astype({f: float for f in bool_features})
        
        # create the dataframe for cat feature
        self._cat_df = None
        if not self._cat_features == []:
           self._cat_df = dataframe[ self._cat_features ].copy()

        # the model input order is the user's `features` list; fall back to the dataframe order only when it was not given
        if not self._features:
            self._features = clean_list( dataframe.columns.to_list(), self._numeric_features + self._cat_features)
        missing = set(self._features) - set(dataframe.columns)
        if missing:
            raise ValueError('features not found in dataframe: ' + str(sorted(missing)))

        # dtype of the categorical features, only needed when the model is called with a DataFrame
        if self._input_as == 'dataframe':
            self._cat_dtypes = dataframe[self._cat_features].dtypes

        # if the label class is given, find the corrispective position in the model class map
        # else auto set as label class the first class
        # N.B. : label_class is the class name, class_to_analyze is the label_class corrispective number in the model class map
        if self._task  in ['c','class','classification']:
            class_map = np.array(self._model.classes_)
            if label_class is not None:
                class_to_analyze = _class_index(class_map, label_class)
                self._class_to_analyze = class_to_analyze
            if label_class is None:
                label_class = list(class_map)
            
            self._label_class = label_class

        # compute local acme for regression or classifiction  
        if self._task in ['r','reg','regression'] or self._task in ['ad','anomaly detection']: 
            results, baseline, perc_functions = computeACME( model = self._model, task = self._task, 
                                                             features = self._features, 
                                                             numeric_df = self._numeric_df, cat_df = self._cat_df,
                                                             score_function = self._score_function, cat_dtypes = self._cat_dtypes,
                                                             K = self._K, robust = robust )
            feature_table, importance_table, baseline_pred = results[0]
            if self._task in AD_TASKS:
                _check_ad_scores(feature_table['predict'])
        if self._task  in ['c','class','classification']:
            
            class_stack_importance = []
            class_stack_feature_table = []
            label_dict = {}

            if type(label_class) is list:
                label_list = range(0,len(label_class))
            else:
                label_list = [class_to_analyze]
            
            # explore every label
            
            results, baseline, perc_functions = computeACME( model = self._model, task = self._task,
                                                             features = self._features, classes = label_list,
                                                             numeric_df = self._numeric_df, cat_df = self._cat_df,
                                                             score_function = self._score_function, cat_dtypes = self._cat_dtypes,
                                                             K=self._K, robust = robust )
            for lab, (feature_table, importance_table, baseline_pred) in zip(label_list, results):
                label_dict[lab] = class_map[lab]
                
                # rename the columns in case of multilabel
                if len(label_list) > 1:
                    importance_table = importance_table.rename( columns = { 'importance' : 'importance_class_' + str(label_class[lab]) } )
                
                # save the results
                class_stack_importance.append(importance_table)
                class_stack_feature_table.append(feature_table)
            
            # one baseline prediction per class, as for the importance
            if len(label_list) > 1:
                baseline_pred = {class_map[lab]: result[2] for lab, result in zip(label_list, results)}

            # concat the results
            feature_table = pd.concat(class_stack_feature_table)
            feature_table['class'] = feature_table['class'].map(label_dict)

            class_stack_importance = pd.concat(class_stack_importance,axis=1)  
            #if multilabel sum the importance of each feature in each 
            if len(label_list) > 1:
                class_stack_importance['importance'] = class_stack_importance.sum(axis=1).values

            class_stack_importance = class_stack_importance.sort_values('importance', ascending = False)
            importance_table = class_stack_importance

        # create the outputs
        self._global_explain = {'meta':feature_table.copy(),
                                'feature_importance':importance_table.sort_values('importance', ascending = False).copy(),
                                'baseline_pred':baseline_pred,
                                'baseline':baseline,
                                }
        self._perc_functions = perc_functions
        # features are only known for sure now (they may not have been given at init)
        self.reset_local_sum_importance()

        return self

    def explain_local(self, series, label_class = None):
        '''
        Params:
        -------
        - series : pd.Series
            observation on which explain the prediction
        - label_class : str,int (default None)
            if task is classification, specify the class of interest

        Returns:
        --------
        - pd.DataFrame
        '''

        # if the label class is given, find the corrispective position in the model class map
        # else auto set as label class the first class
        # N.B. : label_class is the class name, class_to_analyze is the label_class corrispective number in the model class map

        self._explanation(local=False)

        missing = [f for f in self._features if pd.isna(series[f])]
        if missing:
            raise ValueError('the observation has missing values in ' + str(missing) + ': it has no quantile to explain')

        # same 0/1 as in explain()
        bool_features = [f for f in self._numeric_features if isinstance(series[f], (bool, np.bool_))]
        if bool_features:
            series = series.astype(object)
            series[bool_features] = series[bool_features].astype(float)

        # local class state is kept in self._local_explain, so the global explanation is not altered
        class_to_analyze = self._class_to_analyze
        if self._task  in ['c','class','classification']:
            class_map = np.array(self._model.classes_)
            if label_class is not None:
                class_to_analyze = _class_index(class_map, label_class)
            else:
                class_to_analyze = 0
                label_class = class_map[class_to_analyze]
                print('WARNING: in local interpretation, the label_class must be specified and not None. To default it\'s setted to class:' + str(class_map[0]))

        local_table, local_importance_table, local_baseline_pred, local_baseline = predictACME(model=self._model,
                    series=series,
                    features=self._features,
                    meta_table=self._explanation(local=False)['meta'],
                    percentile_functions=self._perc_functions,
                    task=self._task,
                    score_function=self._score_function,
                    class_to_analyze=class_to_analyze,
                    cat_dtypes=self._cat_dtypes)
        if self._task in AD_TASKS:
            _check_ad_scores(local_table['predict'])
        
        if self._task in ['c','class','classification']:
            local_table['class'] = local_table['class'].map({class_to_analyze : class_map[class_to_analyze]})

        self._local_explain = {'meta':local_table.copy(),
                                'feature_importance':local_importance_table.sort_values('importance', ascending = False).copy(),
                                'baseline_pred':local_baseline_pred,
                                'baseline':local_baseline,
                                'label_class':label_class,
                                'local_name':series.name}  # save the index of the local observation, it's the name of the series (corrisponding to the dataframe index)

        return self

    def feature_importance(self, local=False, weights = {}, sum_local=False):
        '''
        Returns the feature importance calculated by AcME.
        In case of Anomaly Detection task, it provides ad hoc explanation for anomaly detection, studied for local interpretability.
        The score will show what features can altered the prediction from normal to anomalies and viceversa.

        Params:
        ------
        - local : bool  
            if true and task is AD, it return the local AD version of feature importance
        - weights : dict 
            Dictionary with the importance for each element. Sum must be 1
            * ratio : float
                importance of local score position
            * distance : float
                importance of inter-quantile distance necessary to change
            * change : float
                importance of the possibility to change prediction
            * delta : float
                importance of the score delta
        - sum_local : bool
            if true and task is 'ad', the local importance score will be added to compute the global importance score

        Return : 
        -------
        - pd.DataFrame
        '''

        # if the task is anomaly detection and we have already fitted a local acme 
        # calculate the importance for the selected row anomaly detection task
        if self._task in ['ad','anomaly detection'] and local:

            local_table = self._explanation(local=True)['meta'].drop(columns='size').copy()
            importance_df = computeAnomalyDetectionImportance(local_table, weights = weights)   

            if sum_local:
                self._sum_local_scores = self._sum_local_scores.add(importance_df['importance'])
        
            return importance_df

        # if local and not anomaly detection then we return the local importance
        elif self._task not in ['ad','anomaly detection'] and local:
            return self._explanation(local=True)['feature_importance']

        # else simply return the importance calculated by acme for global explain
        else:
            return self._explanation(local=False)['feature_importance']
    
    def sum_local_scores(self, dataframe, weights = {}):
        '''
        Anomaly detection only: explain every row of the dataframe and add up the local importances,
        so that bar_plot() shows the importance aggregated over those observations.
        `weights` are the AD importance weights, see feature_importance.
        '''
        if self._task not in ['ad','anomaly detection']:
            raise ValueError("sum_local_scores is only available for the anomaly detection task")
        # iterrows and not loc: the index may have duplicates
        for _, row in dataframe[self._features].iterrows():
            self.explain_local(row).feature_importance(local=True, weights=weights, sum_local=True)
            
    
    def reset_local_sum_importance(self):
        '''
        Reset the local_score_sum.
        This could be helpfull when you have to analysie multiple cluster of anomalies.
        Instead of fitting multiple acme object you can analyze one lcuster, then reset the score and analyze another cluster
        '''
        self._sum_local_scores = pd.Series(0, index=self._features)

    def feature_exploration(self, feature, local=False, plot=False, label_class=None):
        '''
        Generate anomaly detection feature exploration table or a plot for local observation that, 
        choosen a specific feature, shows how the anomaly score can change beacuse of the feature.

        Params:
        -------
        - feature : str
            selected feature's name
        - plot : bool
            if true returns the plot, else returs the table
        - label_class : str,int (default None)
            classification only: class to explore. Required if explain() was run on several classes

        Returns:
        --------
        - feature_table : pd.DataFrame
        '''

        # extract the desired table
        if local:
            table = self._explanation(local=True)['meta']
        else:
            table = self._explanation(local=False)['meta']

        # every class has its own predictions and baseline: explore one at a time
        if self._task in CLASSIFICATION_TASKS:
            classes = np.array(table['class'].unique())
            if label_class is not None:
                table = table[table['class'] == classes[_class_index(classes, label_class)]]
            elif len(classes) > 1:
                raise ValueError('several classes were explained, choose one with label_class: ' + str(classes.tolist()))

        # build the correct feature exploration table
        if self._task in ['ad','anomaly detection']:
            feature_table = build_anomaly_detection_feature_exploration_table(table, feature)
        else:
            feature_table = build_feature_exploration_table(table, feature)
        
        # if plot return plot, else return the table
        if plot:
            fig = feature_exploration_plot(feature_table, feature, self._task)
            return fig
        else:
            return feature_table

    def summary_plot(self, local=False, weights = {}, n_features : int = None, order = 'local'):
        '''
        Generate the recap plot

        Params: 
        -------
        - local : bool
            if local or global plot 
        - weights : dict
            Dictionary with the importance for each element used in AD. Sum must be 1
                * ratio : float
                    importance of local score position
                * distance : float
                    importance of inter-quantile distance necessary to change
                * change : float
                    importance of the possibility to change prediction
                * delta : float
                    importance of the score delta
        - n_features : int 
            Plot only the most important n_features features in the plot
        - order : str {'local','global'} (default 'local')
            local plot only: sort the features by the local importance of the observation ('local') or by the global
            importance ('global'). With 'global' every local plot has the same feature order, so observations can be
            compared at a glance, and n_features keeps the globally most important features

        Returns:
        --------
        - plotly figure
        '''
        _check_order(order)

        # if desired explainability is global, task is classification and there are multi label: produce the bar plot
        if self._task in ['c','class','classification'] and type(self._label_class) is list and not local:
            fig = ACME_barplot_multicalss(self._explanation(local=False)['feature_importance'], self._label_class)

        # generate the quantile/feature/effect plot
        else:       
            meta = dict()
            meta['task'] = self._task
            meta['local'] = False

            if self._task  in ['c','class','classification']:
                meta['label_class'] = self._explanation(local=True)['label_class'] if local else self._label_class
                meta['local'] = False
                
            if local:
                table = self._explanation(local=True)['meta']
                meta['local'] = True
                meta['index'] = self._explanation(local=True)['local_name']
                meta['baseline'] = self._explanation(local=True)['baseline_pred']

                if self._task in ['ad','anomaly detection']:
                    local_table = self._explanation(local=True)['meta'].drop(columns='size').copy()
                    importance_df = computeAnomalyDetectionImportance(local_table, weights = weights)
                    table = table.drop(columns=['importance'])
                    table = table.merge(importance_df[['importance']],left_index=True,right_index=True)
                    
            else:
                table = self._explanation(local=False)['meta']
                meta['local'] = False

            # the features are sorted by the 'importance' column: use the global one if requested
            if local and order == 'global':
                table = table.copy()
                table['importance'] = table.index.map(self._explanation(local=False)['feature_importance']['importance'])

            # prepare for the plotting
            ordered_blocks = pd.DataFrame()
            
            table.index.name = 'feature'
            for _, group in table.groupby('feature'): 
                sorted_group = group.sort_values('quantile')
                ordered_blocks = pd.concat([ordered_blocks, sorted_group])
    
            plot_df = ordered_blocks.sort_values('importance', ascending=True).reset_index().rename(columns={'index':'feature'}).copy()
            
            # plot_df = table.sort_values(['importance','quantile']).reset_index().rename(columns={'index':'feature'}).copy()

            # if local set the refering x to the local values observation
            # for the global set to 0
            if local:
                meta['x'] = table['baseline_prediction'].values[0]
            else: 
                meta['x'] = 0

            # group feature by 'feature' and then take the last n_features group
            if n_features is not None:
                features_to_consider = plot_df['feature'].unique()[-n_features:]
                plot_df = plot_df[plot_df['feature'].isin(features_to_consider)]
                
            # set the top and the bottom of the y-axis (first and last feature)
            meta['y_bottom'] = plot_df['feature'].values[0]
            meta['y_top'] = plot_df['feature'].values[len(plot_df)-1]
            
            # generate the plot
            fig = ACME_summary_plot(plot_df, meta)
        
        return fig

    def bar_plot(self, local=False, n_features = None, weights = {}, order = 'local'):
        '''
        Feature importance plot.
        For the local plot of an anomaly detection task, `weights` are the AD importance weights (see feature_importance),
        so that the bars rank the features as summary_plot(local=True) does.
        With local=True and order='global' the bars keep the local values but are sorted by the global importance.
        '''
        _check_order(order)
        if self._task in ['r', 'reg', 'regression']:
            title = 'Barplot of feature importance: regression'
        elif self._task in ['ad','anomaly detection']:
            title = 'Barplot of feature importance: anomaly detection'
        else:
            title = 'Barplot of feature importance: classification'

        if local:
            table = self.feature_importance(local=True, weights=weights)
            title = 'Local importance observation ID: ' + str(self._explanation(local=True)['local_name']) + '.<br>'+title
        elif self._task in ['ad', 'anomaly detection']:
            if self._sum_local_scores.sum()>0:
                table = self._sum_local_scores.sort_values(ascending=False)
                table = pd.DataFrame(table).rename(columns={0:'importance'})
            else:
                print('Sum local scores is 0, default global importance is used')
                table = self._explanation(local=False)['feature_importance']
        else:
            table = self._explanation(local=False)['feature_importance']
        
        
        table = table.reset_index().rename(columns={'index':'feature'})
        key = table['feature'].map(self._explanation(local=False)['feature_importance']['importance']) if (local and order == 'global') else table['importance']
        table = table.iloc[np.argsort(key.values, kind='stable')]
        if n_features:
            table = table.tail(n_features)    
        
        fig = px.bar(table, 
                    x='importance',
                    y='feature', 
                    orientation='h', 
                    text='importance',
                    title = title,
                    template = TEMPLATE)

        fig.update_traces(marker_color = PALETTE[0], texttemplate = '%{x:.3g}', textposition = 'outside', cliponaxis = False,
                          hovertemplate = 'Feature:<b>%{y}</b><br>Importance:%{x:.6~g}')
        fig.update_layout(height = _plot_height(len(table)))
        return fig.update_layout( title={ 'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'} )
    
    def summary_table(self, local=False):
        '''
        Expose the global or local summary table
        '''
        if local:
            return self._explanation(local=True)['meta'].drop(columns='size')     
        else: 
            return self._explanation(local=False)['meta'].drop(columns='size')
            
    def baseline_values(self, local=False):
        '''
        Expose the baseline vector used for AcME
        '''
        if local:
            return self._explanation(local=True)['baseline']
        else:
            return self._explanation(local=False)['baseline']

    def metadata(self):

        return {'model':self._model,
        'target':self._target,
        'features':self._features,
        'numeric_features':self._numeric_features,
        'cat_features':self._cat_features,
        'task':self._task,
        'global_explain':self._global_explain,
        'local_explain':self._local_explain,
        'K':self._K,
        'score_function':self._score_function}