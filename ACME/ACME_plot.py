import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from ACME.visual_utils import colors as PALETTE
from ACME.utils import is_anomaly

TEMPLATE = 'plotly_white'

def _plot_height(n_features):
    '''One row per feature: the plot grows with the number of features instead of squeezing the points.'''
    return max(450, 140 + 34 * n_features)

def ACME_barplot_multicalss(importance_table, label_class):

    # generate container
    plot_df = pd.DataFrame()
    i = 0
    for label in label_class:
        tmp = pd.DataFrame(importance_table.iloc[:,i])
        tmp.columns = ['importance']
        tmp['class'] = str(label)
        plot_df = pd.concat([plot_df,tmp],axis=0)
        i+=1
    
    fig = px.bar(plot_df.iloc[::-1].reset_index().rename(columns={'index':'feature'}), 
                x='importance',y='feature', 
                color='class', 
                orientation='h', 
                hover_name="class",
                title='Overall Classification Importance',
                template=TEMPLATE, color_discrete_sequence=PALETTE)
    fig.update_layout(height=_plot_height(len(importance_table)), title={ 'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'})

    fig.update_traces(hovertemplate = 'Feature:<b>%{y}</b><br><br>Importance: %{x:.6~g}<br>Class: %{hovertext}')

    return fig

def ACME_summary_plot(plot_df, meta):
    '''
    Function generating the plot

    Params:
    -------
    - plot_df : pd.DataFrame
        plot dataframe
    - meta : dict
        metadata with information required for the plot 
        * x : 
        * local : bool
            if local or global
        * task : str
            ACME task
        * baseline : 
        * y_bottom : str
            last feature's name of the plot
        * y_top : sr
            first feature's name of the plot

    Returns:
    -------
    '''
    color_scale =  ['midnightblue','lightskyblue','limegreen']
    label_x = 'Predict' if meta['local'] else 'Standardized effect'
    title = 'Local AcME: observation ID ' + str(meta['index']) + '. Predicted: ' + f"{meta['x']:.6g}" if meta['local'] else 'AcME Global Importance'

    # set the bottom and the top of the plot
    y_bottom = meta['y_bottom']
    y_top = meta['y_top']

    # set title
    if meta['local']:
        if 'label_class' in meta.keys():
            title = title + ' ( label_class : ' + str(meta['label_class']) + ' )'
    else:
        if meta['task'] in ['r','reg','regression']:
            title = title + ' : regression ' 
        elif meta['task'] in ['ad','anomaly detection']:
            title = title + ' : anomaly detection '
        else:
            title = title + ' : classification. Label_class : ' + str(meta['label_class'])       

    #set the color for the local score line
    if meta['local'] and (meta['task'] in ['ad','anomaly detection']):
        color_local = 'red' if is_anomaly(meta['x']) else 'blue'
    else:
        color_local = 'black'
    
    # one row per feature (bottom -> top). Points of the same feature are shifted by a small deterministic offset on
    # the y axis so that they do not hide each other; the observation's own point (baseline quantile) stays on the row
    ordered = list(dict.fromkeys(plot_df['feature']))
    n_rows = len(ordered)
    plot_df = plot_df.copy()
    offset = (plot_df.groupby('feature').cumcount() % 3 - 1) * 0.12
    offset[plot_df['quantile'] == plot_df['baseline_quantile']] = 0
    # only shown in the hover, where categories may be strings: format the numbers here
    plot_df['original'] = [f'{v:.6g}' if isinstance(v, float) else v for v in plot_df['original']]
    plot_df['row'] = plot_df['feature'].map({f: i for i, f in enumerate(ordered)}) + offset

    # the anomaly detection plot must also show the 0.5 threshold, with some room for the labels above the rows
    is_ad_local = meta['task'] in ['ad','anomaly detection'] and meta['local']
    y_range = [-0.6, n_rows - 0.4 + (0.7 if is_ad_local else 0)]

    # draw plot
    fig = px.scatter(plot_df, 
                        x = 'predict' if meta['local'] else 'effect', 
                        y = 'row', 
                        color = 'quantile', size = 'size' if meta['local'] else None, 
                        hover_data = {'original': True, 'feature': True, 'row': False},
                        color_continuous_scale = color_scale,
                        labels = {'effect':label_x.lower()}, title = title, template = TEMPLATE)
    fig.update_traces(marker = dict(opacity = 0.8, line = dict(width = 0.5, color = 'white')))
    if not meta['local']:
        fig.update_traces(marker_size = 10)
    fig.update_yaxes(tickmode = 'array', tickvals = list(range(n_rows)), ticktext = ordered, range = y_range, title_text = 'feature')

    # add local score line
    shapes = [dict( 
                    type = 'line', 
                    x0 = meta['x'], y0 = y_range[0], 
                    x1 = meta['x'], y1 = y_range[1], 
                    line = dict(color = color_local, 
                                width = 2,
                                dash = 'dash')
                    )]
    # if anomaly detection add a line that marks the thresholds for state changing
    if is_ad_local:
        shapes = shapes + [dict( 
                                    type='line', 
                                    x0 = 0.5, y0 = y_range[0], 
                                    x1 = 0.5, y1 = y_range[1], 
                                    line = dict(color = 'black', 
                                                width = 2,
                                                dash = 'solid')
                                    )]
        # make sure the threshold is inside the plot and label both lines (on opposite sides, they can be close)
        xs = list(plot_df['predict']) + [0.5, meta['x']]
        pad = 0.08 * (max(xs) - min(xs))
        fig.update_xaxes(range = [min(xs) - pad, max(xs) + pad])
        obs_on_the_right = meta['x'] >= 0.5
        label_y = y_range[1] - 0.25
        # the threshold label goes towards the observation (inside the plot), the score label on its far side
        fig.add_annotation(x = 0.5, y = label_y, text = 'threshold 0.5', showarrow = False,
                           xanchor = 'left' if obs_on_the_right else 'right', xshift = 4 if obs_on_the_right else -4)
        fig.add_annotation(x = meta['x'], y = label_y, text = 'score ' + str(round(meta['x'], 3)), showarrow = False, font = dict(color = color_local),
                           xanchor = 'left' if obs_on_the_right else 'right', xshift = 4 if obs_on_the_right else -4)

    fig.update_layout(shapes=shapes, height = _plot_height(n_rows))
    
    # set hover template
    fig.update_traces(hovertemplate = 'Feature: <b>%{customdata[1]}</b><br><br>' +  label_x + ': %{x:.6~g}<br>Original value: %{customdata[0]}<br>Quantile: %{marker.color:.6~g}')

    return fig.update_layout( title={ 'y':0.95, 'x':0.5, 'xanchor': 'center', 'yanchor': 'top'} )

def feature_exploration_plot(table, feature, task):
    '''
    Generate the anomaly detection explain plot

    Params:
    ------
    - table : pd.DataFrame
        ° regression and classification : summary/local table 
        ° anomaly detection : importance table generated from the "build_anomaly_detection_feature_exploration_table" function for task 
    - feature : str
        name of the feature
    - task : str
        acme task

    Returns:
    -------
    - fig : plotly.figure
    '''

    # generate figure
    fig = go.Figure()
    # score and values of the baseline prediction (if local the baseline is the local observation)
    actual_score = table['baseline_prediction'].values[0]
    actual_values = table.loc[table['quantile'] == table['baseline_quantile'].values[0], 'original'].values[0]

    # set colors based on task
    if task in ['ad','anomaly detection']:
        color = 'red' if is_anomaly(actual_score) else 'blue'
    else: 
        color = 'black'

    # set the dictionary with the names to use in the plot
    plot_meta = {}
    if task in ['ad','anomaly detection']:
        plot_meta['lower_trace'] = {'name' : 'normal', 'value':'normal'}
        plot_meta['upper_trace'] = {'name' : 'anomalies', 'value':'anomalies'}
    else:
        plot_meta['lower_trace'] = {'name' : 'lower', 'value':'lower'}
        plot_meta['upper_trace'] = {'name' : 'upper', 'value':'upper'}

    # add effects that pushes the score to anomaly state
    fig.add_bar(x = table.loc[table['direction'] ==  plot_meta['upper_trace']['value'],'effect'], 
                y = table.loc[table['direction'] ==  plot_meta['upper_trace']['value'],'original'].values, 
                base = table['baseline_prediction'].values[0], 
                marker = dict(color = 'red'), 
                hovertemplate = 'Prediction: %{x}<br>Feature value: %{y}',
                name =  plot_meta['upper_trace']['name'], orientation='h',
                width=0.008)

    # add effects that pushes the score to normal state
    fig.add_bar(x = table.loc[table['direction'] == plot_meta['lower_trace']['value'],'effect'], 
                y = table.loc[table['direction'] == plot_meta['lower_trace']['value'],'original'].values, 
                base = table['baseline_prediction'].values[0],
                marker = dict(color = 'blue'),
                hovertemplate = 'Prediction: %{x}<br>Feature value: %{y}',
                name =  plot_meta['lower_trace']['name'], orientation='h', 
                width=0.008)

    # vertical extent of the reference lines: data range plus a 5% margin (multiplying would shrink it for negative values)
    y_min, y_max = table['original'].min(), table['original'].max()
    if pd.api.types.is_numeric_dtype(table['original']):
        y_pad = 0.05 * (y_max - y_min)
        y_line = [y_min - y_pad, y_max + y_pad]
    else:  # string categories: nothing to pad
        y_line = [y_min, y_max]

    # add a line that marks the actual state
    fig.add_scatter(y = y_line,
                    x = [ actual_score,actual_score ], 
                    mode ='lines', 
                    hovertemplate = 'Actual ' + ('score' if task in ['ad','anomaly detection'] else 'prediction'),
                    name = 'actual score', line = dict(color = color ,width=2,dash="dash") )

    # add a great point corrisponding to the the actual score
    fig.add_scatter( x = [actual_score],
                    y = [actual_values], mode='markers',
                    
                    hovertemplate = 'Actual feature value<br> '+ 'Prediction: %{x}<br>Value: %{y}',
                    marker = dict(size=20,color=color),  name = 'current value')
    
    # add a line that marks the thresholds for state changing
    if task in ['ad','anomaly detection']:
        fig.add_scatter( y = y_line,
                         x = [ 0.5,0.5 ], 
                         mode='lines',
                         
                         hovertemplate = 'Changepoint',
                         line=dict(color="black",width=2),  name = 'change point')

    fig.update_layout(  title='Feature ' + str(feature), 
                        yaxis_title = 'feature values', 
                        xaxis_title = 'score', 
                        autosize=True, template=TEMPLATE )
    
    return fig


