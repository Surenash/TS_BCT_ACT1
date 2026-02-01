"""
Utility functions for BCT Time Series Analysis
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 7)


def calculate_metrics(y_true, y_pred, model_name="Model"):
    """
    Calculate performance metrics for time series predictions
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'Model': model_name,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R²': r2
    }
    
    return metrics


def plot_time_series(data, title="Time Series Plot", ylabel="Value"):
    """
    Plot time series data with plotly
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data.values, 
                             mode='lines', name='Actual'))
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=ylabel,
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    return fig


def plot_predictions(train, test, predictions, model_name="Model", forecast=None):
    """
    Plot actual vs predicted values
    """
    fig = go.Figure()
    
    # Training data
    fig.add_trace(go.Scatter(x=train.index, y=train.values,
                             mode='lines', name='Training Data',
                             line=dict(color='blue')))
    
    # Test data
    fig.add_trace(go.Scatter(x=test.index, y=test.values,
                             mode='lines', name='Actual',
                             line=dict(color='green')))
    
    # Predictions
    fig.add_trace(go.Scatter(x=test.index, y=predictions,
                             mode='lines', name='Predicted',
                             line=dict(color='red', dash='dash')))
    
    # Forecast (if provided)
    if forecast is not None and len(forecast) > 0:
        # Create future dates
        last_date = test.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                     periods=len(forecast), freq='D')
        fig.add_trace(go.Scatter(x=future_dates, y=forecast,
                                 mode='lines+markers', name='Forecast',
                                 line=dict(color='orange', dash='dot')))
    
    fig.update_layout(
        title=f'{model_name} - Predictions vs Actual',
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    return fig


def plot_residuals(residuals, model_name="Model"):
    """
    Create comprehensive residual diagnostic plots
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Residuals Over Time', 'Residual Distribution',
                       'Q-Q Plot', 'ACF of Residuals'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # 1. Residuals over time
    fig.add_trace(
        go.Scatter(x=list(range(len(residuals))), y=residuals,
                   mode='lines', name='Residuals',
                   line=dict(color='blue')),
        row=1, col=1
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
    
    # 2. Histogram of residuals
    fig.add_trace(
        go.Histogram(x=residuals, name='Distribution',
                     marker=dict(color='lightblue')),
        row=1, col=2
    )
    
    # 3. Q-Q plot (simplified version)
    theoretical_quantiles = stats.probplot(residuals)[0][0]
    sample_quantiles = stats.probplot(residuals)[0][1]
    fig.add_trace(
        go.Scatter(x=theoretical_quantiles, y=sample_quantiles,
                   mode='markers', name='Q-Q',
                   marker=dict(color='green')),
        row=2, col=1
    )
    # Add reference line
    fig.add_trace(
        go.Scatter(x=theoretical_quantiles, y=theoretical_quantiles,
                   mode='lines', name='Reference',
                   line=dict(color='red', dash='dash')),
        row=2, col=1
    )
    
    # 4. ACF (simplified)
    from statsmodels.tsa.stattools import acf
    acf_values = acf(residuals, nlags=40)
    fig.add_trace(
        go.Bar(x=list(range(len(acf_values))), y=acf_values,
               name='ACF', marker=dict(color='purple')),
        row=2, col=2
    )
    
    fig.update_layout(
        title_text=f"{model_name} - Residual Diagnostics",
        showlegend=False,
        height=800,
        template='plotly_white'
    )
    
    return fig


def check_stationarity(data, window=12):
    """
    Check stationarity using rolling statistics and ADF test
    """
    from statsmodels.tsa.stattools import adfuller, kpss
    
    # Rolling statistics
    rolling_mean = data.rolling(window=window).mean()
    rolling_std = data.rolling(window=window).std()
    
    # ADF test
    adf_result = adfuller(data.dropna())
    
    # KPSS test
    kpss_result = kpss(data.dropna(), regression='ct')
    
    results = {
        'ADF Statistic': adf_result[0],
        'ADF p-value': adf_result[1],
        'ADF Critical Values': adf_result[4],
        'KPSS Statistic': kpss_result[0],
        'KPSS p-value': kpss_result[1],
        'KPSS Critical Values': kpss_result[3],
        'Is Stationary (ADF)': adf_result[1] < 0.05,
        'Is Stationary (KPSS)': kpss_result[1] > 0.05
    }
    
    return results, rolling_mean, rolling_std


def create_lagged_features(data, n_lags=5):
    """
    Create lagged features for ML models
    """
    df = pd.DataFrame(data)
    df.columns = ['value']
    
    # Create lagged features
    for i in range(1, n_lags + 1):
        df[f'lag_{i}'] = df['value'].shift(i)
    
    # Rolling statistics
    df['rolling_mean_7'] = df['value'].rolling(window=7).mean()
    df['rolling_std_7'] = df['value'].rolling(window=7).std()
    df['rolling_mean_30'] = df['value'].rolling(window=30).mean()
    df['rolling_std_30'] = df['value'].rolling(window=30).std()
    
    # Returns
    df['return_1'] = df['value'].pct_change(1)
    df['return_7'] = df['value'].pct_change(7)
    
    # Drop NaN values
    df = df.dropna()
    
    return df


def print_stationarity_report(results):
    """
    Print formatted stationarity test results
    """
    print("=" * 60)
    print("STATIONARITY TEST RESULTS")
    print("=" * 60)
    print(f"\nAugmented Dickey-Fuller Test:")
    print(f"  Statistic: {results['ADF Statistic']:.6f}")
    print(f"  p-value: {results['ADF p-value']:.6f}")
    print(f"  Critical Values:")
    for key, value in results['ADF Critical Values'].items():
        print(f"    {key}: {value:.4f}")
    print(f"  Is Stationary: {results['Is Stationary (ADF)']}")
    
    print(f"\nKPSS Test:")
    print(f"  Statistic: {results['KPSS Statistic']:.6f}")
    print(f"  p-value: {results['KPSS p-value']:.6f}")
    print(f"  Critical Values:")
    for key, value in results['KPSS Critical Values'].items():
        print(f"    {key}: {value:.4f}")
    print(f"  Is Stationary: {results['Is Stationary (KPSS)']}")
    print("=" * 60)


def save_figure(fig, filename, formats=['html', 'png']):
    """
    Save plotly figure in multiple formats
    """
    for fmt in formats:
        if fmt == 'html':
            fig.write_html(filename + '.html')
        elif fmt == 'png':
            try:
                fig.write_image(filename + '.png', width=1400, height=700)
            except Exception as e:
                print(f"Could not save PNG (kaleido may not be installed): {e}")
