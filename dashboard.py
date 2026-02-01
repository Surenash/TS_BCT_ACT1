"""
Interactive Streamlit Dashboard for BCT Time Series Analysis
Run with: streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="BCT Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .best-model {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">BCT Time Series Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["Overview", "Data Exploration", "Model Comparison", 
     "Best Model", "Forecasts", "Residual Analysis"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    "This dashboard presents a comprehensive time series analysis of BCT (Bitcoin) prices "
    "using multiple modeling approaches including Statistical, Machine Learning, and Deep Learning methods."
)

# Load data
@st.cache_data
def load_data():
    """Load all data and results"""
    try:
        # Load price data
        btc_data = pd.read_csv('data/btc_data.csv', index_col=0, parse_dates=True)
        train_data = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
        test_data = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
        
        # Load model results
        results = {}
        model_files = {
            'ARIMA': 'models/arima_results.pkl',
            'SARIMA': 'models/sarima_results.pkl',
            'Exponential_Smoothing': 'models/exponential_smoothing_results.pkl',
            'ARCH_GARCH': 'models/arch_garch_results.pkl',
            'ML': 'models/ml_results.pkl',
            'DL': 'models/dl_results.pkl'
        }
        
        for category, filepath in model_files.items():
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    results[category] = pickle.load(f)
        
        # Load comparison
        if os.path.exists('outputs/model_comparison.csv'):
            comparison_df = pd.read_csv('outputs/model_comparison.csv')
        else:
            comparison_df = None
        
        # Load best model
        if os.path.exists('outputs/best_model.pkl'):
            with open('outputs/best_model.pkl', 'rb') as f:
                best_model = pickle.load(f)
        else:
            best_model = None
        
        return btc_data, train_data, test_data, results, comparison_df, best_model
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Please run the models first using: python run_all_models.py")
        return None, None, None, {}, None, None

# Load all data
btc_data, train_data, test_data, results, comparison_df, best_model = load_data()

# Check if data is loaded
if btc_data is None:
    st.stop()

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================
if page == "Overview":
    st.header("Analysis Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Data Points", len(btc_data))
    
    with col2:
        st.metric("Training Points", len(train_data))
    
    with col3:
        st.metric("Testing Points", len(test_data))
    
    with col4:
        if comparison_df is not None:
            st.metric("Models Fitted", len(comparison_df))
        else:
            st.metric("Models Fitted", 0)
    
    st.markdown("---")
    
    # Best Model Highlight
    if best_model is not None:
        st.markdown('<div class="best-model">Best Model: ' + best_model['name'] + '</div>', 
                   unsafe_allow_html=True)
        st.markdown("")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("RMSE", f"{best_model['metrics']['RMSE']:.2f}")
        with col2:
            st.metric("MAE", f"{best_model['metrics']['MAE']:.2f}")
        with col3:
            st.metric("MAPE", f"{best_model['metrics']['MAPE']:.2f}%")
        with col4:
            st.metric("R²", f"{best_model['metrics']['R²']:.4f}")
    
    st.markdown("---")
    
    # Models Overview
    st.subheader("Models Tested")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### Statistical Models")
        st.markdown("- ARIMA")
        st.markdown("- SARIMA")
        st.markdown("- Holt's Linear Trend")
        st.markdown("- Holt's Damped Trend")
        st.markdown("- Winter's Additive")
        st.markdown("- Winter's Multiplicative")
    
    with col2:
        st.markdown("#### ML/DL Models")
        st.markdown("- Random Forest")
        st.markdown("- XGBoost")
        st.markdown("- LSTM")
        st.markdown("- GRU")
        st.markdown("- Bidirectional LSTM")
    
    with col3:
        st.markdown("#### Volatility Models")
        st.markdown("- ARCH")
        st.markdown("- GARCH")
        st.markdown("- EGARCH")
    
    # Data Summary
    st.markdown("---")
    st.subheader("Data Summary")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Price Statistics**")
        st.dataframe(btc_data.describe())
    
    with col2:
        st.write("**Date Range**")
        st.write(f"Start Date: {btc_data.index[0].date()}")
        st.write(f"End Date: {btc_data.index[-1].date()}")
        st.write(f"Duration: {(btc_data.index[-1] - btc_data.index[0]).days} days")

# ============================================================================
# PAGE: DATA EXPLORATION
# ============================================================================
elif page == "Data Exploration":
    st.header("Data Exploration")
    
    # Time series plot
    st.subheader("BTC Price Over Time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=btc_data.index, y=btc_data.values.flatten(),
                             mode='lines', name='BTC Price', line=dict(color='#1f77b4')))
    
    # Add train/test split line using shapes instead of vline
    split_date = train_data.index[-1]
    fig.add_shape(
        type="line",
        x0=split_date, y0=0, x1=split_date, y1=1,
        yref="paper",
        line=dict(color="red", width=2, dash="dash")
    )
    fig.add_annotation(
        x=split_date, y=1, yref="paper",
        text="Train/Test Split", showarrow=False,
        yshift=10, font=dict(color="red")
    )
    
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        hovermode='x unified',
        height=500,
        template='plotly_white'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Returns analysis
    st.subheader("Daily Returns Analysis")
    returns = btc_data.pct_change().dropna() * 100
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Returns time series
        fig_returns = go.Figure()
        fig_returns.add_trace(go.Scatter(x=returns.index, y=returns.values.flatten(),
                                        mode='lines', name='Returns', 
                                        line=dict(color='green')))
        fig_returns.update_layout(
            title="Daily Returns (%)",
            xaxis_title="Date",
            yaxis_title="Returns (%)",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig_returns, use_container_width=True)
    
    with col2:
        # Returns distribution
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(x=returns.values.flatten(), nbinsx=50,
                                        marker_color='skyblue', name='Returns'))
        fig_hist.update_layout(
            title="Distribution of Returns",
            xaxis_title="Returns (%)",
            yaxis_title="Frequency",
            height=400,
            template='plotly_white'
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    # Statistics
    st.subheader("Statistical Summary")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Mean Return", f"{returns.mean().values[0]:.4f}%")
    with col2:
        st.metric("Std Dev", f"{returns.std().values[0]:.4f}%")
    with col3:
        st.metric("Skewness", f"{returns.skew().values[0]:.4f}")
    with col4:
        st.metric("Kurtosis", f"{returns.kurtosis().values[0]:.4f}")

# ============================================================================
# PAGE: MODEL COMPARISON
# ============================================================================
elif page == "Model Comparison":
    st.header("Model Comparison")
    
    if comparison_df is not None:
        # Comparison table
        st.subheader("Performance Metrics Table")
        
        # Style the dataframe
        styled_df = comparison_df.style.background_gradient(
            subset=['RMSE', 'MAE', 'MAPE'], cmap='RdYlGn_r'
        ).background_gradient(
            subset=['R²'], cmap='RdYlGn'
        ).format({
            'RMSE': '{:.2f}',
            'MAE': '{:.2f}',
            'MAPE': '{:.2f}%',
            'R²': '{:.4f}'
        })
        
        st.dataframe(styled_df, use_container_width=True)
        
        st.markdown("---")
        
        # Comparison plots
        st.subheader("Visual Comparison")
        
        # Create tabs for different metrics
        tab1, tab2, tab3, tab4 = st.tabs(["RMSE", "MAE", "MAPE", "R²"])
        
        colors = {
            'Statistical': '#3498db',
            'Machine Learning': '#e74c3c',
            'Deep Learning': '#2ecc71'
        }
        model_colors = [colors[t] for t in comparison_df['Type']]
        
        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison_df['Model'],
                y=comparison_df['RMSE'],
                marker_color=model_colors,
                text=comparison_df['RMSE'].round(2),
                textposition='outside'
            ))
            fig.update_layout(
                title="RMSE Comparison (Lower is Better)",
                xaxis_title="Model",
                yaxis_title="RMSE",
                height=500,
                template='plotly_white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison_df['Model'],
                y=comparison_df['MAE'],
                marker_color=model_colors,
                text=comparison_df['MAE'].round(2),
                textposition='outside'
            ))
            fig.update_layout(
                title="MAE Comparison (Lower is Better)",
                xaxis_title="Model",
                yaxis_title="MAE",
                height=500,
                template='plotly_white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison_df['Model'],
                y=comparison_df['MAPE'],
                marker_color=model_colors,
                text=comparison_df['MAPE'].round(2),
                textposition='outside'
            ))
            fig.update_layout(
                title="MAPE Comparison (Lower is Better)",
                xaxis_title="Model",
                yaxis_title="MAPE (%)",
                height=500,
                template='plotly_white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=comparison_df['Model'],
                y=comparison_df['R²'],
                marker_color=model_colors,
                text=comparison_df['R²'].round(4),
                textposition='outside'
            ))
            fig.update_layout(
                title="R² Comparison (Higher is Better)",
                xaxis_title="Model",
                yaxis_title="R²",
                height=500,
                template='plotly_white'
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Comparison data not available. Please run the models first.")

# ============================================================================
# PAGE: BEST MODEL
# ============================================================================
elif page == "Best Model":
    st.header("Best Model Details")
    
    if best_model is not None:
        # Best model card
        st.markdown(f'<div class="best-model">{best_model["name"]}</div>', 
                   unsafe_allow_html=True)
        st.markdown("")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("RMSE", f"{best_model['metrics']['RMSE']:.2f}")
        with col2:
            st.metric("MAE", f"{best_model['metrics']['MAE']:.2f}")
        with col3:
            st.metric("MAPE", f"{best_model['metrics']['MAPE']:.2f}%")
        with col4:
            st.metric("R²", f"{best_model['metrics']['R²']:.4f}")
        
        st.markdown("---")
        
        # Justification
        st.subheader("Model Selection Justification")
        st.success(
            f"The **{best_model['name']}** model was selected as the best model based on "
            "comprehensive evaluation across multiple performance metrics including RMSE "
            "(Root Mean Squared Error), MAE (Mean Absolute Error), MAPE (Mean Absolute "
            "Percentage Error), and R² (coefficient of determination). "
            "\n\nThe model achieved the best average ranking when considering all evaluation "
            f"criteria across all {len(comparison_df) if comparison_df is not None else 0} models tested."
        )
        
        # Ranking details
        st.subheader("Ranking Analysis")
        if 'ranks' in best_model:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("RMSE Rank", f"{best_model['ranks']['RMSE_rank']:.1f}")
            with col2:
                st.metric("MAE Rank", f"{best_model['ranks']['MAE_rank']:.1f}")
            with col3:
                st.metric("MAPE Rank", f"{best_model['ranks']['MAPE_rank']:.1f}")
            with col4:
                st.metric("R² Rank", f"{best_model['ranks']['R2_rank']:.1f}")
    else:
        st.warning("Best model information not available. Please run the evaluation first.")

# ============================================================================
# PAGE: FORECASTS
# ============================================================================
elif page == "Forecasts":
    st.header("Future Forecasts (5 Steps Ahead)")
    
    # Collect all forecasts
    forecasts = {}
    
    if 'ARIMA' in results and 'forecast' in results['ARIMA']:
        forecasts['ARIMA'] = results['ARIMA']['forecast']
    
    if 'SARIMA' in results and 'forecast' in results['SARIMA']:
        forecasts['SARIMA'] = results['SARIMA']['forecast']
    
    if 'Exponential_Smoothing' in results:
        for model_name, model_data in results['Exponential_Smoothing'].items():
            if 'forecast' in model_data:
                forecasts[model_data['model']] = model_data['forecast']
    
    if 'ML' in results:
        for model_name, model_data in results['ML'].items():
            if 'forecast' in model_data:
                forecasts[model_data['model']] = model_data['forecast']
    
    if 'DL' in results:
        for model_name, model_data in results['DL'].items():
            if 'forecast'in model_data:
                forecasts[model_data['model']] = model_data['forecast']
    
    if len(forecasts) > 0:
        # Forecast table
        st.subheader("Forecast Values")
        
        forecast_df = pd.DataFrame(forecasts)
        forecast_df.index = [f"Step {i+1}" for i in range(len(forecast_df))]
        forecast_df = forecast_df.round(2)
        
        st.dataframe(forecast_df.style.background_gradient(cmap='Blues'), 
                    use_container_width=True)
        
        # Forecast plot
        st.subheader("Forecast Visualization")
        
        fig = go.Figure()
        
        # Historical data (last 100 points)
        hist_data = btc_data.tail(100)
        fig.add_trace(go.Scatter(
            x=hist_data.index,
            y=hist_data.values.flatten(),
            mode='lines',
            name='Historical',
            line=dict(color='blue')
        ))
        
        # Create future dates
        last_date = btc_data.index[-1]
        future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                     periods=5, freq='D')
        
        # Plot each forecast
        for model_name, forecast_values in forecasts.items():
            fig.add_trace(go.Scatter(
                x=future_dates,
                y=forecast_values,
                mode='lines+markers',
                name=f'{model_name} Forecast'
            ))
        
        fig.update_layout(
            title="5-Step Ahead Forecasts",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            hovermode='x unified',
            height=600,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Best model forecast highlight
        if best_model is not None and best_model['name'] in forecasts:
            st.subheader(f"Best Model ({best_model['name']}) Forecast")
            best_forecast = forecasts[best_model['name']]
            
            col1, col2, col3, col4, col5 = st.columns(5)
            for i, (col, value) in enumerate(zip([col1, col2, col3, col4, col5], best_forecast)):
                with col:
                    st.metric(f"Step {i+1}", f"${value:.2f}")
    else:
        st.warning("No forecast data available. Please run the models first.")

# ============================================================================
# PAGE: RESIDUAL ANALYSIS
# ============================================================================
elif page == "Residual Analysis":
    st.header("Residual Analysis")
    
    st.info(
        "Residual analysis helps verify model adequacy. Good residuals should be:\n"
        "- Normally distributed\n"
        "- No autocorrelation (white noise)\n"
        "- Zero mean\n"
        "- Constant variance (homoskedastic)"
    )
    
    # Model selector
    available_models = []
    
    if 'ARIMA' in results:
        available_models.append('ARIMA')
    if 'SARIMA' in results:
        available_models.append('SARIMA')
    if 'Exponential_Smoothing' in results:
        available_models.extend([v['model'] for v in results['Exponential_Smoothing'].values()])
    
    if len(available_models) > 0:
        selected_model = st.selectbox("Select Model", available_models)
        
        # Display diagnostic information
        diagnostics = None
        
        if selected_model == 'ARIMA' and 'diagnostics' in results['ARIMA']:
            diagnostics = results['ARIMA']['diagnostics']
        elif selected_model == 'SARIMA' and 'diagnostics' in results['SARIMA']:
            diagnostics = results['SARIMA']['diagnostics']
        elif 'Exponential_Smoothing' in results:
            for model_data in results['Exponential_Smoothing'].values():
                if model_data['model'] == selected_model and 'diagnostics' in model_data:
                    diagnostics = model_data['diagnostics']
                    break
        
        if diagnostics:
            st.subheader("Diagnostic Test Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Normality Tests")
                st.metric("Jarque-Bera Statistic", f"{diagnostics['JB_statistic']:.4f}")
                st.metric("JB p-value", f"{diagnostics['JB_pvalue']:.4f}")
                
                if diagnostics['JB_pvalue'] < 0.05:
                    st.error("Residuals are NOT normally distributed (p < 0.05)")
                else:
                    st.success("Residuals are normally distributed (p ≥ 0.05)")
            
            with col2:
                st.markdown("#### Autocorrelation Test")
                st.metric("Ljung-Box p-value (lag 10)", f"{diagnostics['LB_pvalue_lag10']:.4f}")
                
                if diagnostics['LB_pvalue_lag10'] < 0.05:
                    st.error("Residuals have significant autocorrelation (p < 0.05)")
                else:
                    st.success("Residuals have no significant autocorrelation (p ≥ 0.05)")
            
            st.markdown("---")
            
            # Residual statistics
            st.subheader("Residual Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean", f"{diagnostics['mean']:.6f}")
            with col2:
                st.metric("Std Dev", f"{diagnostics['std']:.4f}")
            with col3:
                st.metric("Skewness", f"{diagnostics['skewness']:.4f}")
            with col4:
                st.metric("Kurtosis", f"{diagnostics['kurtosis']:.4f}")
        else:
            st.warning(f"No diagnostic information available for {selected_model}")
    else:
        st.warning("No residual analysis data available. Please run the models first.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "BCT Time Series Analysis Dashboard | "
    f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    "</div>",
    unsafe_allow_html=True
)
