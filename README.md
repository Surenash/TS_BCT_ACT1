# BCT Time Series Analysis

Comprehensive Bitcoin (BTC) price forecasting using multiple approaches: Statistical, Machine Learning, and Deep Learning models.

## Overview

This project implements **9+ time series models** to forecast Bitcoin prices using 3 years of historical data. Includes automated model comparison, validation, and an interactive dashboard.

## Models Implemented

### Statistical Models (6)
- **ARIMA** - AutoRegressive Integrated Moving Average
- **SARIMA** - Seasonal ARIMA (Best Overall: 11.07% MAPE)
- **Holt's Linear Trend** - Linear exponential smoothing
- **Holt's Damped Trend** - Damped exponential smoothing
- **Winter's Additive** - Additive seasonal model
- **Winter's Multiplicative** - Multiplicative seasonal model

### Volatility Models (3)
- **ARCH** - Autoregressive Conditional Heteroskedasticity
- **GARCH** - Generalized ARCH
- **EGARCH** - Exponential GARCH

### Machine Learning (1-2)
- **Random Forest** - Ensemble learning (Best ML: 2.85% MAPE)
- **XGBoost** - Gradient boosting (optional, requires libomp)

### Deep Learning (3)
- **LSTM** - Long Short-Term Memory networks
- **GRU** - Gated Recurrent Units
- **Bi-LSTM** - Bidirectional LSTM

## Key Features

- **Forecast Validation**: Automatic capping of unrealistic predictions within ±10-15% bounds
- **Comprehensive Metrics**: RMSE, MAE, MAPE, R²
- **Residual Analysis**: Jarque-Bera, Ljung-Box tests
- **Interactive Dashboard**: Streamlit-based visualization
- **Model Comparison**: Automated best model selection

## Installation

### Prerequisites
- Python 3.11+ (Python 3.12 recommended for full feature support)
- pip package manager

### Setup

```bash
# Clone or navigate to project directory
cd /Users/mac/Desktop/TS_BCT_ACT1

# Install dependencies
pip3 install -r requirements.txt

# Optional: Install libomp for XGBoost support
brew install libomp
```

## Quick Start

### Run Complete Analysis

```bash
python3 run_all_models.py
```

This executes:
1. Data collection (3 years BTC data from Yahoo Finance)
2. All 9+ models training
3. Model evaluation and comparison
4. Forecast generation (5 steps ahead)
5. Results saved to `models/` and `outputs/`

**Runtime**: ~15-20 minutes

### Launch Dashboard

```bash
streamlit run dashboard.py
# or
python3 -m streamlit run dashboard.py
```

Access at: `http://localhost:8501`

## Project Structure

```
TS_BCT_ACT1/
├── data/                          # Data files
│   ├── btc_data.csv              # Full dataset (1,096 days)
│   ├── train_data.csv            # Training set (80%)
│   └── test_data.csv             # Testing set (20%)
├── models/                        # Saved model results
│   ├── arima_results.pkl
│   ├── sarima_results.pkl
│   ├── exponential_smoothing_results.pkl
│   ├── arch_garch_results.pkl
│   ├── ml_results.pkl
│   └── dl_results.pkl
├── outputs/                       # Visualizations & reports
│   ├── *.html                    # Interactive plots
│   ├── *.png                     # Static charts
│   ├── model_comparison.csv
│   └── model_comparison_report.txt
├── data_collector.py             # Data fetching & preprocessing
├── model_arima.py                # ARIMA implementation
├── model_sarima.py               # SARIMA implementation
├── model_exponential_smoothing.py # Holt's & Winter's models
├── model_arch_garch.py           # Volatility models
├── model_ml.py                   # ML models (RF, XGBoost)
├── model_dl.py                   # Deep Learning models
├── model_evaluation.py           # Model comparison
├── utils.py                      # Utility functions
├── forecast_validator.py         # Forecast validation
├── dashboard.py                  # Streamlit dashboard
├── run_all_models.py             # Complete pipeline
└── requirements.txt              # Dependencies
```

## Results Summary

### Best Overall Model: SARIMA
- **RMSE**: $12,485
- **MAE**: $11,643
- **MAPE**: 11.07%
- **R²**: -0.116

### Best ML Model: Random Forest
- **RMSE**: $4,653
- **MAE**: $3,231
- **MAPE**: 2.85%
- **R²**: 0.856

### All Models Performance

| Model | Type | RMSE | MAE | MAPE | R² |
|-------|------|------|-----|------|-----|
| SARIMA | Statistical | 12,485 | 11,643 | 11.07% | -0.116 |
| ARIMA | Statistical | 12,486 | 11,644 | 11.07% | -0.116 |
| Holt's Damped | Statistical | 12,499 | 11,655 | 11.08% | -0.119 |
| Holt's Linear | Statistical | 12,730 | 11,881 | 11.46% | -0.160 |
| Random Forest | ML | 4,653 | 3,231 | 2.85% | 0.856 |
| Bi-LSTM | Deep Learning | 14,796 | 11,276 | 12.04% | -0.591 |
| GRU | Deep Learning | 15,203 | 11,538 | 12.32% | -0.680 |
| Winter's Mult | Statistical | 15,353 | 13,801 | 13.75% | -0.688 |
| LSTM | Deep Learning | 15,475 | 12,069 | 12.93% | -0.741 |
| Winter's Add | Statistical | 19,545 | 15,454 | 16.09% | -1.735 |

## Dashboard Features

### 6 Interactive Pages:

1. **Overview** - Project summary and key metrics
2. **Data Exploration** - Historical prices, returns, statistics
3. **Model Comparison** - Visual comparison of all models
4. **Best Model** - SARIMA details and justification
5. **Forecasts** - 5-step predictions from all models
6. **Residual Analysis** - Diagnostic tests and plots

## Technical Details

### Data
- **Source**: Yahoo Finance (yfinance library)
- **Period**: 3 years of daily BTC-USD data
- **Train/Test Split**: 80/20 (876/220 observations)

###  Forecast Validation
To prevent unrealistic predictions, forecasts are validated against historical volatility:
- **Bounds**: ±10-15% from last known price
- **Warning**: Flagged when forecasts exceed bounds
- **Capping**: Automatically clipped to reasonable ranges

### Performance Metrics
- **RMSE**: Root Mean Squared Error (lower is better)
- **MAE**: Mean Absolute Error (lower is better)
- **MAPE**: Mean Absolute Percentage Error (lower is better)
- **R²**: Coefficient of Determination (higher is better)
- **AIC/BIC**: Information criteria for model selection

### Diagnostic Tests
- **Jarque-Bera**: Normality test for residuals
- **Ljung-Box**: Autocorrelation test
- **ARCH Test**: Volatility clustering detection

## Troubleshooting

### XGBoost Error
If you see "Library not loaded: libomp.dylib":
```bash
brew install libomp
```

### Missing Data
Run data collection separately:
```bash
python3 data_collector.py
```

### Dashboard Not Loading
Ensure models have been run first:
```bash
python3 run_all_models.py
```

## Requirements

Key dependencies:
- pandas >= 2.0.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- statsmodels >= 0.14.0
- scikit-learn >= 1.3.0
- tensorflow >= 2.15.0
- xgboost >= 2.0.0 (optional)
- arch >= 6.0.0
- streamlit >= 1.28.0
- yfinance >= 0.2.0

See `requirements.txt` for complete list.

## Notes

- **Negative R²**: Common in volatile markets like Bitcoin, indicates model underperforms naive baseline
- **Forecast Horizon**: 5 steps ahead (5 days)
- **Internet Required**: For data fetching from Yahoo Finance
- **Computation Time**: Full analysis takes 15-20 minutes

## License

Educational / Research Project

## Author

BCT Time Series Analysis Project
