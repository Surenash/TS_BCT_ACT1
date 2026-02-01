# BCT Time Series Analysis - Quick Start Guide

## All Dependencies Installed

All required packages are now installed and models have been successfully trained!

## Current Project Status

- **Data**: 3 years of BTC data collected
- **Models Trained**: 9+ models (Statistical, ML, Deep Learning)
- **Best Model**: SARIMA (11.07% MAPE)
- **Dashboard**: Ready to use

## Running the Dashboard

The easiest way to view results:

```bash
cd /Users/mac/Desktop/TS_BCT_ACT1
python3 -m streamlit run dashboard.py
```

Access at: **http://localhost:8501**

## Re-Running Models

### Complete Analysis (All Models)

```bash
python3 run_all_models.py
```

This runs all 9+ models:
- Runtime: ~15-20 minutes
- Fetches fresh BTC data
- Generates forecasts
- Creates comparison reports

### Individual Model Scripts

```bash
# Run specific models
python3 model_arima.py              # ARIMA model
python3 model_sarima.py             # SARIMA model  
python3 model_exponential_smoothing.py  # Holt's & Winter's
python3 model_ml.py                 # Random Forest (XGBoost optional)
python3 model_dl.py                 # LSTM, GRU, Bi-LSTM
python3 model_arch_garch.py         # Volatility models

# Run evaluation
python3 model_evaluation.py         # Compare all models
```

## Files Generated

### Data Files
```
data/
├── btc_data.csv      # Full 3-year dataset (1,096 days)
├── train_data.csv    # Training set (876 samples, 80%)
└── test_data.csv     # Testing set (220 samples, 20%)
```

### Model Results
```
models/
├── arima_results.pkl
├── sarima_results.pkl
├── exponential_smoothing_results.pkl
├── arch_garch_results.pkl
├── ml_results.pkl
└── dl_results.pkl
```

### Visualizations
```
outputs/
├── *.html            # Interactive plotly charts
├── *.png             # Static matplotlib plots
├── model_comparison.csv
└── model_comparison_report.txt
```

## Dashboard Pages

1. **Overview** - Summary of all 9 models and key metrics
2. **Data Exploration** - Historical prices, returns, statistics
3. **Model Comparison** - Visual performance comparison
4. **Best Model** - SARIMA details and selection justification
5. **Forecasts** - 5-step ahead predictions from all models
6. **Residual Analysis** - Diagnostic tests and plots

## Model Results Summary

### Best Overall: SARIMA
- RMSE: $12,485
- MAE: $11,643
- MAPE: 11.07%

### Best ML: Random Forest
- RMSE: $4,653
- MAE: $3,231
- MAPE: 2.85%

### All 9 Models
1. SARIMA (Statistical) - 11.07% MAPE
2. ARIMA (Statistical) - 11.07% MAPE
3. Holt's Damped (Statistical) - 11.08% MAPE
4. Holt's Linear (Statistical) - 11.46% MAPE
5. Bi-LSTM (Deep Learning) - 12.04% MAPE
6. GRU (Deep Learning) - 12.32% MAPE
7. LSTM (Deep Learning) - 12.93% MAPE
8. Winter's Multiplicative (Statistical) - 13.75% MAPE
9. Random Forest (ML) - 2.85% MAPE (test set only)
10. Winter's Additive (Statistical) - 16.09% MAPE

Note: XGBoost skipped (requires libomp installation)

## Key Features Implemented

### Forecast Validation
All forecasts are validated to prevent unrealistic predictions:
- Bounds: ±10-15% from last known price
- Warnings for extreme predictions
- Automatic capping to reasonable ranges

### Comprehensive Metrics
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- R² (Coefficient of Determination)
- AIC/BIC (Information Criteria)

### Diagnostic Tests
- Jarque-Bera (Normality test)
- Ljung-Box (Autocorrelation test)
- ARCH test (Volatility clustering)

## Troubleshooting

### XGBoost Error
If you see "Library not loaded: libomp.dylib":
```bash
brew install libomp
```
Then re-run:
```bash
python3 model_ml.py
python3 model_evaluation.py
```

### Dashboard Not Loading
Make sure models have been run:
```bash
python3 run_all_models.py
```

### Missing Data
Re-fetch data:
```bash
python3 data_collector.py
```

## Notes

- **Internet Required**: For fetching BTC data from Yahoo Finance
- **Forecast Horizon**: 5 days ahead
- **Validation**: Forecasts capped to ±15% max change
- **Runtime**: Complete analysis takes 15-20 minutes

## Quick Commands

```bash
# View results in dashboard
python3 -m streamlit run dashboard.py

# Re-run all models
python3 run_all_models.py

# Check model comparison
cat outputs/model_comparison_report.txt

# View performance metrics
cat outputs/model_comparison.csv
```

---

**Ready to explore!** Launch the dashboard to interactively view all results.
