#!/bin/bash

# BCT Time Series Analysis - Quick Start Script

echo "======================================================================"
echo "BCT TIME SERIES ANALYSIS - QUICK START"
echo "======================================================================"
echo ""

# Create directories
mkdir -p data models outputs

echo "Step 1: Installing dependencies..."
echo "----------------------------------------------------------------------"

# Check if pip3 is available
if ! command -v pip3 &> /dev/null; then
    echo "ERROR: pip3 not found. Please install Python 3 first."
    exit 1
fi

# Install core dependencies (without TensorFlow to avoid M1 Mac issues)
pip3 install -q pandas numpy matplotlib seaborn plotly yfinance statsmodels \
             scikit-learn xgboost arch streamlit scipy pmdarima

if [ $? -eq 0 ]; then
    echo "✓ Dependencies installed successfully!"
else
    echo "✗ Installation failed. Please check errors above."
    exit 1
fi

echo ""
echo "Step 2: Running the full analysis..."
echo "----------------------------------------------------------------------"
echo "This will:"
echo "  - Fetch BTC data (last 3 years)"
echo "  - Fit all models (ARIMA, SARIMA, Exp Smoothing, ARCH/GARCH, ML)"
echo "  - Perform residual analysis"
echo "  - Compare models and select the best one"
echo "  - Generate 5-step forecasts"
echo ""
echo "Expected runtime: 10-20 minutes"
echo ""

# Run analysis (skip DL models if TensorFlow not available)
python3 data_collector.py && \
python3 model_arima.py && \
python3 model_sarima.py && \
python3 model_exponential_smoothing.py && \
python3 model_arch_garch.py && \
python3 model_ml.py && \
python3 model_evaluation.py

if [ $? -eq 0 ]; then
    echo ""
    echo "======================================================================"
    echo "✓ ANALYSIS COMPLETE!"
    echo "======================================================================"
    echo ""
    echo "Step 3: Launch the dashboard"
    echo "----------------------------------------------------------------------"
    echo "Run the following command to view results:"
    echo ""
    echo "  streamlit run dashboard.py"
    echo ""
    echo "The dashboard will open in your browser at: http://localhost:8501"
    echo ""
    echo "Files generated:"
    echo "  - data/: Raw and processed data"
    echo "  - models/: Saved model results"
    echo "  - outputs/: Visualizations and reports"
    echo ""
    echo "======================================================================"
else
    echo ""
    echo "✗ Analysis failed. Please check errors above."
    exit 1
fi
