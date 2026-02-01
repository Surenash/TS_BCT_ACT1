#!/usr/bin/env python3
"""
Complete runner script with all models including Deep Learning
Runs all available models for comprehensive BCT analysis
"""
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("BCT TIME SERIES ANALYSIS - COMPLETE PIPELINE")
print("=" * 80)
print("\nThis script will run ALL available models:")
print("  1. Data Collection & Preparation")
print("  2. ARIMA Model")
print("  3. SARIMA Model")
print("  4. Exponential Smoothing Models (Holt's & Winter's)")
print("  5. ARCH/GARCH Volatility Models")
print("  6. Machine Learning Models (Random Forest & XGBoost)")
print("  7. Deep Learning Models (LSTM, GRU, Bi-LSTM)")
print("  8. Model Evaluation & Comparison")
print("\n" + "=" * 80)

input("\nPress Enter to start the complete analysis...")

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

# Step 1: Data Collection
print("\n\n" + "█" * 80)
print("STEP 1: DATA COLLECTION & PREPARATION")
print("█" * 80)
try:
    from data_collector import main as run_data_collector
    collector = run_data_collector()
    print("✓ Data collection successful!")
except Exception as e:
    print(f"✗ Data collection failed: {e}")
    exit(1)

# Step 2: ARIMA
print("\n\n" + "█" * 80)
print("STEP 2: ARIMA MODEL")
print("█" * 80)
try:
    from model_arima import main as run_arima
    arima_model, arima_results = run_arima()
    print("✓ ARIMA model completed!")
except Exception as e:
    print(f"✗ ARIMA model failed: {e}")

# Step 3: SARIMA
print("\n\n" + "█" * 80)
print("STEP 3: SARIMA MODEL")
print("█" * 80)
try:
    from model_sarima import main as run_sarima
    sarima_model, sarima_results = run_sarima()
    print("✓ SARIMA model completed!")
except Exception as e:
    print(f"✗ SARIMA model failed: {e}")

# Step 4: Exponential Smoothing
print("\n\n" + "█" * 80)
print("STEP 4: EXPONENTIAL SMOOTHING MODELS")
print("█" * 80)
try:
    from model_exponential_smoothing import main as run_exp_smoothing
    es_models = run_exp_smoothing()
    print("✓ Exponential Smoothing models completed!")
except Exception as e:
    print(f"✗ Exponential Smoothing failed: {e}")

# Step 5: ARCH/GARCH
print("\n\n" + "█" * 80)
print("STEP 5: ARCH/GARCH VOLATILITY MODELS")
print("█" * 80)
try:
    from model_arch_garch import main as run_arch_garch
    volatility_models = run_arch_garch()
    print("✓ ARCH/GARCH models completed!")
except Exception as e:
    print(f"✗ ARCH/GARCH models failed: {e}")

# Step 6: Machine Learning
print("\n\n" + "█" * 80)
print("STEP 6: MACHINE LEARNING MODELS")
print("█" * 80)
try:
    from model_ml import main as run_ml
    ml_models = run_ml()
    print("✓ Machine Learning models completed!")
except Exception as e:
    print(f"✗ Machine Learning models failed: {e}")

# Step 7: Deep Learning
print("\n\n" + "█" * 80)
print("STEP 7: DEEP LEARNING MODELS (LSTM, GRU, Bi-LSTM)")
print("█" * 80)
try:
    from model_dl import main as run_dl
    dl_models = run_dl()
    print("✓ Deep Learning models completed!")
except Exception as e:
    print(f"✗ Deep Learning models failed: {e}")
    print("  Note: TensorFlow/Keras may not be installed")

# Step 8: Model Evaluation
print("\n\n" + "█" * 80)
print("STEP 8: MODEL EVALUATION & COMPARISON")
print("█" * 80)
try:
    from model_evaluation import main as run_evaluation
    evaluator = run_evaluation()
    print("✓ Model evaluation completed!")
    
    # Final Summary
    print("\n\n" + "=" * 80)
    print("🎉 ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nAll models have been fitted, evaluated, and compared.")
    print(f"\n🏆 Best Model: {evaluator.best_model_name}")
    print(f"   RMSE: {evaluator.best_model_metrics['RMSE']:.2f}")
    print(f"   MAE: {evaluator.best_model_metrics['MAE']:.2f}")
    print(f"   MAPE: {evaluator.best_model_metrics['MAPE']:.2f}%")
    print(f"   R²: {evaluator.best_model_metrics['R²']:.4f}")

    print("\n📁 Output Files:")
    print("   - data/: Raw and processed data")
    print("   - models/: Saved model results")
    print("   - outputs/: Visualizations and reports")

    print("\n🚀 Next Step: Run the dashboard with:")
    print("   streamlit run dashboard.py")

    print("\n" + "=" * 80)
    
except Exception as e:
    print(f"✗ Model evaluation failed: {e}")
    print("\nSome models may have completed successfully.")
    print("Check the outputs/ and models/ directories for results.")
