"""
Exponential Smoothing Models (Holt's and Winter's) for BCT Time Series
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing, Holt
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

from utils import calculate_metrics, plot_predictions, plot_residuals


class ExponentialSmoothingModels:
    """
    Exponential Smoothing Models: Simple, Holt's, and Holt-Winter's
    """
    
    def __init__(self, train_data, test_data):
        """
        Initialize Exponential Smoothing models
        """
        self.train = train_data
        self.test = test_data
        self.models = {}
        self.results = {}
        
    def fit_holts_linear(self):
        """
        Fit Holt's Linear Trend method
        """
        print("=" * 60)
        print("HOLT'S LINEAR TREND MODEL")
        print("=" * 60)
        
        # Fit model
        model = Holt(self.train, damped_trend=False)
        fitted_model = model.fit(optimized=True)
        
        print(f"\nOptimized Parameters:")
        print(f"  Alpha (level): {fitted_model.params['smoothing_level']:.4f}")
        print(f"  Beta (trend): {fitted_model.params['smoothing_trend']:.4f}")
        
        # Predictions
        predictions = fitted_model.forecast(steps=len(self.test))
        
        # Metrics
        metrics = calculate_metrics(self.test.values, predictions, "Holt's Linear")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        # AIC/BIC
        print(f"\nAIC: {fitted_model.aic:.2f}")
        print(f"BIC: {fitted_model.bic:.2f}")
        
        self.models['holts_linear'] = fitted_model
        self.results['holts_linear'] = {
            'model': 'Holts Linear',
            'predictions': predictions,
            'metrics': metrics,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'params': fitted_model.params
        }
        
        return fitted_model, predictions, metrics
    
    def fit_holts_damped(self):
        """
        Fit Holt's Damped Trend method
        """
        print("\n" + "=" * 60)
        print("HOLT'S DAMPED TREND MODEL")
        print("=" * 60)
        
        # Fit model
        model = Holt(self.train, damped_trend=True)
        fitted_model = model.fit(optimized=True)
        
        print(f"\nOptimized Parameters:")
        print(f"  Alpha (level): {fitted_model.params['smoothing_level']:.4f}")
        print(f"  Beta (trend): {fitted_model.params['smoothing_trend']:.4f}")
        print(f"  Phi (damping): {fitted_model.params['damping_trend']:.4f}")
        
        # Predictions
        predictions = fitted_model.forecast(steps=len(self.test))
        
        # Metrics
        metrics = calculate_metrics(self.test.values, predictions, "Holt's Damped")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        print(f"\nAIC: {fitted_model.aic:.2f}")
        print(f"BIC: {fitted_model.bic:.2f}")
        
        self.models['holts_damped'] = fitted_model
        self.results['holts_damped'] = {
            'model': 'Holts Damped',
            'predictions': predictions,
            'metrics': metrics,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'params': fitted_model.params
        }
        
        return fitted_model, predictions, metrics
    
    def fit_winters_additive(self, seasonal_periods=30):
        """
        Fit Holt-Winter's Additive Seasonal method
        """
        print("\n" + "=" * 60)
        print("HOLT-WINTER'S ADDITIVE SEASONAL MODEL")
        print("=" * 60)
        print(f"Seasonal periods: {seasonal_periods}")
        
        # Fit model
        model = ExponentialSmoothing(
            self.train,
            seasonal_periods=seasonal_periods,
            trend='add',
            seasonal='add',
            damped_trend=False
        )
        fitted_model = model.fit(optimized=True)
        
        print(f"\nOptimized Parameters:")
        print(f"  Alpha (level): {fitted_model.params['smoothing_level']:.4f}")
        print(f"  Beta (trend): {fitted_model.params['smoothing_trend']:.4f}")
        print(f"  Gamma (seasonal): {fitted_model.params['smoothing_seasonal']:.4f}")
        
        # Predictions
        predictions = fitted_model.forecast(steps=len(self.test))
        
        # Metrics
        metrics = calculate_metrics(self.test.values, predictions, "Winter's Additive")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        print(f"\nAIC: {fitted_model.aic:.2f}")
        print(f"BIC: {fitted_model.bic:.2f}")
        
        self.models['winters_additive'] = fitted_model
        self.results['winters_additive'] = {
            'model': 'Winters Additive',
            'predictions': predictions,
            'metrics': metrics,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'params': fitted_model.params,
            'seasonal_periods': seasonal_periods
        }
        
        return fitted_model, predictions, metrics
    
    def fit_winters_multiplicative(self, seasonal_periods=30):
        """
        Fit Holt-Winter's Multiplicative Seasonal method
        """
        print("\n" + "=" * 60)
        print("HOLT-WINTER'S MULTIPLICATIVE SEASONAL MODEL")
        print("=" * 60)
        print(f"Seasonal periods: {seasonal_periods}")
        
        try:
            # Fit model
            model = ExponentialSmoothing(
                self.train,
                seasonal_periods=seasonal_periods,
                trend='add',
                seasonal='mul',
                damped_trend=False
            )
            fitted_model = model.fit(optimized=True)
            
            print(f"\nOptimized Parameters:")
            print(f"  Alpha (level): {fitted_model.params['smoothing_level']:.4f}")
            print(f"  Beta (trend): {fitted_model.params['smoothing_trend']:.4f}")
            print(f"  Gamma (seasonal): {fitted_model.params['smoothing_seasonal']:.4f}")
            
            # Predictions
            predictions = fitted_model.forecast(steps=len(self.test))
            
            # Metrics
            metrics = calculate_metrics(self.test.values, predictions, "Winter's Multiplicative")
            
            print("\nModel Performance:")
            print(f"  RMSE: {metrics['RMSE']:.2f}")
            print(f"  MAE: {metrics['MAE']:.2f}")
            print(f"  MAPE: {metrics['MAPE']:.2f}%")
            print(f"  R²: {metrics['R²']:.4f}")
            
            print(f"\nAIC: {fitted_model.aic:.2f}")
            print(f"BIC: {fitted_model.bic:.2f}")
            
            self.models['winters_multiplicative'] = fitted_model
            self.results['winters_multiplicative'] = {
                'model': 'Winters Multiplicative',
                'predictions': predictions,
                'metrics': metrics,
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'params': fitted_model.params,
                'seasonal_periods': seasonal_periods
            }
            
            return fitted_model, predictions, metrics
            
        except Exception as e:
            print(f"\nWARNING: Multiplicative model failed: {e}")
            print("This can occur with data containing zeros or negative values.")
            return None, None, None
    
    def residual_analysis(self, model_name):
        """
        Residual analysis for a specific model
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return None, None
        
        print("\n" + "=" * 60)
        print(f"{model_name.upper().replace('_', ' ')} - RESIDUAL ANALYSIS")
        print("=" * 60)
        
        fitted_model = self.models[model_name]
        residuals = fitted_model.resid
        
        # 1. Normality test (Jarque-Bera)
        jb_stat, jb_pvalue = stats.jarque_bera(residuals)
        print(f"\nJarque-Bera Test (Normality):")
        print(f"  Statistic: {jb_stat:.4f}")
        print(f"  p-value: {jb_pvalue:.4f}")
        
        # 2. Ljung-Box test (Autocorrelation)
        lb_test = acorr_ljungbox(residuals, lags=10, return_df=True)
        print(f"\nLjung-Box Test (Autocorrelation):")
        print(f"  Lag 10 p-value: {lb_test['lb_pvalue'].iloc[-1]:.4f}")
        
        # 3. Residual statistics
        print(f"\nResidual Statistics:")
        print(f"  Mean: {residuals.mean():.6f}")
        print(f"  Std Dev: {residuals.std():.2f}")
        
        diagnostics = {
            'JB_statistic': jb_stat,
            'JB_pvalue': jb_pvalue,
            'LB_pvalue_lag10': lb_test['lb_pvalue'].iloc[-1],
            'mean': residuals.mean(),
            'std': residuals.std()
        }
        
        self.results[model_name]['diagnostics'] = diagnostics
        
        return residuals, diagnostics
    
    def forecast_future(self, model_name, steps=5):
        """
        Forecast future values for a specific model with validation
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return None
        
        fitted_model = self.models[model_name]
        forecast = fitted_model.forecast(steps=len(self.test) + steps)
        future_forecast = forecast[-steps:]
        
        # Validate forecast - cap at reasonable bounds
        last_price = self.train.iloc[-1]
        
        # For seasonal models, allow more variation but still cap extremes
        if 'winters' in model_name:
            max_increase = 0.15  # Max 15% increase from last known price
        else:
            max_increase = 0.10  # Max 10% increase
        
        upper_bound = last_price * (1 + max_increase)
        lower_bound = last_price * (1 - max_increase)
        
        # Check if forecast is unrealistic
        if np.any(future_forecast > upper_bound) or np.any(future_forecast < lower_bound):
            print(f"  ⚠️  WARNING: Forecast contains unrealistic values!")
            print(f"  Last known price: ${last_price:.2f}")
            print(f"  Reasonable range: ${lower_bound:.2f} - ${upper_bound:.2f}")
            
            # Clip forecast to reasonable bounds
            future_forecast_clipped = np.clip(future_forecast, lower_bound, upper_bound)
            
            print(f"\n{model_name.upper().replace('_', ' ')} - Future Forecast (CAPPED):") 
            for i, value in enumerate(future_forecast_clipped, 1):
                print(f"  Step {i}: ${value:.2f}")
            
            self.results[model_name]['forecast'] = future_forecast_clipped
            self.results[model_name]['forecast_warning'] = 'Capped to reasonable bounds'
            
            return future_forecast_clipped
        else:
            print(f"\n{model_name.upper().replace('_', ' ')} - Future Forecast:")
            for i, value in enumerate(future_forecast, 1):
                print(f"  Step {i}: ${value:.2f}")
            
            self.results[model_name]['forecast'] = future_forecast
            
            return future_forecast
    
    def plot_all_results(self):
        """
        Plot results for all models
        """
        for model_name in self.models.keys():
            predictions = self.results[model_name]['predictions']
            forecast = self.results[model_name].get('forecast', None)
            
            # Predictions plot
            fig_pred = plot_predictions(
                self.train, self.test, predictions,
                self.results[model_name]['model'], forecast
            )
            fig_pred.write_html(f'outputs/{model_name}_predictions.html')
            
            # Residuals plot
            residuals = self.models[model_name].resid
            fig_resid = plot_residuals(residuals, self.results[model_name]['model'])
            fig_resid.write_html(f'outputs/{model_name}_residuals.html')
            
        print("\nAll plots saved to 'outputs/' directory")


def main():
    """
    Main function to run all Exponential Smoothing models
    """
    print("=" * 60)
    print("EXPONENTIAL SMOOTHING MODELS ANALYSIS")
    print("=" * 60)
    
    # Load data
    train = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
    test = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
    
    train = train.squeeze()
    test = test.squeeze()
    
    # Initialize
    es_models = ExponentialSmoothingModels(train, test)
    
    # Fit all models
    es_models.fit_holts_linear()
    es_models.fit_holts_damped()
    es_models.fit_winters_additive(seasonal_periods=30)
    es_models.fit_winters_multiplicative(seasonal_periods=30)
    
    # Residual analysis for all models
    for model_name in es_models.models.keys():
        es_models.residual_analysis(model_name)
    
    # Forecast future
    for model_name in es_models.models.keys():
        es_models.forecast_future(model_name, steps=5)
    
    # Plot all results
    es_models.plot_all_results()
    
    # Save results
    import pickle
    with open('models/exponential_smoothing_results.pkl', 'wb') as f:
        pickle.dump(es_models.results, f)
    
    print("\n" + "=" * 60)
    print("EXPONENTIAL SMOOTHING ANALYSIS COMPLETE")
    print("=" * 60)
    
    return es_models


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    es_models = main()
