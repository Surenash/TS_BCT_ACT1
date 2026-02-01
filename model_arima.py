"""
ARIMA Model Implementation for BCT Time Series
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats
import pmdarima as pm

from utils import calculate_metrics, plot_predictions, plot_residuals


class ARIMAModel:
    """
    ARIMA Model for time series forecasting
    """
    
    def __init__(self, train_data, test_data):
        """
        Initialize ARIMA model
        """
        self.train = train_data
        self.test = test_data
        self.model = None
        self.fitted_model = None
        self.predictions = None
        self.forecast = None
        self.best_order = None
        
    def find_best_order(self, max_p=5, max_d=2, max_q=5):
        """
        Find best ARIMA order using auto_arima
        """
        print("=" * 60)
        print("ARIMA - FINDING OPTIMAL PARAMETERS")
        print("=" * 60)
        
        # Use auto_arima to find best parameters
        auto_model = pm.auto_arima(
            self.train,
            start_p=0, start_q=0,
            max_p=max_p, max_d=max_d, max_q=max_q,
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action='ignore',
            trace=True,
            information_criterion='aic'
        )
        
        self.best_order = auto_model.order
        print(f"\nBest ARIMA order: {self.best_order}")
        print(f"AIC: {auto_model.aic():.2f}")
        print(f"BIC: {auto_model.bic():.2f}")
        
        return self.best_order
    
    def fit(self, order=None):
        """
        Fit ARIMA model
        """
        if order is None:
            if self.best_order is None:
                self.find_best_order()
            order = self.best_order
        
        print(f"\n" + "=" * 60)
        print(f"FITTING ARIMA{order} MODEL")
        print("=" * 60)
        
        # Fit model
        self.model = ARIMA(self.train, order=order)
        self.fitted_model = self.model.fit()
        
        print(self.fitted_model.summary())
        
        return self.fitted_model
    
    def predict(self):
        """
        Make predictions on test set
        """
        print("\nGenerating predictions...")
        
        # Forecast for test period
        self.predictions = self.fitted_model.forecast(steps=len(self.test))
        
        # Calculate metrics
        metrics = calculate_metrics(self.test.values, self.predictions, "ARIMA")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        return self.predictions, metrics
    
    def forecast_future(self, steps=5):
        """
        Forecast future values with validation
        """
        print(f"\nForecasting {steps} steps ahead...")
        
        self.forecast = self.fitted_model.forecast(steps=len(self.test) + steps)
        future_forecast = self.forecast[-steps:]
        
        # Validate forecast - cap at reasonable bounds
        last_price = self.train.iloc[-1]
        max_change = 0.10  # Max 10% change from last known price
        
        upper_bound = last_price * (1 + max_change)
        lower_bound = last_price * (1 - max_change)
        
        # Check if forecast is unrealistic
        if np.any(future_forecast > upper_bound) or np.any(future_forecast < lower_bound):
            print(f"  WARNING: Forecast contains unrealistic values!")
            print(f"  Last known price: ${last_price:.2f}")
            print(f"  Reasonable range: ${lower_bound:.2f} - ${upper_bound:.2f}")
            
            # Clip forecast to reasonable bounds
            future_forecast_clipped = np.clip(future_forecast, lower_bound, upper_bound)
            
            print(f"\nFuture Forecast (CAPPED to reasonable bounds):")
            for i, value in enumerate(future_forecast_clipped, 1):
                print(f"  Step {i}: ${value:.2f}")
            
            return future_forecast_clipped
        else:
            print(f"Future Forecast (next {steps} periods):")
            for i, value in enumerate(future_forecast, 1):
                print(f"  Step {i}: ${value:.2f}")
            
            return future_forecast
    
    def residual_analysis(self):
        """
        Comprehensive residual diagnostics
        """
        print("\n" + "=" * 60)
        print("ARIMA - RESIDUAL ANALYSIS")
        print("=" * 60)
        
        residuals = self.fitted_model.resid
        
        # 1. Normality test (Jarque-Bera)
        jb_stat, jb_pvalue = stats.jarque_bera(residuals)
        print(f"\nJarque-Bera Test (Normality):")
        print(f"  Statistic: {jb_stat:.4f}")
        print(f"  p-value: {jb_pvalue:.4f}")
        print(f"  Residuals are {'NOT ' if jb_pvalue < 0.05 else ''}normally distributed (α=0.05)")
        
        # 2. Shapiro-Wilk test
        sw_stat, sw_pvalue = stats.shapiro(residuals)
        print(f"\nShapiro-Wilk Test (Normality):")
        print(f"  Statistic: {sw_stat:.4f}")
        print(f"  p-value: {sw_pvalue:.4f}")
        
        # 3. Ljung-Box test (Autocorrelation)
        lb_test = acorr_ljungbox(residuals, lags=10, return_df=True)
        print(f"\nLjung-Box Test (Autocorrelation):")
        print(f"  Lag 10 p-value: {lb_test['lb_pvalue'].iloc[-1]:.4f}")
        print(f"  Residuals {'have' if lb_test['lb_pvalue'].iloc[-1] < 0.05 else 'do NOT have'} significant autocorrelation (α=0.05)")
        
        # 4. Mean and variance
        print(f"\nResidual Statistics:")
        print(f"  Mean: {residuals.mean():.6f} (should be ≈ 0)")
        print(f"  Std Dev: {residuals.std():.2f}")
        print(f"  Skewness: {residuals.skew():.4f}")
        print(f"  Kurtosis: {residuals.kurtosis():.4f}")
        
        # 5. Check for heteroskedasticity (visual inspection)
        print(f"\nResidual diagnostics plots generated.")
        
        diagnostics = {
            'JB_statistic': jb_stat,
            'JB_pvalue': jb_pvalue,
            'SW_statistic': sw_stat,
            'SW_pvalue': sw_pvalue,
            'LB_pvalue_lag10': lb_test['lb_pvalue'].iloc[-1],
            'mean': residuals.mean(),
            'std': residuals.std(),
            'skewness': residuals.skew(),
            'kurtosis': residuals.kurtosis()
        }
        
        return residuals, diagnostics
    
    def plot_results(self):
        """
        Plot predictions and residuals
        """
        # Plot predictions
        fig_pred = plot_predictions(self.train, self.test, self.predictions, 
                                    "ARIMA", self.forecast[-5:] if self.forecast is not None else None)
        fig_pred.write_html('outputs/arima_predictions.html')
        
        # Plot residuals
        residuals = self.fitted_model.resid
        fig_resid = plot_residuals(residuals, "ARIMA")
        fig_resid.write_html('outputs/arima_residuals.html')
        
        print("\nPlots saved:")
        print("  - outputs/arima_predictions.html")
        print("  - outputs/arima_residuals.html")
        
        return fig_pred, fig_resid


def main():
    """
    Main function to run ARIMA model
    """
    print("=" * 60)
    print("ARIMA MODEL ANALYSIS")
    print("=" * 60)
    
    # Load data
    train = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
    test = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
    
    train = train.squeeze()
    test = test.squeeze()
    
    # Initialize and fit model
    arima = ARIMAModel(train, test)
    arima.find_best_order()
    arima.fit()
    
    # Make predictions
    predictions, metrics = arima.predict()
    
    # Residual analysis
    residuals, diagnostics = arima.residual_analysis()
    
    # Forecast future
    future_forecast = arima.forecast_future(steps=5)
    
    # Plot results
    arima.plot_results()
    
    # Save results
    results = {
        'model': 'ARIMA',
        'order': arima.best_order,
        'metrics': metrics,
        'diagnostics': diagnostics,
        'predictions': predictions,
        'forecast': future_forecast
    }
    
    import pickle
    with open('models/arima_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print("\n" + "=" * 60)
    print("ARIMA ANALYSIS COMPLETE")
    print("=" * 60)
    
    return arima, results


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    arima, results = main()
