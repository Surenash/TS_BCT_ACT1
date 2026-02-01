"""
ARCH/GARCH Models for BCT Volatility Analysis
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from arch import arch_model
from statsmodels.stats.diagnostic import het_arch
from scipy import stats
import matplotlib.pyplot as plt

from utils import calculate_metrics, plot_residuals


class ARCHGARCHModels:
    """
    ARCH and GARCH models for volatility modeling
    """
    
    def __init__(self, train_data, test_data):
        """
        Initialize ARCH/GARCH models
        Note: These models work on returns, not prices
        """
        self.train = train_data
        self.test = test_data
        
        # Calculate returns
        self.train_returns = self.train.pct_change().dropna() * 100  # Percentage returns
        self.test_returns = self.test.pct_change().dropna() * 100
        
        self.models = {}
        self.results = {}
        
    def test_arch_effect(self):
        """
        Test for ARCH effects in the returns
        """
        print("=" * 60)
        print("TESTING FOR ARCH EFFECTS")
        print("=" * 60)
        
        # Engle's ARCH test
        arch_test = het_arch(self.train_returns, nlags=10)
        
        print(f"\nEngle's ARCH Test:")
        print(f"  LM Statistic: {arch_test[0]:.4f}")
        print(f"  p-value: {arch_test[1]:.4f}")
        print(f"  F-statistic: {arch_test[2]:.4f}")
        print(f"  F p-value: {arch_test[3]:.4f}")
        
        if arch_test[1] < 0.05:
            print(f"\n✓ ARCH effects detected (p < 0.05)")
            print("  Volatility clustering is present - ARCH/GARCH models are appropriate")
        else:
            print(f"\n✗ No ARCH effects detected (p >= 0.05)")
            print("  ARCH/GARCH models may not be necessary")
        
        return arch_test
    
    def fit_arch(self, p=1):
        """
        Fit ARCH(p) model
        """
        print("\n" + "=" * 60)
        print(f"FITTING ARCH({p}) MODEL")
        print("=" * 60)
        
        # Fit ARCH model
        model = arch_model(self.train_returns, vol='ARCH', p=p, rescale=False)
        fitted_model = model.fit(disp='off')
        
        print(fitted_model.summary())
        
        # Forecast volatility for test period
        forecasts = fitted_model.forecast(horizon=len(self.test_returns), reindex=False)
        predicted_volatility = np.sqrt(forecasts.variance.values[-1, :])
        
        self.models['arch'] = fitted_model
        self.results['arch'] = {
            'model': f'ARCH({p})',
            'fitted_model': fitted_model,
            'predicted_volatility': predicted_volatility,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'loglikelihood': fitted_model.loglikelihood
        }
        
        print(f"\nModel Information:")
        print(f"  AIC: {fitted_model.aic:.2f}")
        print(f"  BIC: {fitted_model.bic:.2f}")
        print(f"  Log-Likelihood: {fitted_model.loglikelihood:.2f}")
        
        return fitted_model
    
    def fit_garch(self, p=1, q=1):
        """
        Fit GARCH(p, q) model
        """
        print("\n" + "=" * 60)
        print(f"FITTING GARCH({p},{q}) MODEL")
        print("=" * 60)
        
        # Fit GARCH model
        model = arch_model(self.train_returns, vol='GARCH', p=p, q=q, rescale=False)
        fitted_model = model.fit(disp='off')
        
        print(fitted_model.summary())
        
        # Forecast volatility for test period
        forecasts = fitted_model.forecast(horizon=len(self.test_returns), reindex=False)
        predicted_volatility = np.sqrt(forecasts.variance.values[-1, :])
        
        self.models['garch'] = fitted_model
        self.results['garch'] = {
            'model': f'GARCH({p},{q})',
            'fitted_model': fitted_model,
            'predicted_volatility': predicted_volatility,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'loglikelihood': fitted_model.loglikelihood
        }
        
        print(f"\nModel Information:")
        print(f"  AIC: {fitted_model.aic:.2f}")
        print(f"  BIC: {fitted_model.bic:.2f}")
        print(f"  Log-Likelihood: {fitted_model.loglikelihood:.2f}")
        
        return fitted_model
    
    def fit_egarch(self, p=1, q=1):
        """
        Fit EGARCH(p, q) model (captures asymmetry)
        """
        print("\n" + "=" * 60)
        print(f"FITTING EGARCH({p},{q}) MODEL")
        print("=" * 60)
        
        # Fit EGARCH model
        model = arch_model(self.train_returns, vol='EGARCH', p=p, q=q, rescale=False)
        fitted_model = model.fit(disp='off')
        
        print(fitted_model.summary())
        
        # Forecast volatility for test period
        forecasts = fitted_model.forecast(horizon=len(self.test_returns), reindex=False)
        predicted_volatility = np.sqrt(forecasts.variance.values[-1, :])
        
        self.models['egarch'] = fitted_model
        self.results['egarch'] = {
            'model': f'EGARCH({p},{q})',
            'fitted_model': fitted_model,
            'predicted_volatility': predicted_volatility,
            'aic': fitted_model.aic,
            'bic': fitted_model.bic,
            'loglikelihood': fitted_model.loglikelihood
        }
        
        print(f"\nModel Information:")
        print(f"  AIC: {fitted_model.aic:.2f}")
        print(f"  BIC: {fitted_model.bic:.2f}")
        print(f"  Log-Likelihood: {fitted_model.loglikelihood:.2f}")
        
        return fitted_model
    
    def residual_analysis(self, model_name):
        """
        Residual analysis for volatility models
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return None, None
        
        print("\n" + "=" * 60)
        print(f"{model_name.upper()} - RESIDUAL ANALYSIS")
        print("=" * 60)
        
        fitted_model = self.models[model_name]
        std_residuals = fitted_model.std_resid
        
        # 1. Normality test
        jb_stat, jb_pvalue = stats.jarque_bera(std_residuals)
        print(f"\nJarque-Bera Test (Normality):")
        print(f"  Statistic: {jb_stat:.4f}")
        print(f"  p-value: {jb_pvalue:.4f}")
        
        # 2. Test for remaining ARCH effects
        arch_test = het_arch(std_residuals, nlags=10)
        print(f"\nARCH Test on Standardized Residuals:")
        print(f"  LM p-value: {arch_test[1]:.4f}")
        print(f"  {'No remaining ARCH effects' if arch_test[1] > 0.05 else 'ARCH effects still present'}")
        
        # 3. Residual statistics
        print(f"\nStandardized Residual Statistics:")
        print(f"  Mean: {std_residuals.mean():.6f}")
        print(f"  Std Dev: {std_residuals.std():.4f}")
        print(f"  Skewness: {std_residuals.skew():.4f}")
        print(f"  Kurtosis: {std_residuals.kurtosis():.4f}")
        
        diagnostics = {
            'JB_statistic': jb_stat,
            'JB_pvalue': jb_pvalue,
            'ARCH_test_pvalue': arch_test[1],
            'mean': std_residuals.mean(),
            'std': std_residuals.std(),
            'skewness': std_residuals.skew(),
            'kurtosis': std_residuals.kurtosis()
        }
        
        self.results[model_name]['diagnostics'] = diagnostics
        
        return std_residuals, diagnostics
    
    def plot_volatility(self, model_name):
        """
        Plot conditional volatility
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return
        
        fitted_model = self.models[model_name]
        
        # Create figure
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # 1. Returns
        self.train_returns.plot(ax=axes[0], color='blue', alpha=0.7)
        axes[0].set_title(f'{model_name.upper()} - Returns')
        axes[0].set_ylabel('Returns (%)')
        axes[0].grid(True)
        
        # 2. Conditional Volatility
        fitted_model.conditional_volatility.plot(ax=axes[1], color='red')
        axes[1].set_title('Conditional Volatility')
        axes[1].set_ylabel('Volatility')
        axes[1].grid(True)
        
        # 3. Standardized Residuals
        fitted_model.std_resid.plot(ax=axes[2], color='green', alpha=0.7)
        axes[2].set_title('Standardized Residuals')
        axes[2].set_ylabel('Std. Residuals')
        axes[2].set_xlabel('Date')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'outputs/{model_name}_volatility.png', dpi=300, bbox_inches='tight')
        print(f"\nVolatility plot saved to 'outputs/{model_name}_volatility.png'")
        
        # Also create residual diagnostic plot
        fig_resid = plot_residuals(fitted_model.std_resid, model_name.upper())
        fig_resid.write_html(f'outputs/{model_name}_residuals.html')
        
        return fig
    
    def compare_models(self):
        """
        Compare all fitted models
        """
        print("\n" + "=" * 60)
        print("MODEL COMPARISON (ARCH/GARCH)")
        print("=" * 60)
        
        comparison_df = pd.DataFrame({
            'Model': [self.results[m]['model'] for m in self.models.keys()],
            'AIC': [self.results[m]['aic'] for m in self.models.keys()],
            'BIC': [self.results[m]['bic'] for m in self.models.keys()],
            'Log-Likelihood': [self.results[m]['loglikelihood'] for m in self.models.keys()]
        })
        
        print("\n", comparison_df.to_string(index=False))
        
        # Find best model by AIC
        best_model_idx = comparison_df['AIC'].idxmin()
        best_model_name = list(self.models.keys())[best_model_idx]
        
        print(f"\n✓ Best model by AIC: {self.results[best_model_name]['model']}")
        
        return comparison_df, best_model_name


def main():
    """
    Main function to run ARCH/GARCH analysis
    """
    print("=" * 60)
    print("ARCH/GARCH VOLATILITY MODELS ANALYSIS")
    print("=" * 60)
    
    # Load data
    train = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
    test = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
    
    train = train.squeeze()
    test = test.squeeze()
    
    # Initialize
    volatility_models = ARCHGARCHModels(train, test)
    
    # Test for ARCH effects
    arch_test = volatility_models.test_arch_effect()
    
    # Fit models
    volatility_models.fit_arch(p=1)
    volatility_models.fit_garch(p=1, q=1)
    volatility_models.fit_egarch(p=1, q=1)
    
    # Residual analysis
    for model_name in volatility_models.models.keys():
        volatility_models.residual_analysis(model_name)
        volatility_models.plot_volatility(model_name)
    
    # Compare models
    comparison, best_model = volatility_models.compare_models()
    
    # Save results
    import pickle
    with open('models/arch_garch_results.pkl', 'wb') as f:
        pickle.dump(volatility_models.results, f)
    
    print("\n" + "=" * 60)
    print("ARCH/GARCH ANALYSIS COMPLETE")
    print("=" * 60)
    print("\nNote: ARCH/GARCH models predict volatility, not prices.")
    print("These models complement price forecasting models.")
    
    return volatility_models


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    
    volatility_models = main()
