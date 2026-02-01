"""
Data Collection and Preparation for BCT Time Series Analysis
"""
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
warnings.filterwarnings('ignore')

from utils import check_stationarity, print_stationarity_report, plot_time_series


class BCTDataCollector:
    """
    Class to fetch and prepare BCT (Bitcoin) data for time series analysis
    """
    
    def __init__(self, ticker='BTC-USD', period='3y', interval='1d'):
        """
        Initialize data collector
        
        Parameters:
        -----------
        ticker : str
            Yahoo Finance ticker symbol (default: 'BTC-USD')
        period : str
            Time period to fetch (default: '3y' for 3 years)
        interval : str
            Data interval (default: '1d' for daily)
        """
        self.ticker = ticker
        self.period = period
        self.interval = interval
        self.data = None
        self.train = None
        self.test = None
        
    def fetch_data(self):
        """
        Fetch BTC data from Yahoo Finance
        """
        print(f"Fetching {self.ticker} data for period: {self.period}, interval: {self.interval}")
        
        # Download data
        btc = yf.download(self.ticker, period=self.period, interval=self.interval, progress=False)
        
        # Use closing price
        self.data = btc['Close'].copy()
        self.data.name = 'BTC_Close'
        
        print(f"Data fetched successfully!")
        print(f"Date range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
        print(f"Total observations: {len(self.data)}")
        print(f"\nData summary:")
        print(self.data.describe())
        
        return self.data
    
    def clean_data(self):
        """
        Clean and preprocess the data
        """
        print("\n" + "="*60)
        print("DATA CLEANING")
        print("="*60)
        
        # Check for missing values
        missing = self.data.isnull().sum()
        print(f"Missing values: {missing}")
        
        if missing.any() if isinstance(missing, pd.Series) else missing > 0:
            # Forward fill missing values
            self.data = self.data.fillna(method='ffill')
            print("Missing values filled using forward fill")
        
        # Check for outliers using IQR method
        Q1 = self.data.quantile(0.25)
        Q3 = self.data.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 3 * IQR
        upper_bound = Q3 + 3 * IQR
        
        outliers = ((self.data < lower_bound) | (self.data > upper_bound)).sum()
        print(f"Outliers detected (3*IQR method): {outliers}")
        
        # We won't remove outliers for BTC as high volatility is expected
        print("Outliers retained (crypto volatility is natural)")
        
        return self.data
    
    def split_data(self, train_ratio=0.8):
        """
        Split data into training and testing sets
        """
        split_idx = int(len(self.data) * train_ratio)
        self.train = self.data[:split_idx]
        self.test = self.data[split_idx:]
        
        print(f"\n" + "="*60)
        print("DATA SPLIT")
        print("="*60)
        print(f"Training set: {len(self.train)} observations ({train_ratio*100}%)")
        print(f"  Date range: {self.train.index[0].date()} to {self.train.index[-1].date()}")
        print(f"Testing set: {len(self.test)} observations ({(1-train_ratio)*100}%)")
        print(f"  Date range: {self.test.index[0].date()} to {self.test.index[-1].date()}")
        
        return self.train, self.test
    
    def check_stationarity_analysis(self):
        """
        Perform stationarity analysis on the data
        """
        print(f"\n" + "="*60)
        print("STATIONARITY ANALYSIS - ORIGINAL SERIES")
        print("="*60)
        
        results, rolling_mean, rolling_std = check_stationarity(self.train)
        print_stationarity_report(results)
        
        # Create differenced series
        diff_series = self.train.diff().dropna()
        
        print(f"\n" + "="*60)
        print("STATIONARITY ANALYSIS - DIFFERENCED SERIES")
        print("="*60)
        
        results_diff, _, _ = check_stationarity(diff_series)
        print_stationarity_report(results_diff)
        
        return results, results_diff
    
    def decompose_series(self, model='multiplicative', period=30):
        """
        Decompose time series into trend, seasonal, and residual components
        """
        print(f"\n" + "="*60)
        print("TIME SERIES DECOMPOSITION")
        print("="*60)
        print(f"Model: {model}, Period: {period}")
        
        # Perform decomposition
        decomposition = seasonal_decompose(self.train, model=model, period=period)
        
        # Plot decomposition
        fig, axes = plt.subplots(4, 1, figsize=(14, 10))
        
        decomposition.observed.plot(ax=axes[0], color='blue')
        axes[0].set_ylabel('Observed')
        axes[0].set_title('Time Series Decomposition')
        axes[0].grid(True)
        
        decomposition.trend.plot(ax=axes[1], color='green')
        axes[1].set_ylabel('Trend')
        axes[1].grid(True)
        
        decomposition.seasonal.plot(ax=axes[2], color='orange')
        axes[2].set_ylabel('Seasonal')
        axes[2].grid(True)
        
        decomposition.resid.plot(ax=axes[3], color='red')
        axes[3].set_ylabel('Residual')
        axes[3].set_xlabel('Date')
        axes[3].grid(True)
        
        plt.tight_layout()
        plt.savefig('outputs/decomposition.png', dpi=300, bbox_inches='tight')
        print("Decomposition plot saved to 'outputs/decomposition.png'")
        
        return decomposition
    
    def exploratory_analysis(self):
        """
        Perform comprehensive exploratory data analysis
        """
        import os
        os.makedirs('outputs', exist_ok=True)
        
        print(f"\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Basic statistics
        print("\nDescriptive Statistics:")
        print(self.data.describe())
        
        # Plot time series
        fig = plot_time_series(self.data, 
                              title="BTC Closing Price Over Time",
                              ylabel="Price (USD)")
        fig.write_html('outputs/timeseries_plot.html')
        print("\nTime series plot saved to 'outputs/timeseries_plot.html'")
        
        # Calculate returns
        returns = self.data.pct_change().dropna()
        
        # Extract scalar values for statistics
        mean_val = returns.mean()
        std_val = returns.std()
        skew_val = returns.skew()
        kurt_val = returns.kurtosis()
        
        # Convert to float if Series (handles both scalar and Series returns)
        if hasattr(mean_val, 'item'):
            mean_val = mean_val.item()
        if hasattr(std_val, 'item'):
            std_val = std_val.item()
        if hasattr(skew_val, 'item'):
            skew_val = skew_val.item()
        if hasattr(kurt_val, 'item'):
            kurt_val = kurt_val.item()
        
        print(f"\nReturns Statistics:")
        print(f"  Mean: {mean_val:.6f}")
        print(f"  Std Dev: {std_val:.6f}")
        print(f"  Skewness: {skew_val:.6f}")
        print(f"  Kurtosis: {kurt_val:.6f}")
        
        # Plot returns distribution
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        returns.plot(ax=axes[0], color='blue', alpha=0.7)
        axes[0].set_title('BTC Daily Returns')
        axes[0].set_ylabel('Returns')
        axes[0].grid(True)
        
        returns.hist(bins=50, ax=axes[1], color='skyblue', edgecolor='black')
        axes[1].set_title('Distribution of Returns')
        axes[1].set_xlabel('Returns')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('outputs/returns_analysis.png', dpi=300, bbox_inches='tight')
        print("Returns analysis plot saved to 'outputs/returns_analysis.png'")
        
        # ACF and PACF plots
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        plot_acf(self.train, lags=40, ax=axes[0])
        axes[0].set_title('Autocorrelation Function (ACF)')
        
        plot_pacf(self.train, lags=40, ax=axes[1])
        axes[1].set_title('Partial Autocorrelation Function (PACF)')
        
        plt.tight_layout()
        plt.savefig('outputs/acf_pacf.png', dpi=300, bbox_inches='tight')
        print("ACF/PACF plots saved to 'outputs/acf_pacf.png'")
        
        return returns


def main():
    """
    Main function to run data collection and preparation
    """
    print("="*60)
    print("BCT TIME SERIES DATA PREPARATION")
    print("="*60)
    
    # Initialize collector
    collector = BCTDataCollector(ticker='BTC-USD', period='3y', interval='1d')
    
    # Fetch data
    data = collector.fetch_data()
    
    # Clean data
    data = collector.clean_data()
    
    # Split data
    train, test = collector.split_data(train_ratio=0.8)
    
    # Exploratory analysis
    returns = collector.exploratory_analysis()
    
    # Stationarity analysis
    stationarity_results = collector.check_stationarity_analysis()
    
    # Decomposition
    decomposition = collector.decompose_series(model='multiplicative', period=30)
    
    # Save data
    data.to_csv('data/btc_data.csv')
    train.to_csv('data/train_data.csv')
    test.to_csv('data/test_data.csv')
    
    print(f"\n" + "="*60)
    print("DATA PREPARATION COMPLETE")
    print("="*60)
    print("Files saved:")
    print("  - data/btc_data.csv")
    print("  - data/train_data.csv")
    print("  - data/test_data.csv")
    print("\nOutput plots saved in 'outputs/' directory")
    
    return collector


if __name__ == "__main__":
    collector = main()
