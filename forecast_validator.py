"""
Forecast Validation Utility
Adds sanity checks to prevent unrealistic predictions
"""
import numpy as np

def validate_forecast(forecast, train_data, max_deviation_pct=20, clip=True):
    """
    Validate and optionally clip forecasts to reasonable bounds
    
    Parameters:
    -----------
    forecast : array-like
        Forecasted values
    train_data : array-like
        Historical training data
    max_deviation_pct : float
        Maximum percentage deviation from last known value (default: 20%)
    clip : bool
        Whether to clip forecasts to bounds or just flag them
    
    Returns:
    --------
    validated_forecast : array-like
        Validated (and possibly clipped) forecast
    is_realistic : bool
        Whether forecast is within reasonable bounds
    """
    last_value = train_data.iloc[-1] if hasattr(train_data, 'iloc') else train_data[-1]
    
    # Calculate bounds based on last known value
    lower_bound = last_value * (1 - max_deviation_pct/100)
    upper_bound = last_value * (1 + max_deviation_pct/100)
    
    # Check if forecast is realistic
    is_realistic = np.all((forecast >= lower_bound) & (forecast <= upper_bound))
    
    if clip and not is_realistic:
        # Clip forecast to bounds
        validated_forecast = np.clip(forecast, lower_bound, upper_bound)
        return validated_forecast, False
    else:
        return forecast, is_realistic


def adaptive_forecast_bounds(train_data, test_data, forecast_horizon=5, confidence_level=0.95):
    """
    Calculate adaptive bounds based on historical volatility
    
    Parameters:
    -----------
    train_data : array-like
        Historical training data
    test_data : array-like
        Test data for validation
    forecast_horizon : int
        Number of steps ahead
    confidence_level : float
        Confidence level for bounds (default: 0.95)
    
    Returns:
    --------
    lower_bound, upper_bound : tuple
        Adaptive bounds for forecast
    """
    # Calculate historical returns volatility
    returns = train_data.pct_change().dropna() if hasattr(train_data, 'pct_change') else \
              np.diff(train_data) / train_data[:-1]
    
    volatility = np.std(returns)
    
    # Last known value
    last_value = train_data.iloc[-1] if hasattr(train_data, 'iloc') else train_data[-1]
    
    # Calculate bounds using volatility
    # Assume random walk with drift
    z_score = 1.96 if confidence_level == 0.95 else 2.58  # 95% or 99% confidence
    
    max_change = z_score * volatility * np.sqrt(forecast_horizon)
    
    lower_bound = last_value * (1 - max_change)
    upper_bound = last_value * (1 + max_change)
    
    return lower_bound, upper_bound
