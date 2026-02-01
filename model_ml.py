"""
Machine Learning Models for BCT Time Series Forecasting
Features: Random Forest and XGBoost (if available)
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor

# Make XGBoost optional
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception as e:
    print(f"⚠️  XGBoost not available: {e}")
    print("   Continuing with Random Forest only.")
    XGBOOST_AVAILABLE = False

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from utils import calculate_metrics, create_lagged_features, plot_predictions


class MLModels:
    """
    Machine Learning models for time series forecasting
    """
    
    def __init__(self, train_data, test_data, n_lags=10):
        """
        Initialize ML models
        
        Parameters:
        -----------
        n_lags : int
            Number of lagged features to create
        """
        self.train = train_data
        self.test = test_data
        self.n_lags = n_lags
        
        # Prepare features
        self.prepare_features()
        
        self.models = {}
        self.results = {}
        
    def prepare_features(self):
        """
        Create lagged features for ML models
        """
        print("=" * 60)
        print("FEATURE ENGINEERING")
        print("=" * 60)
        
        # Combine train and test for feature creation
        full_data = pd.concat([self.train, self.test])
        
        # Create lagged features
        feature_df = create_lagged_features(full_data, n_lags=self.n_lags)
        
        print(f"\nFeatures created:")
        print(f"  Total features: {feature_df.shape[1] - 1}")
        print(f"  Feature names: {[col for col in feature_df.columns if col != 'value']}")
        
        # Split back into train and test
        train_size = len(self.train)
        
        self.X_train = feature_df.iloc[:train_size - self.n_lags - 1].drop('value', axis=1)
        self.y_train = feature_df.iloc[:train_size - self.n_lags - 1]['value']
        
        self.X_test = feature_df.iloc[train_size - self.n_lags - 1:].drop('value', axis=1)
        self.y_test = feature_df.iloc[train_size - self.n_lags - 1:]['value']
        
        # Align with original test data
        self.y_test = self.y_test.iloc[:len(self.test)]
        self.X_test = self.X_test.iloc[:len(self.test)]
        
        print(f"\nData split:")
        print(f"  Training samples: {len(self.X_train)}")
        print(f"  Testing samples: {len(self.X_test)}")
        
        # Standardize features
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
    def fit_random_forest(self, tune_hyperparameters=True):
        """
        Fit Random Forest model with optional hyperparameter tuning
        """
        print("\n" + "=" * 60)
        print("RANDOM FOREST MODEL")
        print("=" * 60)
        
        if tune_hyperparameters:
            print("\nTuning hyperparameters with Time Series Cross-Validation...")
            
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            
            # Grid search
            rf = RandomForestRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=tscv, scoring='neg_mean_squared_error',
                verbose=1, n_jobs=-1
            )
            grid_search.fit(self.X_train_scaled, self.y_train)
            
            best_params = grid_search.best_params_
            print(f"\nBest parameters: {best_params}")
            
            # Fit with best parameters
            model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
        else:
            model = RandomForestRegressor(
                n_estimators=200, max_depth=20, random_state=42, n_jobs=-1
            )
        
        print("\nTraining Random Forest...")
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        predictions = model.predict(self.X_test_scaled)
        
        # Metrics
        metrics = calculate_metrics(self.y_test.values, predictions, "Random Forest")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        self.models['random_forest'] = model
        self.results['random_forest'] = {
            'model': 'Random Forest',
            'predictions': predictions,
            'metrics': metrics,
            'feature_importance': feature_importance
        }
        
        return model, predictions, metrics
    
    def fit_xgboost(self, tune_hyperparameters=True):
        """
        Fit XGBoost model with optional hyperparameter tuning
        """
        print("\n" + "=" * 60)
        print("XGBOOST MODEL")
        print("=" * 60)
        
        if tune_hyperparameters:
            print("\nTuning hyperparameters with Time Series Cross-Validation...")
            
            # Define parameter grid
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [5, 10],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0]
            }
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            
            # Grid search
            xgb = XGBRegressor(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                xgb, param_grid, cv=tscv, scoring='neg_mean_squared_error',
                verbose=1, n_jobs=-1
            )
            grid_search.fit(self.X_train_scaled, self.y_train)
            
            best_params = grid_search.best_params_
            print(f"\nBest parameters: {best_params}")
            
            # Fit with best parameters
            model = XGBRegressor(**best_params, random_state=42, n_jobs=-1)
        else:
            model = XGBRegressor(
                n_estimators=200, max_depth=10, learning_rate=0.1,
                random_state=42, n_jobs=-1
            )
        
        print("\nTraining XGBoost...")
        model.fit(self.X_train_scaled, self.y_train)
        
        # Predictions
        predictions = model.predict(self.X_test_scaled)
        
        # Metrics
        metrics = calculate_metrics(self.y_test.values, predictions, "XGBoost")
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        self.models['xgboost'] = model
        self.results['xgboost'] = {
            'model': 'XGBoost',
            'predictions': predictions,
            'metrics': metrics,
            'feature_importance': feature_importance
        }
        
        return model, predictions, metrics
    
    def forecast_future(self, model_name, steps=5):
        """
        Multi-step ahead forecasting (recursive strategy)
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return None
        
        print(f"\n{model_name.upper()} - Forecasting {steps} steps ahead...")
        
        model = self.models[model_name]
        
        # Start with the last known values
        last_values = self.test.values[-self.n_lags:]
        forecast = []
        
        for step in range(steps):
            # Create features for next prediction
            features = []
            
            # Lagged values
            for i in range(1, self.n_lags + 1):
                if i <= len(last_values):
                    features.append(last_values[-i])
                else:
                    features.append(forecast[-i + len(last_values)])
            
            # Add placeholders for other features (rolling stats, returns)
            # Simplified: use last known values
            rolling_mean_7 = np.mean(last_values[-7:]) if len(last_values) >= 7 else last_values[-1]
            rolling_std_7 = np.std(last_values[-7:]) if len(last_values) >= 7 else 0
            rolling_mean_30 = np.mean(last_values[-30:]) if len(last_values) >= 30 else last_values[-1]
            rolling_std_30 = np.std(last_values[-30:]) if len(last_values) >= 30 else 0
            return_1 = (last_values[-1] - last_values[-2]) / last_values[-2] if len(last_values) >= 2 else 0
            return_7 = (last_values[-1] - last_values[-7]) / last_values[-7] if len(last_values) >= 7 else 0
            
            features.extend([rolling_mean_7, rolling_std_7, rolling_mean_30, rolling_std_30, return_1, return_7])
            
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Predict
            next_value = model.predict(features_scaled)[0]
            forecast.append(next_value)
            
            # Update last_values
            last_values = np.append(last_values, next_value)[-self.n_lags:]
        
        forecast = np.array(forecast)
        
        print(f"Future Forecast (next {steps} periods):")
        for i, value in enumerate(forecast, 1):
            print(f"  Step {i}: ${value:.2f}")
        
        self.results[model_name]['forecast'] = forecast
        
        return forecast
    
    def plot_results(self, model_name):
        """
        Plot predictions
        """
        if model_name not in self.models:
            return
        
        predictions = self.results[model_name]['predictions']
        forecast = self.results[model_name].get('forecast', None)
        
        # Create aligned test series for plotting
        test_aligned = self.test.iloc[:len(predictions)]
        train_aligned = self.train
        
        fig = plot_predictions(train_aligned, test_aligned, predictions,
                              self.results[model_name]['model'], forecast)
        fig.write_html(f'outputs/{model_name}_predictions.html')
        
        # Feature importance plot
        if 'feature_importance' in self.results[model_name]:
            fi = self.results[model_name]['feature_importance'].head(15)
            
            plt.figure(figsize=(10, 6))
            plt.barh(fi['feature'], fi['importance'])
            plt.xlabel('Importance')
            plt.title(f'{self.results[model_name]["model"]} - Feature Importance')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f'outputs/{model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
            print(f"\nPlots saved for {model_name}")


def main():
    """
    Main function to run ML models
    """
    print("=" * 60)
    print("MACHINE LEARNING MODELS ANALYSIS")
    print("=" * 60)
    
    # Load data
    train = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
    test = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
    
    train = train.squeeze()
    test = test.squeeze()
    
    # Initialize
    ml_models = MLModels(train, test, n_lags=10)
    
    # Fit models
    ml_models.fit_random_forest(tune_hyperparameters=False)  # Set True for better results but slower
    
    # Only fit XGBoost if available
    if XGBOOST_AVAILABLE:
        ml_models.fit_xgboost(tune_hyperparameters=False)
    else:
        print("\n⚠️  Skipping XGBoost (not available)")
    
    # Forecast future
    for model_name in ml_models.models.keys():
        ml_models.forecast_future(model_name, steps=5)
        ml_models.plot_results(model_name)
    
    # Save results
    import pickle
    with open('models/ml_results.pkl', 'wb') as f:
        pickle.dump(ml_models.results, f)
    
    print("\n" + "=" * 60)
    print("MACHINE LEARNING ANALYSIS COMPLETE")
    print("=" * 60)
    
    return ml_models


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    ml_models = main()
