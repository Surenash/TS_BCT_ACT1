"""
Deep Learning Models (LSTM/GRU) for BCT Time Series Forecasting
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from utils import calculate_metrics, plot_predictions


class DeepLearningModels:
    """
    Deep Learning models for time series forecasting
    """
    
    def __init__(self, train_data, test_data, lookback=60):
        """
        Initialize DL models
        
        Parameters:
        -----------
        lookback : int
            Number of previous time steps to use as input features
        """
        self.train = train_data
        self.test = test_data
        self.lookback = lookback
        
        # Prepare data
        self.prepare_data()
        
        self.models = {}
        self.results = {}
        
        # Set random seeds for reproducibility
        np.random.seed(42)
        tf.random.set_seed(42)
    
    def prepare_data(self):
        """
        Prepare data for deep learning models
        """
        print("=" * 60)
        print("DATA PREPARATION FOR DEEP LEARNING")
        print("=" * 60)
        
        # Combine train and test
        full_data = pd.concat([self.train, self.test])
        
        # Scale data to [0, 1]
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = self.scaler.fit_transform(full_data.values.reshape(-1, 1))
        
        # Create sequences
        X, y = [], []
        for i in range(self.lookback, len(scaled_data)):
            X.append(scaled_data[i-self.lookback:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Reshape for LSTM [samples, time steps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Split into train and test
        train_size = len(self.train) - self.lookback
        
        self.X_train = X[:train_size]
        self.y_train = y[:train_size]
        self.X_test = X[train_size:]
        self.y_test = y[train_size:]
        
        print(f"\nData prepared:")
        print(f"  Lookback window: {self.lookback}")
        print(f"  Training samples: {len(self.X_train)}")
        print(f"  Testing samples: {len(self.X_test)}")
        print(f"  Input shape: {self.X_train.shape}")
    
    def build_lstm_model(self, units=[64, 32], dropout=0.2):
        """
        Build stacked LSTM model
        """
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(units=units[0], return_sequences=True, 
                      input_shape=(self.lookback, 1)))
        model.add(Dropout(dropout))
        
        # Additional LSTM layers
        for i in range(1, len(units)):
            return_seq = i < len(units) - 1
            model.add(LSTM(units=units[i], return_sequences=return_seq))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def build_gru_model(self, units=[64, 32], dropout=0.2):
        """
        Build stacked GRU model
        """
        model = Sequential()
        
        # First GRU layer
        model.add(GRU(units=units[0], return_sequences=True,
                     input_shape=(self.lookback, 1)))
        model.add(Dropout(dropout))
        
        # Additional GRU layers
        for i in range(1, len(units)):
            return_seq = i < len(units) - 1
            model.add(GRU(units=units[i], return_sequences=return_seq))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def build_bidirectional_lstm(self, units=[64, 32], dropout=0.2):
        """
        Build Bidirectional LSTM model
        """
        model = Sequential()
        
        # Bidirectional LSTM layers
        model.add(Bidirectional(LSTM(units=units[0], return_sequences=True),
                               input_shape=(self.lookback, 1)))
        model.add(Dropout(dropout))
        
        for i in range(1, len(units)):
            return_seq = i < len(units) - 1
            model.add(Bidirectional(LSTM(units=units[i], return_sequences=return_seq)))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        return model
    
    def train_model(self, model, model_name, epochs=100, batch_size=32):
        """
        Train deep learning model
        """
        print(f"\n{'=' * 60}")
        print(f"TRAINING {model_name.upper()}")
        print("=" * 60)
        
        print(f"\nModel Architecture:")
        model.summary()
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        # Train model
        print(f"\nTraining...")
        history = model.fit(
            self.X_train, self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        # Predictions
        predictions_scaled = model.predict(self.X_test, verbose=0)
        predictions = self.scaler.inverse_transform(predictions_scaled)
        
        # Inverse transform y_test for metrics
        y_test_actual = self.scaler.inverse_transform(self.y_test.reshape(-1, 1))
        
        # Align with test data
        test_aligned = self.test.iloc[self.lookback:]
        predictions = predictions.flatten()[:len(test_aligned)]
        
        # Metrics
        metrics = calculate_metrics(test_aligned.values, predictions, model_name)
        
        print("\nModel Performance:")
        print(f"  RMSE: {metrics['RMSE']:.2f}")
        print(f"  MAE: {metrics['MAE']:.2f}")
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
        print(f"  R²: {metrics['R²']:.4f}")
        
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model_name,
            'predictions': predictions,
            'metrics': metrics,
            'history': history.history
        }
        
        return model, predictions, metrics, history
    
    def fit_lstm(self, epochs=100):
        """
        Fit LSTM model
        """
        model = self.build_lstm_model(units=[64, 32], dropout=0.2)
        return self.train_model(model, 'LSTM', epochs=epochs)
    
    def fit_gru(self, epochs=100):
        """
        Fit GRU model
        """
        model = self.build_gru_model(units=[64, 32], dropout=0.2)
        return self.train_model(model, 'GRU', epochs=epochs)
    
    def fit_bidirectional_lstm(self, epochs=100):
        """
        Fit Bidirectional LSTM model
        """
        model = self.build_bidirectional_lstm(units=[64, 32], dropout=0.2)
        return self.train_model(model, 'Bi-LSTM', epochs=epochs)
    
    def forecast_future(self, model_name, steps=5):
        """
        Multi-step ahead forecasting
        """
        if model_name not in self.models:
            print(f"Model {model_name} not fitted yet!")
            return None
        
        print(f"\n{model_name.upper()} - Forecasting {steps} steps ahead...")
        
        model = self.models[model_name]
        
        # Start with the last lookback window from test data
        last_sequence = self.scaler.transform(
            self.test.values[-self.lookback:].reshape(-1, 1)
        )
        last_sequence = last_sequence.reshape(1, self.lookback, 1)
        
        forecast = []
        
        for _ in range(steps):
            # Predict next value
            next_pred = model.predict(last_sequence, verbose=0)[0, 0]
            forecast.append(next_pred)
            
            # Update sequence
            last_sequence = np.append(last_sequence[:, 1:, :], 
                                     [[[next_pred]]], axis=1)
        
        # Inverse transform
        forecast = self.scaler.inverse_transform(np.array(forecast).reshape(-1, 1))
        forecast = forecast.flatten()
        
        print(f"Future Forecast (next {steps} periods):")
        for i, value in enumerate(forecast, 1):
            print(f"  Step {i}: ${value:.2f}")
        
        self.results[model_name]['forecast'] = forecast
        
        return forecast
    
    def plot_results(self, model_name):
        """
        Plot training history and predictions
        """
        if model_name not in self.models:
            return
        
        # 1. Training history
        history = self.results[model_name]['history']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(history['loss'], label='Training Loss')
        axes[0].plot(history['val_loss'], label='Validation Loss')
        axes[0].set_title(f'{model_name} - Training History')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(True)
        
        # MAE
        axes[1].plot(history['mae'], label='Training MAE')
        axes[1].plot(history['val_mae'], label='Validation MAE')
        axes[1].set_title(f'{model_name} - MAE History')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'outputs/{model_name.lower()}_training_history.png', 
                   dpi=300, bbox_inches='tight')
        
        # 2. Predictions
        predictions = self.results[model_name]['predictions']
        forecast = self.results[model_name].get('forecast', None)
        
        test_aligned = self.test.iloc[self.lookback:self.lookback + len(predictions)]
        train_aligned = self.train
        
        fig = plot_predictions(train_aligned, test_aligned, predictions,
                              model_name, forecast)
        fig.write_html(f'outputs/{model_name.lower()}_predictions.html')
        
        print(f"\nPlots saved for {model_name}")


def main():
    """
    Main function to run Deep Learning models
    """
    print("=" * 60)
    print("DEEP LEARNING MODELS ANALYSIS")
    print("=" * 60)
    
    # Load data
    train = pd.read_csv('data/train_data.csv', index_col=0, parse_dates=True)
    test = pd.read_csv('data/test_data.csv', index_col=0, parse_dates=True)
    
    train = train.squeeze()
    test = test.squeeze()
    
    # Initialize
    dl_models = DeepLearningModels(train, test, lookback=60)
    
    # Fit models (using fewer epochs for demo - increase for better results)
    dl_models.fit_lstm(epochs=50)
    dl_models.fit_gru(epochs=50)
    dl_models.fit_bidirectional_lstm(epochs=50)
    
    # Forecast future
    for model_name in dl_models.models.keys():
        dl_models.forecast_future(model_name, steps=5)
        dl_models.plot_results(model_name)
    
    # Save results
    import pickle
    # Don't save the keras models directly, just the results
    results_to_save = {}
    for key, value in dl_models.results.items():
        results_to_save[key] = {
            'model': value['model'],
            'predictions': value['predictions'],
            'metrics': value['metrics'],
            'forecast': value.get('forecast', None)
        }
    
    with open('models/dl_results.pkl', 'wb') as f:
        pickle.dump(results_to_save, f)
    
    # Save models separately
    for model_name, model in dl_models.models.items():
        model.save(f'models/{model_name.lower()}_model.h5')
    
    print("\n" + "=" * 60)
    print("DEEP LEARNING ANALYSIS COMPLETE")
    print("=" * 60)
    
    return dl_models


if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    dl_models = main()
