"""
Model Evaluation and Comparison Module
Consolidates results from all models and selects the best one
"""
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ModelEvaluator:
    """
    Evaluate and compare all time series models
    """
    
    def __init__(self):
        """
        Initialize evaluator and load all results
        """
        self.results = {}
        self.load_all_results()
        
    def load_all_results(self):
        """
        Load results from all model files
        """
        print("=" * 60)
        print("LOADING ALL MODEL RESULTS")
        print("=" * 60)
        
        model_files = {
            'ARIMA': 'models/arima_results.pkl',
            'SARIMA': 'models/sarima_results.pkl',
            'Exponential_Smoothing': 'models/exponential_smoothing_results.pkl',
            'ARCH_GARCH': 'models/arch_garch_results.pkl',
            'ML': 'models/ml_results.pkl',
            'DL': 'models/dl_results.pkl'
        }
        
        for category, filepath in model_files.items():
            try:
                with open(filepath, 'rb') as f:
                    self.results[category] = pickle.load(f)
                print(f"✓ Loaded {category} results")
            except FileNotFoundError:
                print(f"✗ {category} results not found - run the model first")
            except Exception as e:
                print(f"✗ Error loading {category}: {e}")
        
        print("=" * 60)
    
    def create_comparison_table(self):
        """
        Create comprehensive comparison table for all models
        """
        print("\n" + "=" * 60)
        print("MODEL COMPARISON TABLE")
        print("=" * 60)
        
        comparison_data = []
        
        # ARIMA
        if 'ARIMA' in self.results:
            arima = self.results['ARIMA']
            comparison_data.append({
                'Model': 'ARIMA',
                'Type': 'Statistical',
                'RMSE': arima['metrics']['RMSE'],
                'MAE': arima['metrics']['MAE'],
                'MAPE': arima['metrics']['MAPE'],
                'R²': arima['metrics']['R²'],
                'AIC': 'N/A',  # Would need to extract from fitted model
                'BIC': 'N/A'
            })
        
        # SARIMA
        if 'SARIMA' in self.results:
            sarima = self.results['SARIMA']
            comparison_data.append({
                'Model': 'SARIMA',
                'Type': 'Statistical',
                'RMSE': sarima['metrics']['RMSE'],
                'MAE': sarima['metrics']['MAE'],
                'MAPE': sarima['metrics']['MAPE'],
                'R²': sarima['metrics']['R²'],
                'AIC': sarima.get('aic', 'N/A'),
                'BIC': sarima.get('bic', 'N/A')
            })
        
        # Exponential Smoothing models
        if 'Exponential_Smoothing' in self.results:
            for model_name, model_data in self.results['Exponential_Smoothing'].items():
                comparison_data.append({
                    'Model': model_data['model'],
                    'Type': 'Statistical',
                    'RMSE': model_data['metrics']['RMSE'],
                    'MAE': model_data['metrics']['MAE'],
                    'MAPE': model_data['metrics']['MAPE'],
                    'R²': model_data['metrics']['R²'],
                    'AIC': model_data.get('aic', 'N/A'),
                    'BIC': model_data.get('bic', 'N/A')
                })
        
        # ML models
        if 'ML' in self.results:
            for model_name, model_data in self.results['ML'].items():
                comparison_data.append({
                    'Model': model_data['model'],
                    'Type': 'Machine Learning',
                    'RMSE': model_data['metrics']['RMSE'],
                    'MAE': model_data['metrics']['MAE'],
                    'MAPE': model_data['metrics']['MAPE'],
                    'R²': model_data['metrics']['R²'],
                    'AIC': 'N/A',
                    'BIC': 'N/A'
                })
        
        # DL models
        if 'DL' in self.results:
            for model_name, model_data in self.results['DL'].items():
                comparison_data.append({
                    'Model': model_data['model'],
                    'Type': 'Deep Learning',
                    'RMSE': model_data['metrics']['RMSE'],
                    'MAE': model_data['metrics']['MAE'],
                    'MAPE': model_data['metrics']['MAPE'],
                    'R²': model_data['metrics']['R²'],
                    'AIC': 'N/A',
                    'BIC': 'N/A'
                })
        
        # Create DataFrame
        self.comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by RMSE (lower is better)
        self.comparison_df = self.comparison_df.sort_values('RMSE')
        
        print("\n", self.comparison_df.to_string(index=False))
        
        # Save to CSV
        self.comparison_df.to_csv('outputs/model_comparison.csv', index=False)
        print("\nComparison table saved to 'outputs/model_comparison.csv'")
        
        return self.comparison_df
    
    def select_best_model(self):
        """
        Select the best model based on multiple criteria
        """
        print("\n" + "=" * 60)
        print("BEST MODEL SELECTION")
        print("=" * 60)
        
        if not hasattr(self, 'comparison_df'):
            self.create_comparison_table()
        
        # Rank models by different metrics
        ranks = pd.DataFrame()
        ranks['Model'] = self.comparison_df['Model']
        
        # Lower is better for RMSE, MAE, MAPE
        ranks['RMSE_rank'] = self.comparison_df['RMSE'].rank()
        ranks['MAE_rank'] = self.comparison_df['MAE'].rank()
        ranks['MAPE_rank'] = self.comparison_df['MAPE'].rank()
        
        # Higher is better for R²
        ranks['R2_rank'] = self.comparison_df['R²'].rank(ascending=False)
        
        # Calculate average rank
        ranks['Avg_Rank'] = ranks[['RMSE_rank', 'MAE_rank', 'MAPE_rank', 'R2_rank']].mean(axis=1)
        
        # Best model has lowest average rank
        best_idx = ranks['Avg_Rank'].idxmin()
        best_model = ranks.loc[best_idx, 'Model']
        
        print(f"\n🏆 BEST MODEL: {best_model}")
        print("\nRanking Details:")
        print(ranks.sort_values('Avg_Rank').to_string(index=False))
        
        # Print metrics of best model
        best_model_metrics = self.comparison_df[self.comparison_df['Model'] == best_model].iloc[0]
        
        print(f"\n{best_model} Performance:")
        print(f"  RMSE: {best_model_metrics['RMSE']:.2f}")
        print(f"  MAE: {best_model_metrics['MAE']:.2f}")
        print(f"  MAPE: {best_model_metrics['MAPE']:.2f}%")
        print(f"  R²: {best_model_metrics['R²']:.4f}")
        
        # Justification
        print(f"\n📊 JUSTIFICATION:")
        print(f"The {best_model} model was selected as the best model based on comprehensive")
        print(f"evaluation across multiple performance metrics (RMSE, MAE, MAPE, R²).")
        print(f"It achieved the best average ranking among all {len(self.comparison_df)} models tested.")
        
        self.best_model_name = best_model
        self.best_model_metrics = best_model_metrics
        
        # Save best model info
        best_model_info = {
            'name': best_model,
            'metrics': best_model_metrics.to_dict(),
            'ranks': ranks[ranks['Model'] == best_model].to_dict('records')[0]
        }
        
        with open('outputs/best_model.pkl', 'wb') as f:
            pickle.dump(best_model_info, f)
        
        return best_model, best_model_metrics
    
    def create_comparison_plots(self):
        """
        Create visualization comparing all models
        """
        print("\n" + "=" * 60)
        print("CREATING COMPARISON VISUALIZATIONS")
        print("=" * 60)
        
        if not hasattr(self, 'comparison_df'):
            self.create_comparison_table()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('RMSE Comparison', 'MAE Comparison',
                           'MAPE Comparison', 'R² Comparison'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}],
                   [{'type': 'bar'}, {'type': 'bar'}]]
        )
        
        # Color by type
        colors = {
            'Statistical': '#3498db',
            'Machine Learning': '#e74c3c',
            'Deep Learning': '#2ecc71'
        }
        
        model_colors = [colors[t] for t in self.comparison_df['Type']]
        
        # RMSE
        fig.add_trace(
            go.Bar(x=self.comparison_df['Model'], y=self.comparison_df['RMSE'],
                   marker_color=model_colors, name='RMSE', showlegend=False),
            row=1, col=1
        )
        
        # MAE
        fig.add_trace(
            go.Bar(x=self.comparison_df['Model'], y=self.comparison_df['MAE'],
                   marker_color=model_colors, name='MAE', showlegend=False),
            row=1, col=2
        )
        
        # MAPE
        fig.add_trace(
            go.Bar(x=self.comparison_df['Model'], y=self.comparison_df['MAPE'],
                   marker_color=model_colors, name='MAPE', showlegend=False),
            row=2, col=1
        )
        
        # R²
        fig.add_trace(
            go.Bar(x=self.comparison_df['Model'], y=self.comparison_df['R²'],
                   marker_color=model_colors, name='R²', showlegend=False),
            row=2, col=2
        )
        
        # Update layout
        fig.update_xaxes(tickangle=45)
        fig.update_layout(
            title_text="Model Performance Comparison",
            height=800,
            showlegend=False,
            template='plotly_white'
        )
        
        fig.write_html('outputs/model_comparison_plots.html')
        print("Comparison plots saved to 'outputs/model_comparison_plots.html'")
        
        return fig
    
    def generate_summary_report(self):
        """
        Generate comprehensive summary report
        """
        print("\n" + "=" * 60)
        print("GENERATING SUMMARY REPORT")
        print("=" * 60)
        
        report = []
        report.append("=" * 80)
        report.append("BCT TIME SERIES ANALYSIS - COMPREHENSIVE MODEL COMPARISON REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Models tested
        report.append("MODELS TESTED:")
        report.append("-" * 80)
        for category in self.results.keys():
            if category == 'Exponential_Smoothing':
                models = list(self.results[category].keys())
                report.append(f"  • Exponential Smoothing: {', '.join(models)}")
            elif category == 'ARCH_GARCH':
                report.append(f"  • ARCH/GARCH Volatility Models")
            elif category == 'ML':
                models = [v['model'] for v in self.results[category].values()]
                report.append(f"  • Machine Learning: {', '.join(models)}")
            elif category == 'DL':
                models = [v['model'] for v in self.results[category].values()]
                report.append(f"  • Deep Learning: {', '.join(models)}")
            else:
                report.append(f"  • {category}")
        
        report.append("")
        report.append("PERFORMANCE COMPARISON:")
        report.append("-" * 80)
        report.append(self.comparison_df.to_string(index=False))
        
        report.append("")
        report.append("BEST MODEL:")
        report.append("-" * 80)
        report.append(f"Model: {self.best_model_name}")
        report.append(f"Type: {self.best_model_metrics['Type']}")
        report.append(f"RMSE: {self.best_model_metrics['RMSE']:.2f}")
        report.append(f"MAE: {self.best_model_metrics['MAE']:.2f}")
        report.append(f"MAPE: {self.best_model_metrics['MAPE']:.2f}%")
        report.append(f"R²: {self.best_model_metrics['R²']:.4f}")
        
        report.append("")
        report.append("JUSTIFICATION:")
        report.append("-" * 80)
        report.append(f"The {self.best_model_name} model was selected based on comprehensive evaluation")
        report.append("across multiple performance metrics including RMSE (Root Mean Squared Error),")
        report.append("MAE (Mean Absolute Error), MAPE (Mean Absolute Percentage Error), and")
        report.append("R² (coefficient of determination). The model demonstrated the best overall")
        report.append("performance when considering all evaluation criteria.")
        
        report.append("")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        # Save report
        with open('outputs/model_comparison_report.txt', 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print("\nReport saved to 'outputs/model_comparison_report.txt'")
        
        return report_text


def main():
    """
    Main function to run model evaluation
    """
    print("=" * 60)
    print("MODEL EVALUATION AND COMPARISON")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Create comparison table
    comparison_df = evaluator.create_comparison_table()
    
    # Select best model
    best_model, metrics = evaluator.select_best_model()
    
    # Create comparison plots
    evaluator.create_comparison_plots()
    
    # Generate summary report
    evaluator.generate_summary_report()
    
    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPLETE")
    print("=" * 60)
    
    return evaluator


if __name__ == "__main__":
    import os
    os.makedirs('outputs', exist_ok=True)
    
    evaluator = main()
