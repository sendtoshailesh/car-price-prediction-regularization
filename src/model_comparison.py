"""
Car Price Prediction Model Comparison

A reusable class for comparing Linear, Ridge, and Lasso regression
on car price prediction datasets.

Author: Shailesh
Date: October 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from typing import Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class CarPriceComparison:
    """
    A comprehensive class for comparing regularization techniques
    on car price prediction datasets.
    """
    
    def __init__(self, data_path: str):
        """
        Initialize the comparison class.
        
        Args:
            data_path (str): Path to the CSV file containing car data
        """
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def load_data(self) -> pd.DataFrame:
        """Load and display basic information about the dataset."""
        self.df = pd.read_csv(self.data_path)
        
        print(f"📊 Dataset Loaded Successfully!")
        print(f"   • Records: {self.df.shape[0]:,}")
        print(f"   • Features: {self.df.shape[1]}")
        print(f"   • Missing values: {self.df.isnull().sum().sum()}")
        print(f"   • Price range: €{self.df['price'].min():,} - €{self.df['price'].max():,}")
        
        return self.df
    
    def prepare_data(self, test_size: float = 0.2, random_state: int = 42) -> None:
        """
        Prepare data for modeling with encoding and scaling.
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Separate features and target
        X = self.df.drop('price', axis=1)
        y = self.df['price']
        
        # Handle categorical variables
        X_encoded = pd.get_dummies(X, drop_first=True)
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_encoded, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"🔧 Data Preparation Complete!")
        print(f"   • Features after encoding: {X_encoded.shape[1]}")
        print(f"   • Training samples: {self.X_train.shape[0]}")
        print(f"   • Test samples: {self.X_test.shape[0]}")
    
    def train_models(self, ridge_alpha: float = 100, lasso_alpha: float = 100) -> Dict:
        """
        Train Linear, Ridge, and Lasso regression models.
        
        Args:
            ridge_alpha (float): Regularization strength for Ridge
            lasso_alpha (float): Regularization strength for Lasso
            
        Returns:
            Dict: Dictionary containing trained models
        """
        if self.X_train_scaled is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        # Initialize models
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=ridge_alpha),
            'Lasso Regression': Lasso(alpha=lasso_alpha, max_iter=2000)
        }
        
        print(f"🚀 Training Models...")
        
        # Train and evaluate each model
        for name, model in self.models.items():
            # Train model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_pred_train = model.predict(self.X_train_scaled)
            y_pred_test = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            train_r2 = r2_score(self.y_train, y_pred_train)
            test_r2 = r2_score(self.y_test, y_pred_test)
            test_mae = mean_absolute_error(self.y_test, y_pred_test)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_pred_test))
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                      cv=5, scoring='r2')
            
            self.results[name] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'mae': test_mae,
                'rmse': test_rmse,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred_test
            }
            
            print(f"   {name:18}: R² = {test_r2:.4f}, MAE = €{test_mae:,.0f}")
        
        return self.models
    
    def plot_comparison(self, save_path: Optional[str] = None) -> None:
        """
        Create comprehensive comparison visualizations.
        
        Args:
            save_path (str, optional): Path to save the plot
        """
        if not self.results:
            raise ValueError("Models not trained. Call train_models() first.")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        model_names = list(self.results.keys())
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        # 1. R² Score Comparison
        r2_scores = [self.results[name]['test_r2'] for name in model_names]
        bars1 = ax1.bar(model_names, r2_scores, color=colors, alpha=0.8, 
                       edgecolor='black', linewidth=2)
        ax1.set_ylabel('R² Score', fontweight='bold')
        ax1.set_title('Model Performance: R² Scores', fontweight='bold', fontsize=14)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, score in zip(bars1, r2_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. MAE Comparison
        mae_values = [self.results[name]['mae'] for name in model_names]
        bars2 = ax2.bar(model_names, mae_values, color=colors, alpha=0.8,
                       edgecolor='black', linewidth=2)
        ax2.set_ylabel('Mean Absolute Error (€)', fontweight='bold')
        ax2.set_title('Model Performance: MAE', fontweight='bold', fontsize=14)
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, mae in zip(bars2, mae_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    f'€{mae:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Train vs Test R² (Overfitting Check)
        train_scores = [self.results[name]['train_r2'] for name in model_names]
        test_scores = [self.results[name]['test_r2'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax3.bar(x - width/2, train_scores, width, label='Training R²', 
               alpha=0.7, color='lightblue')
        ax3.bar(x + width/2, test_scores, width, label='Test R²', 
               alpha=0.7, color='lightcoral')
        ax3.set_ylabel('R² Score', fontweight='bold')
        ax3.set_title('Overfitting Check: Train vs Test', fontweight='bold', fontsize=14)
        ax3.set_xticks(x)
        ax3.set_xticklabels([name.replace(' Regression', '') for name in model_names])
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4. Cross-Validation Scores
        cv_means = [self.results[name]['cv_mean'] for name in model_names]
        cv_stds = [self.results[name]['cv_std'] for name in model_names]
        
        bars4 = ax4.bar(model_names, cv_means, yerr=cv_stds, color=colors, 
                       alpha=0.8, capsize=5, edgecolor='black', linewidth=2)
        ax4.set_ylabel('Cross-Validation R² Score', fontweight='bold')
        ax4.set_title('Model Stability: 5-Fold CV', fontweight='bold', fontsize=14)
        ax4.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, mean, std in zip(bars4, cv_means, cv_stds):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.001,
                    f'{mean:.4f}±{std:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Plot saved to: {save_path}")
        
        plt.show()
    
    def print_summary(self) -> None:
        """Print a comprehensive summary of results."""
        if not self.results:
            raise ValueError("Models not trained. Call train_models() first.")
        
        print("\n" + "=" * 60)
        print("🚗 CAR PRICE PREDICTION RESULTS SUMMARY")
        print("=" * 60)
        
        print(f"\n📊 Model Performance Comparison:")
        print("-" * 50)
        
        for name, metrics in self.results.items():
            print(f"{name:20}: R² = {metrics['test_r2']:.4f}, "
                  f"MAE = €{metrics['mae']:,.0f}, "
                  f"CV = {metrics['cv_mean']:.4f}±{metrics['cv_std']:.3f}")
        
        # Check if all models perform similarly
        r2_scores = [self.results[name]['test_r2'] for name in self.results.keys()]
        r2_range = max(r2_scores) - min(r2_scores)
        
        print(f"\n🎯 Key Insights:")
        print("-" * 20)
        
        if r2_range < 0.001:
            print("   ✅ All models perform identically!")
            print("   📈 This suggests excellent data quality and sufficient sample size")
            print("   🎯 Recommendation: Use simple Linear Regression")
        else:
            best_model = max(self.results.keys(), 
                           key=lambda x: self.results[x]['test_r2'])
            print(f"   🏆 Best model: {best_model}")
            print(f"   📊 Performance difference: {r2_range:.4f}")
        
        print("\n" + "=" * 60)


def create_sample_data(n_samples: int = 1000, save_path: str = None) -> pd.DataFrame:
    """
    Create sample car data for demonstration purposes.
    
    Args:
        n_samples (int): Number of samples to generate
        save_path (str, optional): Path to save the CSV file
        
    Returns:
        pd.DataFrame: Generated sample data
    """
    np.random.seed(42)
    
    # Generate realistic car data
    data = {
        'age': np.random.uniform(0, 10, n_samples),
        'km': np.random.uniform(0, 200000, n_samples),
        'hp_kW': np.random.uniform(50, 300, n_samples),
        'displacement_cc': np.random.uniform(1000, 3000, n_samples),
        'weight_kg': np.random.uniform(1000, 2500, n_samples),
        'fuel_type': np.random.choice(['Diesel', 'Benzine', 'Electric'], n_samples),
        'gearing_type': np.random.choice(['Manual', 'Automatic'], n_samples),
        'previous_owners': np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.4, 0.2, 0.1])
    }
    
    df = pd.DataFrame(data)
    
    # Create realistic price based on features
    price = (50000 - df['age'] * 3000 - df['km'] * 0.05 + 
             df['hp_kW'] * 50 + df['displacement_cc'] * 2 - 
             df['previous_owners'] * 2000 + np.random.normal(0, 2000, n_samples))
    
    # Ensure positive prices
    df['price'] = np.maximum(price, 5000)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"📁 Sample data saved to: {save_path}")
    
    return df


if __name__ == "__main__":
    # Example usage
    print("🚗 Car Price Prediction Model Comparison")
    print("=" * 50)
    
    # Create sample data
    sample_df = create_sample_data(100, 'sample_cars.csv')
    
    # Initialize comparison
    comparison = CarPriceComparison('sample_cars.csv')
    
    # Run complete analysis
    comparison.load_data()
    comparison.prepare_data()
    comparison.train_models()
    comparison.print_summary()
    
    print("\n✅ Analysis complete! Repository setup successful!")