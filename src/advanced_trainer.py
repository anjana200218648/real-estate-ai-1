import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib
from datetime import datetime
import logging
import sqlite3
import os
import sys

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import MODEL_SAVE_PATH

logger = logging.getLogger(__name__)

class EnhancedModelTrainer:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'linear': LinearRegression()
        }
        self.scaler = StandardScaler()
        self.best_model = None
        
    def load_training_data(self):
        """Load enhanced training data"""
        try:
            conn = sqlite3.connect('real_estate.db')
            df = pd.read_sql_query("SELECT * FROM training_dataset", conn)
            conn.close()
            
            if df.empty:
                logger.warning("No training data found")
                return pd.DataFrame(), pd.Series()
            
            # Features and target
            feature_columns = [
                'bedrooms', 'bathrooms', 'sqft', 'year_built', 'lot_size',
                'property_age', 'price_per_sqft', 'room_count', 'size_per_room',
                'income', 'crime', 'schools', 'mortgage_rate', 'inventory_level'
            ]
            
            # Only use columns that exist
            available_features = [col for col in feature_columns if col in df.columns]
            X = df[available_features]
            y = df['price_clean']
            
            return X, y
            
        except Exception as e:
            logger.error(f"Error loading training data: {e}")
            return pd.DataFrame(), pd.Series()
    
    def train_models(self):
        """Train multiple models and select the best one"""
        X, y = self.load_training_data()
        
        if X.empty or y.empty:
            logger.error("No data available for training")
            return None, None
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        best_score = -np.inf
        best_model = None
        results = {}
        
        # Train and evaluate each model
        for name, model in self.models.items():
            try:
                model.fit(X_train_scaled, y_train)
                
                # Predictions
                y_pred = model.predict(X_test_scaled)
                
                # Metrics
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                # Cross-validation
                cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=3, scoring='r2')
                
                results[name] = {
                    'mae': mae,
                    'rmse': rmse,
                    'r2': r2,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std()
                }
                
                logger.info(f"{name.upper():<20} R²: {r2:.4f}, MAE: ${mae:,.0f}")
                
                # Track best model
                if r2 > best_score:
                    best_score = r2
                    best_model = model
                    self.best_model = model
                    
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
        
        return results, best_model
    
    def save_model(self):
        """Save the trained model"""
        try:
            os.makedirs('models', exist_ok=True)
            
            # Save model, scaler, and feature names
            X, _ = self.load_training_data()
            save_data = {
                'model': self.best_model,
                'scaler': self.scaler,
                'feature_names': X.columns.tolist() if not X.empty else [],
                'training_date': datetime.now()
            }
            
            joblib.dump(save_data, MODEL_SAVE_PATH)
            logger.info(f"Model saved to {MODEL_SAVE_PATH}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        X, y = self.load_training_data()
        
        if X.empty or self.best_model is None:
            return None
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.best_model.predict(X_scaled)
        
        metrics = {
            'mae': mean_absolute_error(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'r2': r2_score(y, y_pred),
            'avg_price': y.mean(),
            'samples': len(y)
        }
        
        return metrics

def main():
    """Main training function"""
    logging.basicConfig(level=logging.INFO)
    
    print("🚀 Starting enhanced model training...")
    
    # Train models
    trainer = EnhancedModelTrainer()
    
    print("📊 Training multiple models...")
    results, best_model = trainer.train_models()
    
    if best_model:
        print("📈 Evaluating final model...")
        metrics = trainer.evaluate_model()
        
        if metrics:
            print(f"\n✅ Final Model Performance:")
            print(f"   R² Score: {metrics['r2']:.4f}")
            print(f"   MAE: ${metrics['mae']:,.0f}")
            print(f"   RMSE: ${metrics['rmse']:,.0f}")
            print(f"   Samples: {metrics['samples']}")
        
        print("💾 Saving model...")
        trainer.save_model()
        
        print("🎉 Training completed successfully!")
    else:
        print("❌ Training failed")

if __name__ == "__main__":
    main()