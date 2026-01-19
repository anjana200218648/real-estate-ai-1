import pandas as pd
import numpy as np
import joblib
import sqlite3
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import logging
import os
import sys

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import DATABASE_PATH, MODEL_SAVE_PATH
from src.data_cleaning import clean_property_data

# Setup logging
logging.basicConfig(
    filename='logs/training.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_training_data(days=90):
    """
    Load data from database for training
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        query = f"""
            SELECT * FROM daily_listings 
            WHERE date(scrape_date) >= date('now', '-{days} days')
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            logging.warning("No data found for training")
            return pd.DataFrame()
            
        return df
        
    except Exception as e:
        logging.error(f"Error loading training data: {e}")
        return pd.DataFrame()

def prepare_features(df):
    """
    Prepare features for model training
    """
    try:
        # Clean the data
        df_clean = clean_property_data(df)
        
        if df_clean.empty:
            return pd.DataFrame(), pd.Series(dtype=float)
        
        # Select features and target
        features = ['bedrooms', 'bathrooms', 'sqft']
        X = df_clean[features]
        y = df_clean['price_clean']
        
        # Remove any remaining NaN values
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        return X, y
        
    except Exception as e:
        logging.error(f"Error preparing features: {e}")
        return pd.DataFrame(), pd.Series(dtype=float)

def train_model(X, y, model_type='random_forest'):
    """
    Train a machine learning model
    """
    try:
        if len(X) < 10:
            logging.warning("Not enough data for training")
            return None, {}
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Choose model
        if model_type == 'random_forest':
            model = RandomForestRegressor(
                n_estimators=100, 
                random_state=42,
                max_depth=10
            )
        elif model_type == 'gradient_boosting':
            model = GradientBoostingRegressor(
                n_estimators=100, 
                random_state=42,
                max_depth=5
            )
        else:
            model = LinearRegression()
        
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'avg_price': y_test.mean(),
            'samples': len(X)
        }
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        metrics['cv_r2_mean'] = cv_scores.mean()
        metrics['cv_r2_std'] = cv_scores.std()
        
        return model, metrics
        
    except Exception as e:
        logging.error(f"Error training model: {e}")
        return None, {}

def save_model(model, metrics, model_type):
    """
    Save trained model and metrics
    """
    try:
        os.makedirs('models', exist_ok=True)
        
        # Save model
        model_path = MODEL_SAVE_PATH
        joblib.dump(model, model_path)
        
        # Save metrics to database
        conn = sqlite3.connect(DATABASE_PATH)
        conn.execute('''
            INSERT INTO model_performance 
            (train_date, model_type, accuracy, features_used)
            VALUES (?, ?, ?, ?)
        ''', (
            datetime.now(), 
            model_type, 
            metrics['r2'],
            'bedrooms,bathrooms,sqft'
        ))
        conn.commit()
        conn.close()
        
        logging.info(f"Model saved with R²: {metrics['r2']:.3f}")
        return True
        
    except Exception as e:
        logging.error(f"Error saving model: {e}")
        return False

# Replace the main_training function with:
def main_training():
    """Main training function that uses enhanced training"""
    print("🤖 Starting enhanced training process...")
    
    # First create enhanced data
    from src.data_collector import augment_existing_data, generate_historical_data, create_training_dataset
    
    print("📊 Creating enhanced training data...")
    augment_existing_data()
    generate_historical_data()
    training_data = create_training_dataset()
    
    print(f"✅ Created dataset with {len(training_data)} records")
    
    # Now train with enhanced trainer
    from src.advanced_trainer import EnhancedModelTrainer
    
    trainer = EnhancedModelTrainer()
    results, best_model = trainer.train_models()
    
    if best_model:
        trainer.save_model()
        print("🎉 Enhanced training completed!")
    else:
        print("❌ Enhanced training failed, using basic training")
        # Fall back to basic training
    
    return best_model

if __name__ == "__main__":
    main_training()