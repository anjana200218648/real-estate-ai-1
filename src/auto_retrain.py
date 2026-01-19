import pandas as pd
import sqlite3
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from datetime import datetime
import logging
import os
import sys
import re

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import DATABASE_PATH, MODEL_SAVE_PATH

# Setup logging
logging.basicConfig(
    filename='logs/training.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def clean_price(price_str):
    """Clean price string"""
    if isinstance(price_str, str):
        return float(re.sub(r'[^\d.]', '', price_str))
    return price_str

def load_recent_data(days=30):
    """Load recent data from database"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        query = f"""
            SELECT * FROM daily_listings 
            WHERE date(scrape_date) >= date('now', '-{days} days')
            LIMIT 1000
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df
    except Exception as e:
        logging.error(f"Data loading failed: {e}")
        return pd.DataFrame()

def clean_data(df):
    """Clean and prepare data for training"""
    try:
        if df.empty:
            return df
            
        # Clean price
        df['price_clean'] = df['price'].apply(clean_price)
        
        # Extract features from details
        df['bedrooms'] = df['details'].str.extract(r'(\d+) bd').fillna(2).astype(float)
        df['bathrooms'] = df['details'].str.extract(r'(\d+) ba').fillna(2).astype(float)
        
        # Extract square footage
        sqft_match = df['details'].str.extract(r'(\d+) sqft')
        df['sqft'] = sqft_match.fillna(1500).astype(float)
        
        # Drop rows with invalid prices
        df_clean = df[(df['price_clean'] > 10000) & (df['price_clean'] < 10000000)]
        df_clean = df_clean.dropna(subset=['price_clean', 'bedrooms', 'bathrooms'])
        
        return df_clean
        
    except Exception as e:
        logging.error(f"Data cleaning failed: {e}")
        return pd.DataFrame()

def retrain_model_task():
    """Main function to retrain the model"""
    print("🤖 Starting model retraining...")
    logging.info("Model retraining started")
    
    df = load_recent_data(30)
    if df.empty:
        print("⚠️ No data available for training")
        # Create sample data for initial training
        return create_initial_model()
    
    df_clean = clean_data(df)
    
    if len(df_clean) < 5:
        print("⚠️ Not enough clean data for training")
        return create_initial_model()
    
    # Features and target
    X = df_clean[['bedrooms', 'bathrooms', 'sqft']]
    y = df_clean['price_clean']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    
    # Log performance
    conn = sqlite3.connect(DATABASE_PATH)
    conn.execute('''
        INSERT INTO model_performance (train_date, model_type, accuracy, features_used)
        VALUES (?, ?, ?, ?)
    ''', (datetime.now(), 'RandomForest', r2, 'bedrooms,bathrooms,sqft'))
    conn.commit()
    conn.close()
    
    print(f"✅ Model retrained! R² Score: {r2:.3f}, MAE: ${mae:,.0f}")
    logging.info(f"Model retraining completed. R²: {r2:.3f}")

def create_initial_model():
    """Create initial model with sample data"""
    print("📝 Creating initial model with sample data...")
    
    # Sample data
    X_train = [[3, 2, 2000], [4, 3, 2500], [2, 1, 1200], [5, 4, 3500]]
    y_train = [500000, 750000, 300000, 900000]
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    
    print("✅ Initial model created successfully!")

if __name__ == "__main__":
    retrain_model_task()