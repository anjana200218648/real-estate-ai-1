import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
from datetime import datetime
import sqlite3

class SimpleTrainer:
    def __init__(self):
        self.model = RandomForestRegressor(
            n_estimators=50,  # Fewer trees for simplicity
            max_depth=10,
            random_state=42
        )
    
    def load_and_clean_data(self):
        """Load and clean data with basic features"""
        try:
            conn = sqlite3.connect('real_estate.db')
            
            # Use original data instead of augmented
            df = pd.read_sql_query("SELECT * FROM daily_listings", conn)
            conn.close()
            
            if df.empty:
                print("❌ No data found!")
                return pd.DataFrame(), pd.Series()
            
            # Basic cleaning
            df = self.clean_data(df)
            
            # Simple features
            X = df[['bedrooms', 'bathrooms', 'sqft']].copy()
            y = df['price_clean']
            
            print(f"✅ Cleaned data: {X.shape[0]} samples")
            return X, y
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return pd.DataFrame(), pd.Series()
    
    def clean_data(self, df):
        """Clean the data with basic features"""
        df_clean = df.copy()
        
        # Extract price
        df_clean['price_clean'] = df_clean['price'].apply(
            lambda x: float(str(x).replace('$', '').replace(',', '')) 
            if pd.notna(x) else np.nan
        )
        
        # Extract basic features
        def extract_number(text, pattern):
            if pd.isna(text):
                return np.nan
            text = str(text)
            if pattern in text:
                try:
                    return float(text.split(pattern)[0][-1])
                except:
                    return np.nan
            return np.nan
        
        df_clean['bedrooms'] = df_clean['details'].apply(
            lambda x: extract_number(x, 'bd')).fillna(2).astype(int)
        df_clean['bathrooms'] = df_clean['details'].apply(
            lambda x: extract_number(x, 'ba')).fillna(2).astype(float)
        
        # Extract square footage
        df_clean['sqft'] = df_clean['details'].apply(
            lambda x: extract_number(x, 'sqft')).fillna(1500).astype(int)
        
        # Remove rows with invalid prices
        df_clean = df_clean[
            (df_clean['price_clean'] > 10000) & 
            (df_clean['price_clean'] < 5000000) &
            (df_clean['bedrooms'] > 0) &
            (df_clean['bathrooms'] > 0) &
            (df_clean['sqft'] > 500)
        ]
        
        return df_clean
    
    def train(self):
        """Train a simple model"""
        X, y = self.load_and_clean_data()
        
        if X.empty:
            print("❌ No data to train!")
            return False
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"📊 Training on {len(X_train)} samples...")
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"✅ Model trained successfully!")
        print(f"   R² Score: {r2:.4f}")
        print(f"   MAE: ${mae:,.0f}")
        print(f"   Avg Price: ${y_test.mean():,.0f}")
        
        return True
    
    def save_model(self):
        """Save the trained model"""
        try:
            import os
            os.makedirs('models', exist_ok=True)
            
            joblib.dump(self.model, 'models/simple_model.joblib')
            print("💾 Model saved as 'models/simple_model.joblib'")
            return True
            
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False

def main():
    """Main training function"""
    print("🏠 Training Simple Real Estate Model...")
    
    trainer = SimpleTrainer()
    
    if trainer.train():
        trainer.save_model()
        print("🎉 Training completed successfully!")
    else:
        print("❌ Training failed!")

if __name__ == "__main__":
    main()