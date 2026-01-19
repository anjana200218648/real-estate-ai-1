import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import logging
from datetime import datetime
from config import MODEL_SAVE_PATH

class AdvancedPredictor:
    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def train(self, X, y):
        """Train the advanced model"""
        try:
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            self.feature_names = X.columns.tolist()
            
            # Train model
            self.model.fit(X_scaled, y)
            
            # Cross-validation
            cv_scores = cross_val_score(self.model, X_scaled, y, cv=5, scoring='r2')
            
            return {
                'r2_score': self.model.score(X_scaled, y),
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'feature_importance': dict(zip(self.feature_names, self.model.feature_importances_))
            }
            
        except Exception as e:
            logging.error(f"Training error: {e}")
            return None
    
    def predict(self, input_features):
        """Make prediction with advanced features"""
        try:
            # Create feature DataFrame
            input_df = pd.DataFrame([input_features])
            
            # Ensure all required features are present
            for feature in self.feature_names:
                if feature not in input_df.columns:
                    input_df[feature] = 0  # Default value for missing features
            
            # Reorder columns to match training
            input_df = input_df[self.feature_names]
            
            # Scale features
            input_scaled = self.scaler.transform(input_df)
            
            # Predict
            prediction = self.model.predict(input_scaled)[0]
            return prediction
            
        except Exception as e:
            logging.error(f"Prediction error: {e}")
            return None
    
    def save_model(self, filepath):
        """Save model and scaler"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }, filepath)
    
    def load_model(self, filepath):
        """Load model and scaler"""
        try:
            saved_data = joblib.load(filepath)
            self.model = saved_data['model']
            self.scaler = saved_data['scaler']
            self.feature_names = saved_data['feature_names']
            return True
        except:
            return False

# Example usage
if __name__ == "__main__":
    # Test the advanced predictor
    predictor = AdvancedPredictor()
    
    # Example prediction
    example_input = {
        'bedrooms': 3,
        'bathrooms': 2,
        'sqft': 2000,
        'year_built': 2010,
        'lot_size': 5000,
        'property_age': 13,
        'price_per_sqft': 250,
        'room_count': 5,
        'size_per_room': 400,
        'median_income': 75000,
        'crime_rate': 2.5,
        'school_score': 8.2,
        'walk_score': 85.0,
        'mortgage_rate': 6.5,
        'months_of_supply': 3.2,
        'property_house': 1,
        'property_condo': 0,
        'property_townhouse': 0
    }
    
    # For testing, we need to train first or load a model
    print("Advanced predictor created successfully!")