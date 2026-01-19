import pandas as pd
import numpy as np
import sqlite3
import re
from datetime import datetime
import logging
from config import CITY_DATA, PROPERTY_TYPES

def get_city_features(city_name):
    """Get city-level features"""
    city_lower = city_name.lower().strip()
    if city_lower in CITY_DATA:
        return CITY_DATA[city_lower]
    else:
        # Default values for unknown cities
        return {
            'median_income': 60000,
            'crime_rate': 4.0,
            'school_score': 6.5,
            'walk_score': 65.0
        }

def generate_zip_code(lat, lon):
    """Generate synthetic ZIP code from coordinates"""
    # This is a simplified version - in real app, use geocoding API
    if pd.isna(lat) or pd.isna(lon):
        return '10001'  # Default NYC ZIP
    
    # Simple hash-based ZIP generation
    zip_hash = hash(f"{lat:.2f}{lon:.2f}") % 90000 + 10000
    return str(zip_hash)

def calculate_property_age(year_built, current_year=None):
    """Calculate property age"""
    if current_year is None:
        current_year = datetime.now().year
    if pd.isna(year_built) or year_built <= 0:
        return 30  # Default age
    return max(current_year - year_built, 0)

def enhance_property_data(df):
    """Add advanced features to property data"""
    try:
        enhanced_df = df.copy()
        
        # Clean and extract basic features
        enhanced_df['price_clean'] = enhanced_df['price'].apply(
            lambda x: float(str(x).replace('$', '').replace(',', '')) 
            if pd.notna(x) else np.nan
        )
        
        # Extract bedrooms and bathrooms
        enhanced_df['bedrooms'] = enhanced_df['details'].str.extract(r'(\d+)\s*bd', flags=re.IGNORECASE).fillna(2).astype(float)
        enhanced_df['bathrooms'] = enhanced_df['details'].str.extract(r'(\d+)\s*ba', flags=re.IGNORECASE).fillna(2).astype(float)
        
        # Extract square footage
        sqft_match = enhanced_df['details'].str.extract(r'(\d+)\s*sqft', flags=re.IGNORECASE)
        enhanced_df['sqft'] = sqft_match.fillna(1500).astype(float)
        
        # Add synthetic advanced features
        enhanced_df['year_built'] = np.random.randint(1950, 2023, len(enhanced_df))
        enhanced_df['lot_size'] = enhanced_df['sqft'] * np.random.uniform(1.5, 5.0, len(enhanced_df))
        enhanced_df['property_type'] = np.random.choice(PROPERTY_TYPES, len(enhanced_df))
        
        # Generate coordinates and ZIP codes
        enhanced_df['latitude'] = np.random.uniform(39.0, 41.0, len(enhanced_df))
        enhanced_df['longitude'] = np.random.uniform(-74.0, -118.0, len(enhanced_df))
        enhanced_df['zip_code'] = enhanced_df.apply(
            lambda row: generate_zip_code(row['latitude'], row['longitude']), axis=1
        )
        
        # Add city-level features
        for feature in ['median_income', 'crime_rate', 'school_score', 'walk_score']:
            enhanced_df[feature] = enhanced_df['city'].apply(
                lambda city: get_city_features(city).get(feature, np.nan)
            )
        
        # Calculate derived features
        enhanced_df['property_age'] = enhanced_df['year_built'].apply(calculate_property_age)
        enhanced_df['price_per_sqft'] = enhanced_df['price_clean'] / enhanced_df['sqft']
        enhanced_df['room_count'] = enhanced_df['bedrooms'] + enhanced_df['bathrooms']
        enhanced_df['size_per_room'] = enhanced_df['sqft'] / enhanced_df['room_count']
        
        # Market conditions (synthetic)
        enhanced_df['mortgage_rate'] = np.random.uniform(5.5, 7.5, len(enhanced_df))
        enhanced_df['months_of_supply'] = np.random.uniform(1.0, 6.0, len(enhanced_df))
        
        return enhanced_df
        
    except Exception as e:
        logging.error(f"Error enhancing data: {e}")
        return df

def prepare_advanced_features(df):
    """Prepare features for advanced prediction"""
    enhanced_df = enhance_property_data(df)
    
    # Select features for model
    feature_columns = [
        'bedrooms', 'bathrooms', 'sqft', 'year_built', 'lot_size',
        'property_age', 'price_per_sqft', 'room_count', 'size_per_room',
        'median_income', 'crime_rate', 'school_score', 'walk_score',
        'mortgage_rate', 'months_of_supply'
    ]
    
    # One-hot encoding for property type
    property_dummies = pd.get_dummies(enhanced_df['property_type'], prefix='property')
    
    # Combine all features
    X = pd.concat([
        enhanced_df[feature_columns],
        property_dummies
    ], axis=1)
    
    y = enhanced_df['price_clean']
    
    return X, y, enhanced_df