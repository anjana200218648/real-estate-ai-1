import pandas as pd
import numpy as np
import re
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    filename='logs/cleaning.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def clean_price(price_str):
    """
    Clean price string and convert to float
    Example: "$500,000" -> 500000.0
    """
    if pd.isna(price_str):
        return np.nan
    
    if isinstance(price_str, (int, float)):
        return float(price_str)
    
    if isinstance(price_str, str):
        # Remove currency symbols, commas, and extra spaces
        cleaned = re.sub(r'[^\d.]', '', price_str)
        try:
            return float(cleaned) if cleaned else np.nan
        except ValueError:
            return np.nan
    
    return np.nan

def extract_features(details_str):
    """
    Extract features from details string
    Example: "3 bd, 2 ba, 1500 sqft" -> (3, 2, 1500)
    """
    if pd.isna(details_str) or not isinstance(details_str, str):
        return np.nan, np.nan, np.nan
    
    # Extract bedrooms
    bedrooms_match = re.search(r'(\d+)\s*bd', details_str, re.IGNORECASE)
    bedrooms = float(bedrooms_match.group(1)) if bedrooms_match else np.nan
    
    # Extract bathrooms
    bathrooms_match = re.search(r'(\d+)\s*ba', details_str, re.IGNORECASE)
    bathrooms = float(bathrooms_match.group(1)) if bathrooms_match else np.nan
    
    # Extract square footage
    sqft_match = re.search(r'(\d+)\s*sqft', details_str, re.IGNORECASE)
    sqft = float(sqft_match.group(1)) if sqft_match else np.nan
    
    return bedrooms, bathrooms, sqft

def clean_property_data(df):
    """
    Main function to clean property data
    """
    try:
        if df.empty:
            logging.warning("Empty DataFrame received for cleaning")
            return df
        
        # Create a copy to avoid modifying original
        df_clean = df.copy()
        
        # Clean price
        df_clean['price_clean'] = df_clean['price'].apply(clean_price)
        
        # Extract features from details
        feature_results = df_clean['details'].apply(extract_features)
        df_clean['bedrooms'] = feature_results.apply(lambda x: x[0])
        df_clean['bathrooms'] = feature_results.apply(lambda x: x[1])
        df_clean['sqft'] = feature_results.apply(lambda x: x[2])
        
        # Clean address
        df_clean['address_clean'] = df_clean['address'].str.strip().str.title()
        
        # Convert date strings to datetime
        if 'scrape_date' in df_clean.columns:
            df_clean['scrape_date'] = pd.to_datetime(df_clean['scrape_date'], errors='coerce')
        
        # Filter valid records
        valid_mask = (
            (df_clean['price_clean'] > 10000) & 
            (df_clean['price_clean'] < 10000000) &
            (df_clean['bedrooms'] >= 1) & 
            (df_clean['bedrooms'] <= 10) &
            (df_clean['bathrooms'] >= 1) & 
            (df_clean['bathrooms'] <= 10) &
            (df_clean['sqft'] >= 500) & 
            (df_clean['sqft'] <= 10000)
        )
        
        df_clean = df_clean[valid_mask].copy()
        
        # Add price per sqft
        df_clean['price_per_sqft'] = df_clean['price_clean'] / df_clean['sqft']
        
        logging.info(f"Cleaned {len(df_clean)} valid records from {len(df)} total")
        print(f"✅ Cleaned {len(df_clean)} valid property records")
        
        return df_clean
        
    except Exception as e:
        logging.error(f"Data cleaning failed: {e}")
        print(f"❌ Data cleaning error: {e}")
        return pd.DataFrame()

def validate_data(df):
    """
    Validate cleaned data and return statistics
    """
    validation = {
        'total_records': len(df),
        'valid_records': len(df.dropna()),
        'avg_price': df['price_clean'].mean() if not df.empty else 0,
        'avg_bedrooms': df['bedrooms'].mean() if not df.empty else 0,
        'avg_bathrooms': df['bathrooms'].mean() if not df.empty else 0,
        'cities': df['city'].nunique() if not df.empty else 0
    }
    
    return validation

# Test function
def test_cleaning():
    """Test the data cleaning function"""
    test_data = pd.DataFrame({
        'address': ['123 Main St', '456 Oak Ave'],
        'price': ['$500,000', '$750,000'],
        'details': ['3 bd, 2 ba, 1500 sqft', '4 bd, 3 ba, 2000 sqft'],
        'city': ['new-york', 'los-angeles'],
        'scrape_date': ['2024-01-01', '2024-01-01']
    })
    
    print("🧪 Testing data cleaning...")
    cleaned = clean_property_data(test_data)
    print(f"Cleaned data shape: {cleaned.shape}")
    print(cleaned[['address', 'price_clean', 'bedrooms', 'bathrooms', 'sqft']])

if __name__ == "__main__":
    test_cleaning()