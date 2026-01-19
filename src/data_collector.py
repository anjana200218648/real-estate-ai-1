import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
import random
import logging
import os
import sys

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Now import config
from config import SCRAPING_CITIES

logger = logging.getLogger(__name__)

def augment_existing_data():
    """Augment existing data with synthetic examples"""
    try:
        conn = sqlite3.connect('real_estate.db')
        
        # Get existing data
        existing_data = pd.read_sql_query("SELECT * FROM daily_listings", conn)
        
        augmented_data = []
        
        for _, row in existing_data.iterrows():
            # Create variations of each property
            for _ in range(3):  # Create 3 variations per property
                new_row = row.copy()
                
                # Add random variations
                if 'price' in new_row and pd.notna(new_row['price']):
                    try:
                        price_str = str(new_row['price'])
                        price = float(price_str.replace('$', '').replace(',', ''))
                        new_price = price * random.uniform(0.9, 1.1)  # ±10% variation
                        new_row['price'] = f"${new_price:,.0f}"
                    except:
                        new_row['price'] = "$500,000"  # Default price
                
                # Modify details slightly
                if 'details' in new_row and pd.notna(new_row['details']):
                    details = str(new_row['details'])
                    # Add small variations to details
                    if 'bd' in details and 'ba' in details:
                        try:
                            beds = int(details.split('bd')[0][-1]) + random.randint(-1, 1)
                            baths = float(details.split('ba')[0][-1]) + random.choice([-0.5, 0, 0.5])
                            beds = max(1, min(6, beds))
                            baths = max(1, min(5, baths))
                            sqft = random.randint(1000, 3000)
                            new_row['details'] = f"{beds} bd, {baths} ba, {sqft} sqft"
                        except:
                            pass  # Keep original details if parsing fails
                
                # Randomize city slightly
                if random.random() < 0.2:  # 20% chance to change city
                    new_row['city'] = random.choice(SCRAPING_CITIES)
                
                augmented_data.append(new_row)
        
        # Save augmented data
        if augmented_data:
            augmented_df = pd.DataFrame(augmented_data)
            augmented_df.to_sql('augmented_listings', conn, if_exists='replace', index=False)
            logger.info(f"Augmented data created: {len(augmented_df)} records")
        
        conn.close()
        return True
        
    except Exception as e:
        logger.error(f"Data augmentation failed: {e}")
        return False

def generate_historical_data():
    """Generate historical price data for time series analysis"""
    try:
        conn = sqlite3.connect('real_estate.db')
        
        historical_data = []
        current_year = datetime.now().year
        
        # Default cities if SCRAPING_CITIES is not available
        cities = SCRAPING_CITIES if SCRAPING_CITIES else ['new-york', 'los-angeles', 'chicago', 'miami']
        
        for city in cities:
            base_price = random.randint(300000, 800000)
            
            for year in range(2015, current_year + 1):
                for month in range(1, 13):
                    # Simulate price appreciation
                    years_passed = year - 2015
                    price_appreciation = 1 + (years_passed * 0.03)  # 3% per year
                    monthly_variation = random.uniform(0.95, 1.05)
                    
                    median_price = base_price * price_appreciation * monthly_variation
                    
                    historical_data.append({
                        'city': city,
                        'year': year,
                        'month': month,
                        'median_price': round(median_price),
                        'created_at': datetime.now()
                    })
        
        # Save historical data
        historical_df = pd.DataFrame(historical_data)
        historical_df.to_sql('historical_prices', conn, if_exists='replace', index=False)
        logger.info(f"Historical data created: {len(historical_df)} records")
        
        conn.close()
        return True
        
    except Exception as e:
        logger.error(f"Historical data generation failed: {e}")
        return False

def create_training_dataset():
    """Create comprehensive training dataset"""
    try:
        conn = sqlite3.connect('real_estate.db')
        
        # Combine real and augmented data
        real_data = pd.read_sql_query("SELECT * FROM daily_listings", conn)
        
        # Check if augmented data exists
        try:
            augmented_data = pd.read_sql_query("SELECT * FROM augmented_listings", conn)
        except:
            augmented_data = pd.DataFrame()
        
        # Combine datasets
        if not augmented_data.empty:
            combined_data = pd.concat([real_data, augmented_data], ignore_index=True)
        else:
            combined_data = real_data
        
        # Add historical context (if available)
        try:
            historical_data = pd.read_sql_query("SELECT * FROM historical_prices", conn)
        except:
            historical_data = pd.DataFrame()
        
        # Feature engineering
        combined_data = engineer_features(combined_data, historical_data)
        
        # Save training dataset
        combined_data.to_sql('training_dataset', conn, if_exists='replace', index=False)
        logger.info(f"Training dataset created: {len(combined_data)} records")
        
        conn.close()
        return combined_data
        
    except Exception as e:
        logger.error(f"Training dataset creation failed: {e}")
        return pd.DataFrame()

def engineer_features(df, historical_data):
    """Add advanced features to the dataset"""
    try:
        # Clean price
        df['price_clean'] = df['price'].apply(
            lambda x: float(str(x).replace('$', '').replace(',', '')) 
            if pd.notna(x) else np.nan
        )
        
        # Extract basic features with better error handling
        def extract_feature(details, pattern):
            if pd.isna(details):
                return np.nan
            try:
                import re
                match = re.search(r'(\d+)\s*' + pattern, str(details))
                return float(match.group(1)) if match else np.nan
            except:
                return np.nan
        
        df['bedrooms'] = df['details'].apply(lambda x: extract_feature(x, 'bd')).fillna(2).astype(float)
        df['bathrooms'] = df['details'].apply(lambda x: extract_feature(x, 'ba')).fillna(2).astype(float)
        df['sqft'] = df['details'].apply(lambda x: extract_feature(x, 'sqft')).fillna(1500).astype(float)
        
        # Add synthetic advanced features
        df['year_built'] = np.random.randint(1950, 2023, len(df))
        df['lot_size'] = df['sqft'] * np.random.uniform(1.5, 5.0, len(df))
        df['property_age'] = datetime.now().year - df['year_built']
        
        # Price-based features
        df['price_per_sqft'] = df['price_clean'] / df['sqft']
        df['room_count'] = df['bedrooms'] + df['bathrooms']
        df['size_per_room'] = df['sqft'] / df['room_count']
        
        # Location-based features (synthetic)
        city_stats = {
            'new-york': {'income': 75000, 'crime': 2.5, 'schools': 8.2},
            'los-angeles': {'income': 65000, 'crime': 3.2, 'schools': 7.8},
            'chicago': {'income': 60000, 'crime': 4.0, 'schools': 7.5},
            'miami': {'income': 55000, 'crime': 3.5, 'schools': 7.2},
            'san-francisco': {'income': 85000, 'crime': 2.8, 'schools': 8.5}
        }
        
        for feature in ['income', 'crime', 'schools']:
            df[feature] = df['city'].map(lambda x: city_stats.get(x, {}).get(feature, 5.0))
        
        # Market conditions
        df['mortgage_rate'] = np.random.uniform(5.5, 7.5, len(df))
        df['inventory_level'] = np.random.uniform(1.0, 6.0, len(df))
        
        return df
        
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        return df

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("🔄 Creating enhanced training data...")
    
    # Create necessary tables first
    try:
        conn = sqlite3.connect('real_estate.db')
        conn.close()
    except:
        print("❌ Database not available")
    
    success1 = augment_existing_data()
    success2 = generate_historical_data()
    training_data = create_training_dataset()
    
    if not training_data.empty:
        print(f"✅ Created training dataset with {len(training_data)} records")
    else:
        print("❌ Failed to create training dataset")