# Create src/data_validator.py
import pandas as pd
import numpy as np
import sqlite3
import logging

def validate_training_data():
    """Validate and clean training data"""
    try:
        conn = sqlite3.connect('real_estate.db')
        df = pd.read_sql_query("SELECT * FROM training_dataset", conn)
        conn.close()
        
        print(f"📊 Original data shape: {df.shape}")
        
        # Check for missing values
        print("\n🔍 Missing values:")
        print(df.isnull().sum())
        
        # Check price distribution
        if 'price_clean' in df.columns:
            print(f"\n💰 Price statistics:")
            print(f"   Min: ${df['price_clean'].min():,.0f}")
            print(f"   Max: ${df['price_clean'].max():,.0f}")
            print(f"   Mean: ${df['price_clean'].mean():,.0f}")
            print(f"   Std: ${df['price_clean'].std():,.0f}")
            
            # Remove outliers
            Q1 = df['price_clean'].quantile(0.25)
            Q3 = df['price_clean'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            clean_df = df[(df['price_clean'] >= lower_bound) & (df['price_clean'] <= upper_bound)]
            print(f"\n🧹 Removed {len(df) - len(clean_df)} outliers")
            
            return clean_df
        else:
            print("❌ price_clean column not found!")
            return df
            
    except Exception as e:
        print(f"❌ Validation error: {e}")
        return pd.DataFrame()

# Run the validator
if __name__ == "__main__":
    validated_data = validate_training_data()
    print(f"✅ Clean data shape: {validated_data.shape}")