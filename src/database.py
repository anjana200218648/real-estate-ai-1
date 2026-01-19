import sqlite3
import pandas as pd
import os
import sys
import logging

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import DATABASE_PATH

# Setup logging
logging.basicConfig(
    filename='logs/database.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def init_database():
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        
        # Daily listings table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS daily_listings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                address TEXT,
                price TEXT,
                details TEXT,
                city TEXT,
                scrape_date DATE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Model performance table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                train_date DATE,
                model_type TEXT,
                accuracy FLOAT,
                features_used TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Historical prices table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS historical_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city TEXT,
                year INTEGER,
                month INTEGER,
                median_price FLOAT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.close()
        logging.info("Database initialized successfully")
        print("✅ Database initialized successfully!")
        
    except Exception as e:
        logging.error(f"Database initialization failed: {str(e)}")
        print(f"❌ Database initialization failed: {str(e)}")

def get_connection():
    return sqlite3.connect(DATABASE_PATH)

if __name__ == "__main__":
    init_database()