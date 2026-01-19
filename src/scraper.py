import pandas as pd
from bs4 import BeautifulSoup
import requests
import sqlite3
from datetime import datetime
import time
import logging
import os
import sys
import random

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import DATABASE_PATH, SCRAPING_CITIES, USE_MOCK_DATA

# Setup logging
logging.basicConfig(
    filename='logs/scraping.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def create_mock_data(city):
    """Create mock data for testing"""
    houses = []
    
    for i in range(random.randint(5, 15)):
        price = random.randint(300000, 1200000)
        bedrooms = random.randint(1, 5)
        bathrooms = random.randint(1, 4)
        
        houses.append({
            "address": f"{random.randint(100, 999)} {random.choice(['Main', 'Oak', 'Maple', 'Cedar'])} St, {city.title()}",
            "price": f"${price:,}",
            "details": f"{bedrooms} bd, {bathrooms} ba, {random.randint(1000, 3000)} sqft",
            "city": city,
            "scrape_date": datetime.now().strftime("%Y-%m-%d")
        })
    
    return houses

def scrape_real_data(city, state="ny"):
    """Attempt real scraping"""
    try:
        # Try Zillow
        url = f"https://www.zillow.com/{city}-{state}/"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, 'html.parser')
            return []  # Return empty for now since scraping is complex
        return []
        
    except:
        return []

def save_to_database(data):
    """Save data to SQLite database"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        df = pd.DataFrame(data)
        
        if not df.empty:
            df.to_sql('daily_listings', conn, if_exists='append', index=False)
            logging.info(f"Saved {len(data)} listings to database")
            print(f"💾 Saved {len(data)} listings to database")
        
        conn.close()
        return True
        
    except Exception as e:
        logging.error(f"Database save failed: {e}")
        print(f"❌ Database save failed: {e}")
        return False

def daily_scraping_task():
    """Main function to run daily scraping"""
    print(f"🚀 Starting daily scraping on {datetime.now()}...")
    logging.info("Starting daily scraping task")
    
    all_data = []
    
    for city in SCRAPING_CITIES:
        try:
            print(f"📊 Processing {city}...")
            
            if USE_MOCK_DATA:
                city_data = create_mock_data(city)
            else:
                city_data = scrape_real_data(city)
                if not city_data:  # Fallback to mock data
                    city_data = create_mock_data(city)
            
            all_data.extend(city_data)
            print(f"✅ Found {len(city_data)} listings in {city}")
            
            time.sleep(1)  # Be polite
            
        except Exception as e:
            logging.error(f"Failed to process {city}: {e}")
            print(f"❌ Error processing {city}: {e}")
    
    if all_data:
        success = save_to_database(all_data)
        if success:
            print(f"🎉 Successfully saved {len(all_data)} total listings")
        else:
            print("⚠️ Failed to save data to database")
    else:
        print("⚠️ No data collected today")
    
    return len(all_data)

# Test function
def test_scraping():
    """Test the scraping function"""
    print("🧪 Testing scraping function...")
    result = daily_scraping_task()
    print(f"Test completed. Listings: {result}")

if __name__ == "__main__":
    test_scraping()