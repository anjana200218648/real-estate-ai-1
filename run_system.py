import threading
import time
import schedule
from datetime import datetime
import logging
import os
import sys

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.scraper import daily_scraping_task
from src.auto_retrain import retrain_model_task
from app import app
from config import SCRAPING_TIME, RETRAIN_TIME

# Setup logging
logging.basicConfig(
    filename='logs/system.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def run_scheduler():
    """Run the scheduling system"""
    try:
        print("🕒 Starting scheduler...")
        logging.info("Scheduler started")
        
        # Schedule tasks
        schedule.every().day.at(SCRAPING_TIME).do(daily_scraping_task)
        schedule.every().sunday.at(RETRAIN_TIME).do(retrain_model_task)
        
        # Run immediately for testing
        print("🚀 Running initial tasks...")
        daily_scraping_task()
        retrain_model_task()
        
        print("✅ Scheduler started successfully!")
        
        while True:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
            
    except Exception as e:
        logging.error(f"Scheduler failed: {e}")
        print(f"❌ Scheduler error: {e}")

def main():
    """Main function to start the entire system"""
    try:
        print("🏠 Starting Real Estate AI System...")
        print(f"📅 Scraping time: {SCRAPING_TIME}")
        print(f"🤖 Retrain time: {RETRAIN_TIME}")
        
        # Initialize database
        from src.database import init_database
        init_database()
        
        # Start scheduler in background thread
        scheduler_thread = threading.Thread(target=run_scheduler)
        scheduler_thread.daemon = True
        scheduler_thread.start()
        
        print("✅ System started successfully!")
        print("🌐 Starting web server...")
        logging.info("Web application starting")
        
        # Start Flask app
        app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
        
    except Exception as e:
        logging.error(f"Main system failed: {e}")
        print(f"❌ System startup failed: {e}")

if __name__ == '__main__':
    main()