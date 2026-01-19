"""
Real Estate AI Project - Source Modules
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__description__ = "AI-powered US Real Estate Price Prediction System"

# Import main functions for easy access
from .database import init_database, get_connection
from .scraper import daily_scraping_task, create_mock_data
from .auto_retrain import retrain_model_task
from .data_cleaning import clean_property_data
from .visualization import generate_price_charts

print(f"✅ Real Estate AI v{__version__} loaded successfully!")