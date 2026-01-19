# Database Configuration
DATABASE_PATH = 'real_estate.db'

# Scraping Configuration
SCRAPING_CITIES = ["new-york", "los-angeles", "chicago", "miami"]
SCRAPING_INTERVAL = 86400  # 24 hours in seconds
SCRAPING_TIME = "02:00"   # Run at 2:00 AM daily

# Model Configuration
MODEL_SAVE_PATH = 'models/latest_model.joblib'
MODEL_VERSIONS_PATH = 'models/model_versions/'
RETRAIN_INTERVAL = 604800  # 7 days in seconds
RETRAIN_TIME = "03:00"    # Run at 3:00 AM weekly

# API Configuration
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = True

# Paths
DATA_RAW_PATH = 'data/raw/'
DATA_PROCESSED_PATH = 'data/processed/'
DATA_HISTORICAL_PATH = 'data/historical/'
LOG_PATH = 'logs/scraping.log'

# Feature flags
USE_MOCK_DATA = True  # Set to False for real scraping

# Add to config.py
ADVANCED_FEATURES = [
    'bedrooms', 'bathrooms', 'sqft', 'year_built', 'lot_size',
    'property_type', 'zip_code', 'school_score', 'crime_rate',
    'walk_score', 'median_income', 'renovation_year'
]

# Property types
PROPERTY_TYPES = ['house', 'condo', 'townhouse', 'apartment']

# City data (example - you can expand this)
CITY_DATA = {
    'new-york': {
        'median_income': 75000,
        'crime_rate': 2.5,  # Scale 1-10 (1=low crime)
        'school_score': 8.2,  # Scale 1-10
        'walk_score': 88.5
    },
    'los-angeles': {
        'median_income': 65000,
        'crime_rate': 3.2,
        'school_score': 7.8,
        'walk_score': 76.3
    },
    # Add more cities...
}