from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from datetime import datetime
import sqlite3
import os
import sys
import logging
from src.map_generator import create_property_map, create_city_comparison_map

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from config import MODEL_SAVE_PATH, DATABASE_PATH

app = Flask(__name__)
logging.basicConfig(
    filename='logs/app.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_latest_model():
    try:
        if os.path.exists(MODEL_SAVE_PATH):
            return joblib.load(MODEL_SAVE_PATH)
        else:
            # Train initial model if not exists
            from src.auto_retrain import create_initial_model
            create_initial_model()
            return joblib.load(MODEL_SAVE_PATH)
    except Exception as e:
        logging.error(f"Model loading failed: {e}")
        return None

@app.route('/')
def home():
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        
        # Get model info
        model_info = conn.execute('''
            SELECT * FROM model_performance 
            ORDER BY train_date DESC LIMIT 1
        ''').fetchone()
        
        # Get stats
        total_listings = conn.execute('SELECT COUNT(*) FROM daily_listings').fetchone()[0]
        cities_count = conn.execute('SELECT COUNT(DISTINCT city) FROM daily_listings').fetchone()[0]
        
        conn.close()
        
        return render_template('index.html', 
                             model_info=model_info,
                             total_listings=total_listings,
                             cities_count=cities_count)
                             
    except Exception as e:
        logging.error(f"Home route error: {e}")
        return render_template('index.html', error=str(e))

# Replace the predict function in app.py with this:
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Try to load the simple model first
        try:
            model = joblib.load('models/simple_model.joblib')
        except:
            # Fallback to basic calculation
            model = None
        
        data = request.json
        bedrooms = float(data.get('bedrooms', 3))
        bathrooms = float(data.get('bathrooms', 2))
        sqft = float(data.get('sqft', 2000))
        
        if model:
            # Use ML model
            prediction = model.predict([[bedrooms, bathrooms, sqft]])[0]
        else:
            # Basic calculation fallback
            base_price = 500000
            prediction = base_price + (bedrooms * 50000) + (bathrooms * 30000) + (sqft * 100)
        
        return jsonify({
            'predicted_price': round(prediction, 2),
            'currency': 'USD',
            'timestamp': datetime.now().isoformat(),
            'model_type': 'ml_model' if model else 'basic_calculation'
        })
        
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

# ======== ADD ADVANCED PREDICTION ROUTES HERE ========

@app.route('/advanced-predict', methods=['POST'])
def advanced_predict():
    try:
        print("🎯 Advanced prediction endpoint called!")
        
        # Get the JSON data
        data = request.json
        print("Received data:", data)
        
        # Extract values with defaults
        bedrooms = float(data.get('bedrooms', 3))
        bathrooms = float(data.get('bathrooms', 2))
        sqft = float(data.get('sqft', 2000))
        city = data.get('city', 'los-angeles')
        lot_size = float(data.get('lot_size', 5000))
        year_built = float(data.get('year_built', 2000))
        school_score = float(data.get('school_score', 7.0))
        property_type = data.get('property_type', 'house')
        
        # Calculate price (simple formula for demo)
        base_prices = {
            'new-york': 850000, 'los-angeles': 750000, 'chicago': 450000,
            'miami': 550000, 'san-francisco': 950000
        }
        
        base_price = base_prices.get(city, 500000)
        price = (
            base_price +
            (bedrooms * 55000) +
            (bathrooms * 35000) +
            (sqft * 200) +
            (lot_size * 0.1) +
            ((2024 - year_built) * -2000) +  # Newer homes cost more
            (school_score * 25000)
        )
        
        # Property type adjustments
        if property_type == 'condo':
            price *= 0.8
        elif property_type == 'townhouse':
            price *= 0.9
        
        # Ensure reasonable price
        price = max(price, 100000)
        
        print(f"✅ Prediction: ${price:,.2f} for {city} ({property_type})")
        
        return jsonify({
            'predicted_price': round(price, 2),
            'currency': 'USD',
            'model_type': 'advanced',
            'city': city,
            'property_type': property_type,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/advanced-form')
def advanced_form():
    """Serve advanced prediction form"""
    return render_template('advanced_prediction.html')

@app.route('/api/stats')
def stats():
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        
        total_listings = conn.execute('SELECT COUNT(*) FROM daily_listings').fetchone()[0]
        cities_count = conn.execute('SELECT COUNT(DISTINCT city) FROM daily_listings').fetchone()[0]
        
        model_history = conn.execute('''
            SELECT train_date, accuracy FROM model_performance 
            ORDER BY train_date DESC LIMIT 5
        ''').fetchall()
        
        conn.close()
        
        return jsonify({
            'total_listings': total_listings,
            'cities_count': cities_count,
            'model_history': [
                {'date': row[0], 'accuracy': row[1]} for row in model_history
            ]
        })
        
    except Exception as e:
        logging.error(f"Stats error: {e}")
        return jsonify({'error': str(e)}), 500
    
@app.route('/map')
def property_map():
    """Serve property map page"""
    return render_template('maps/property_map.html')

@app.route('/city-map')
def city_map():
    """Serve city comparison map page"""
    return render_template('maps/city_comparison_map.html')

@app.route('/api/refresh-map')
def refresh_map():
    """Refresh map data"""
    try:
        map_path = create_property_map()
        if map_path:
            return jsonify({'success': True, 'message': 'Map refreshed successfully'})
        else:
            return jsonify({'success': False, 'message': 'Map refresh failed'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    app.run(host='0.0.0.0', port=5000, debug=True)


# Add new routes for advanced prediction
