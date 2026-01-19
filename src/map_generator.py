import folium
from folium.plugins import MarkerCluster, HeatMap
import pandas as pd
import sqlite3
import random
import logging
import os
from datetime import datetime

# Setup logging
logging.basicConfig(
    filename='logs/map.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# City coordinates (latitude, longitude) with better coverage
CITY_COORDINATES = {
    'new-york': (40.7128, -74.0060),
    'los-angeles': (34.0522, -118.2437),
    'chicago': (41.8781, -87.6298),
    'miami': (25.7617, -80.1918),
    'san-francisco': (37.7749, -122.4194),
    'boston': (42.3601, -71.0589),
    'seattle': (47.6062, -122.3321),
    'austin': (30.2672, -97.7431),
    'denver': (39.7392, -104.9903),
    'atlanta': (33.7490, -84.3880)
}

def create_mock_property_data():
    """Create mock property data for testing"""
    mock_data = []
    cities = list(CITY_COORDINATES.keys())
    
    for i in range(50):
        city = random.choice(cities)
        price = random.randint(200000, 1500000)
        bedrooms = random.randint(1, 5)
        bathrooms = random.randint(1, 4)
        sqft = random.randint(800, 4000)
        
        mock_data.append({
            'address': f'{random.randint(100, 999)} {random.choice(["Main", "Oak", "Maple", "Park"])} St, {city.title()}',
            'price': f'${price:,}',
            'details': f'{bedrooms} bd, {bathrooms} ba, {sqft} sqft',
            'city': city,
            'scrape_date': datetime.now().strftime('%Y-%m-%d')
        })
    
    return pd.DataFrame(mock_data)

def generate_random_coordinates(city, count=1):
    """Generate random coordinates within a city area"""
    if city not in CITY_COORDINATES:
        # Default to center of US if city not found
        return [(39.8283, -98.5795)]
    
    base_lat, base_lon = CITY_COORDINATES[city]
    coordinates = []
    
    for _ in range(count):
        # Add some randomness to coordinates (approx. 10-20km range)
        lat = base_lat + random.uniform(-0.1, 0.1)
        lon = base_lon + random.uniform(-0.1, 0.1)
        coordinates.append((lat, lon))
    
    return coordinates

def clean_price(price_str):
    """Clean price string to numeric value"""
    if isinstance(price_str, (int, float)):
        return float(price_str)
    if isinstance(price_str, str):
        try:
            # Remove $ and commas, then convert to float
            cleaned = price_str.replace('$', '').replace(',', '')
            return float(cleaned) if cleaned else 0
        except (ValueError, AttributeError):
            return 0
    return 0

def get_property_data(limit=100):
    """Get property data from database or create mock data"""
    try:
        conn = sqlite3.connect('real_estate.db')
        query = f"""
            SELECT address, price, details, city, scrape_date 
            FROM daily_listings 
            WHERE price IS NOT NULL 
            AND price != '' 
            LIMIT {limit}
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            print("📝 No data in database, creating mock data...")
            df = create_mock_property_data()
        
        return df
        
    except Exception as e:
        print(f"❌ Database error, using mock data: {e}")
        return create_mock_property_data()

def create_property_map():
    """Create interactive property map"""
    try:
        print("🗺️ Creating property map...")
        
        # Get property data
        df = get_property_data(30)
        
        if df.empty:
            print("❌ No data available for map")
            return None
        
        print(f"📊 Using {len(df)} properties for map")
        
        # Create base map centered on US
        m = folium.Map(
            location=[39.8283, -98.5795], 
            zoom_start=4,
            tiles='OpenStreetMap'
        )
        
        # Add different tile layers WITH ATTRIBUTION
        folium.TileLayer(
            'Stamen Terrain',
            attr='Stamen Terrain'
        ).add_to(m)
        
        folium.TileLayer(
            'CartoDB positron',
            attr='CartoDB Positron'
        ).add_to(m)
        
        folium.LayerControl().add_to(m)
        
        # Create marker cluster
        marker_cluster = MarkerCluster(
            name='All Properties',
            overlay=True
        ).add_to(m)
        
        # Add properties to map
        for _, row in df.iterrows():
            city = row['city']
            price = clean_price(row['price'])
            
            # Generate random coordinates for this city
            coords = generate_random_coordinates(city, 1)[0]
            
            # Determine marker color based on price
            if price > 1000000:
                color = 'red'
                icon_color = 'red'
            elif price > 500000:
                color = 'orange'
                icon_color = 'orange'
            else:
                color = 'green'
                icon_color = 'green'
            
            # Create popup content
            popup_html = f"""
            <div style="width: 250px;">
                <h3 style="color: {color}; margin: 5px 0;">🏠 {city.title()}</h3>
                <p><strong>Price:</strong> ${price:,.0f}</p>
                <p><strong>Address:</strong> {row['address']}</p>
                <p><strong>Details:</strong> {row['details']}</p>
                <p><strong>Date:</strong> {row['scrape_date']}</p>
            </div>
            """
            
            # Create marker
            folium.Marker(
                location=coords,
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"${price:,.0f} - {city.title()}",
                icon=folium.Icon(
                    color=icon_color,
                    icon='home',
                    prefix='fa'
                )
            ).add_to(marker_cluster)
        
        # Add heatmap layer if we have enough data
        if len(df) > 5:
            heat_data = []
            for _, row in df.iterrows():
                city = row['city']
                price = clean_price(row['price'])
                coords = generate_random_coordinates(city, 1)[0]
                weight = min(price / 500000, 5)  # Normalize for heatmap
                heat_data.append([coords[0], coords[1], weight])
            
            HeatMap(
                heat_data,
                name='Price Heatmap',
                min_opacity=0.2,
                max_zoom=18,
                radius=20,
                blur=15,
                gradient={0.4: 'blue', 0.65: 'lime', 1: 'red'}
            ).add_to(m)
        
        # Add measure control
        folium.plugins.MeasureControl().add_to(m)
        
        # Add fullscreen control
        folium.plugins.Fullscreen().add_to(m)
        
        # Create maps directory if it doesn't exist
        os.makedirs('templates/maps', exist_ok=True)
        
        # Save map
        map_path = 'templates/maps/property_map.html'
        m.save(map_path)
        
        print(f"✅ Property map created successfully: {map_path}")
        return map_path
        
    except Exception as e:
        print(f"❌ Error creating property map: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_city_comparison_map():
    """Create map showing average prices by city"""
    try:
        print("🏙️ Creating city comparison map...")
        
        df = get_property_data(50)
        
        if df.empty:
            print("❌ No data for city comparison map")
            return None
        
        # Calculate average price by city
        city_stats = []
        for city, group in df.groupby('city'):
            prices = group['price'].apply(clean_price)
            avg_price = prices.mean() if not prices.empty else 0
            city_stats.append({
                'city': city,
                'avg_price': avg_price,
                'count': len(group)
            })
        
        # Create map
        m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
        
        # Add city markers
        for stats in city_stats:
            city = stats['city']
            avg_price = stats['avg_price']
            count = stats['count']
            
            if city in CITY_COORDINATES:
                coords = CITY_COORDINATES[city]
                
                # Size based on average price
                radius = min(max(avg_price / 100000, 5), 20)
                
                # Color based on price range
                if avg_price > 800000:
                    color = 'red'
                elif avg_price > 500000:
                    color = 'orange'
                else:
                    color = 'green'
                
                # Create circle marker
                folium.CircleMarker(
                    location=coords,
                    radius=radius,
                    popup=f"""
                    <div style="width: 200px;">
                        <h3 style="color: {color}; margin: 0;">{city.title()}</h3>
                        <p><strong>Avg Price:</strong> ${avg_price:,.0f}</p>
                        <p><strong>Properties:</strong> {count}</p>
                    </div>
                    """,
                    tooltip=f"{city.title()}: ${avg_price:,.0f}",
                    color=color,
                    fill=True,
                    fillColor=color,
                    fillOpacity=0.6
                ).add_to(m)
                
                # Add city label
                folium.Marker(
                    location=coords,
                    icon=folium.DivIcon(
                        html=f'<div style="font-weight: bold; color: {color};">{city.title()}</div>'
                    ),
                    tooltip=city.title()
                ).add_to(m)
        
        # Create maps directory if it doesn't exist
        os.makedirs('templates/maps', exist_ok=True)
        
        # Save map
        map_path = 'templates/maps/city_comparison_map.html'
        m.save(map_path)
        
        print(f"✅ City comparison map created: {map_path}")
        return map_path
        
    except Exception as e:
        print(f"❌ Error creating city comparison map: {e}")
        import traceback
        traceback.print_exc()
        return None

# Test function
def test_map_creation():
    """Test map creation with detailed output"""
    print("=" * 50)
    print("🗺️ Testing Map Creation")
    print("=" * 50)
    
    # Check if database exists and has data
    try:
        conn = sqlite3.connect('real_estate.db')
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        print("📋 Database tables:", [table[0] for table in tables])
        
        cursor.execute("SELECT COUNT(*) FROM daily_listings")
        count = cursor.fetchone()[0]
        print(f"📊 Listings in database: {count}")
        conn.close()
        
    except Exception as e:
        print(f"❌ Database check failed: {e}")
    
    # Create maps directory if it doesn't exist
    os.makedirs('templates/maps', exist_ok=True)
    
    # Create property map
    print("\n1. Creating Property Map...")
    property_map = create_property_map()
    if property_map:
        print(f"✅ SUCCESS: Property map created at {property_map}")
    else:
        print("❌ FAILED: Property map creation failed")
    
    # Create city comparison map
    print("\n2. Creating City Comparison Map...")
    city_map = create_city_comparison_map()
    if city_map:
        print(f"✅ SUCCESS: City map created at {city_map}")
    else:
        print("❌ FAILED: City map creation failed")
    
    print("\n" + "=" * 50)
    print("🎉 Map Creation Test Completed")
    print("=" * 50)

if __name__ == "__main__":
    test_map_creation()