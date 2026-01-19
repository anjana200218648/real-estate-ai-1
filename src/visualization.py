import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
from datetime import datetime, timedelta
import os
import sys
import logging
import json

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from config import DATABASE_PATH

# Setup logging
logging.basicConfig(
    filename='logs/visualization.log', 
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def get_visualization_data():
    """
    Get data for visualization
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        
        # Get recent listings with proper cleaning
        listings_query = """
            SELECT city, price, details, scrape_date 
            FROM daily_listings 
            WHERE date(scrape_date) >= date('now', '-30 days')
            AND price IS NOT NULL 
            AND price != '' 
            AND price != 'N/A'
            LIMIT 1000
        """
        listings_df = pd.read_sql_query(listings_query, conn)
        
        # Get model performance
        model_query = """
            SELECT train_date, accuracy 
            FROM model_performance 
            ORDER BY train_date DESC LIMIT 10
        """
        model_df = pd.read_sql_query(model_query, conn)
        
        conn.close()
        
        return listings_df, model_df
        
    except Exception as e:
        logging.error(f"Error getting visualization data: {e}")
        return pd.DataFrame(), pd.DataFrame()

def clean_price_data(df):
    """
    Clean price data for visualization
    """
    try:
        if df.empty:
            return df
            
        df_clean = df.copy()
        
        # Clean price - handle different formats
        def clean_price_value(price_str):
            if isinstance(price_str, (int, float)):
                return float(price_str)
            if isinstance(price_str, str):
                # Remove $, commas, and any non-numeric characters except decimal point
                cleaned = ''.join(c for c in price_str if c.isdigit() or c == '.')
                try:
                    return float(cleaned) if cleaned else np.nan
                except ValueError:
                    return np.nan
            return np.nan
        
        df_clean['price_clean'] = df_clean['price'].apply(clean_price_value)
        df_clean = df_clean[df_clean['price_clean'].notna()]
        df_clean = df_clean[(df_clean['price_clean'] > 10000) & (df_clean['price_clean'] < 10000000)]
        
        return df_clean
        
    except Exception as e:
        logging.error(f"Error cleaning price data: {e}")
        return pd.DataFrame()

def generate_price_distribution_chart(listings_df):
    """
    Generate interactive price distribution chart
    """
    try:
        if listings_df.empty:
            return None
            
        # Create price distribution chart
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Price Distribution by City',
                'Average Price by City',
                'Price Range by City',
                'Price Density Distribution'
            ),
            specs=[[{"type": "box"}, {"type": "bar"}],
                   [{"type": "box"}, {"type": "histogram"}]]
        )
        
        # 1. Box plot by city
        cities = listings_df['city'].unique()
        for i, city in enumerate(cities):
            city_data = listings_df[listings_df['city'] == city]['price_clean']
            fig.add_trace(
                go.Box(y=city_data, name=city.title(), showlegend=False),
                row=1, col=1
            )
        
        # 2. Bar chart - average price by city
        avg_prices = listings_df.groupby('city')['price_clean'].mean().reset_index()
        fig.add_trace(
            go.Bar(
                x=avg_prices['city'],
                y=avg_prices['price_clean'],
                text=avg_prices['price_clean'].round(0).astype(int),
                texttemplate='$%{text:,}',
                textposition='auto',
                marker_color='lightblue'
            ),
            row=1, col=2
        )
        
        # 3. Violin plot for price distribution
        fig.add_trace(
            go.Violin(
                y=listings_df['price_clean'],
                box_visible=True,
                line_color='black',
                fillcolor='lightgreen',
                opacity=0.6,
                name='Overall Distribution'
            ),
            row=2, col=1
        )
        
        # 4. Histogram for price density
        fig.add_trace(
            go.Histogram(
                x=listings_df['price_clean'],
                nbinsx=50,
                marker_color='orange',
                opacity=0.7,
                name='Price Density'
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text='🏠 Real Estate Price Analysis Dashboard',
            height=800,
            showlegend=False,
            template='plotly_white'
        )
        
        # Update axis labels
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_xaxes(title_text="City", row=1, col=2)
        fig.update_yaxes(title_text="Price ($)", row=1, col=2)
        fig.update_yaxes(title_text="Price ($)", row=2, col=1)
        fig.update_xaxes(title_text="Price ($)", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        # Save chart
        os.makedirs('static/charts', exist_ok=True)
        chart_path = 'static/charts/price_dashboard.html'
        fig.write_html(chart_path)
        
        return chart_path
        
    except Exception as e:
        logging.error(f"Error generating price distribution chart: {e}")
        return None

def generate_city_comparison_chart(listings_df):
    """
    Generate city comparison chart
    """
    try:
        if listings_df.empty:
            return None
            
        # Calculate statistics for each city
        city_stats = listings_df.groupby('city')['price_clean'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).reset_index()
        
        city_stats['mean'] = city_stats['mean'].round(0)
        city_stats['median'] = city_stats['median'].round(0)
        
        # Create comparison chart
        fig = go.Figure()
        
        # Add mean price bars
        fig.add_trace(go.Bar(
            x=city_stats['city'],
            y=city_stats['mean'],
            name='Average Price',
            text=city_stats['mean'].apply(lambda x: f'${x:,.0f}'),
            textposition='auto',
            marker_color='skyblue'
        ))
        
        # Add error bars showing range
        fig.add_trace(go.Scatter(
            x=city_stats['city'],
            y=city_stats['mean'],
            error_y=dict(
                type='data',
                array=city_stats['std'],
                visible=True
            ),
            mode='markers',
            name='Price Variability',
            marker=dict(color='red', size=8)
        ))
        
        fig.update_layout(
            title='🏙️ Average Home Prices by City with Variability',
            xaxis_title='City',
            yaxis_title='Price ($)',
            template='plotly_white',
            hovermode='x unified'
        )
        
        # Save chart
        chart_path = 'static/charts/city_comparison.html'
        fig.write_html(chart_path)
        
        return chart_path
        
    except Exception as e:
        logging.error(f"Error generating city comparison chart: {e}")
        return None

def generate_price_trend_chart(listings_df):
    """
    Generate price trend over time chart
    """
    try:
        if listings_df.empty or 'scrape_date' not in listings_df.columns:
            return None
            
        # Convert date and group by date
        listings_df['scrape_date'] = pd.to_datetime(listings_df['scrape_date'])
        daily_prices = listings_df.groupby(['scrape_date', 'city'])['price_clean'].mean().reset_index()
        
        # Create trend chart
        fig = px.line(
            daily_prices,
            x='scrape_date',
            y='price_clean',
            color='city',
            title='📈 Daily Average Price Trends by City',
            labels={'price_clean': 'Average Price ($)', 'scrape_date': 'Date'},
            template='plotly_white'
        )
        
        # Add trendlines
        for city in daily_prices['city'].unique():
            city_data = daily_prices[daily_prices['city'] == city]
            if len(city_data) > 1:
                z = np.polyfit(range(len(city_data)), city_data['price_clean'], 1)
                p = np.poly1d(z)
                fig.add_trace(go.Scatter(
                    x=city_data['scrape_date'],
                    y=p(range(len(city_data))),
                    mode='lines',
                    line=dict(dash='dash', width=2),
                    name=f'{city} Trend',
                    showlegend=False
                ))
        
        chart_path = 'static/charts/price_trends.html'
        fig.write_html(chart_path)
        
        return chart_path
        
    except Exception as e:
        logging.error(f"Error generating price trend chart: {e}")
        return None

def generate_price_charts():
    """
    Generate all price distribution charts
    """
    try:
        listings_df, model_df = get_visualization_data()
        
        if listings_df.empty:
            logging.warning("No data available for visualization")
            return None, None, None, None
        
        # Clean the data
        cleaned_df = clean_price_data(listings_df)
        if cleaned_df.empty:
            logging.warning("No valid data after cleaning")
            return None, None, None, None
        
        # Generate all charts
        dashboard_chart = generate_price_distribution_chart(cleaned_df)
        comparison_chart = generate_city_comparison_chart(cleaned_df)
        trend_chart = generate_price_trend_chart(cleaned_df)
        
        logging.info("All price charts generated successfully")
        return dashboard_chart, comparison_chart, trend_chart, cleaned_df
        
    except Exception as e:
        logging.error(f"Error generating charts: {e}")
        return None, None, None, None

def create_summary_stats():
    """
    Create comprehensive summary statistics
    """
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        
        # Basic stats
        total_listings = conn.execute("SELECT COUNT(*) FROM daily_listings").fetchone()[0]
        total_cities = conn.execute("SELECT COUNT(DISTINCT city) FROM daily_listings").fetchone()[0]
        
        # Price statistics
        price_query = """
            SELECT 
                city,
                COUNT(*) as count,
                AVG(CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS FLOAT)) as avg_price,
                MIN(CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS FLOAT)) as min_price,
                MAX(CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS FLOAT)) as max_price,
                MEDIAN(CAST(REPLACE(REPLACE(price, '$', ''), ',', '') AS FLOAT)) as median_price
            FROM daily_listings 
            WHERE price IS NOT NULL 
            AND price != '' 
            GROUP BY city
        """
        
        city_stats = []
        for row in conn.execute(price_query).fetchall():
            city_stats.append({
                'city': row[0],
                'count': row[1],
                'avg_price': round(row[2]) if row[2] else 0,
                'min_price': round(row[3]) if row[3] else 0,
                'max_price': round(row[4]) if row[4] else 0,
                'median_price': round(row[5]) if row[5] else 0
            })
        
        conn.close()
        
        stats = {
            'total_listings': total_listings,
            'total_cities': total_cities,
            'city_stats': city_stats,
            'overall_avg_price': round(sum(s['avg_price'] for s in city_stats) / len(city_stats)) if city_stats else 0
        }
        
        return stats
        
    except Exception as e:
        logging.error(f"Error creating summary stats: {e}")
        return {}

# Test function
def test_visualization():
    """Test visualization functions with beautiful output"""
    print("🎨 Testing Price Distribution Visualization...")
    print("=" * 50)
    
    # Generate charts
    dashboard_chart, comparison_chart, trend_chart, cleaned_df = generate_price_charts()
    
    print("\n📊 Charts Generated:")
    print("├── Price Dashboard:", "✅" if dashboard_chart else "❌")
    print("├── City Comparison:", "✅" if comparison_chart else "❌")
    print("└── Price Trends:", "✅" if trend_chart else "❌")
    
    if cleaned_df is not None and not cleaned_df.empty:
        print(f"\n📈 Data Summary:")
        print(f"├── Total Listings: {len(cleaned_df):,}")
        print(f"├── Cities: {cleaned_df['city'].nunique()}")
        print(f"├── Average Price: ${cleaned_df['price_clean'].mean():,.0f}")
        print(f"├── Minimum Price: ${cleaned_df['price_clean'].min():,.0f}")
        print(f"└── Maximum Price: ${cleaned_df['price_clean'].max():,.0f}")
        
        print(f"\n🏙️ Prices by City:")
        for city in cleaned_df['city'].unique():
            city_data = cleaned_df[cleaned_df['city'] == city]
            print(f"   ├── {city.title():<12}: ${city_data['price_clean'].mean():,.0f} (n={len(city_data)})")
    
    # Get detailed stats
    stats = create_summary_stats()
    if stats:
        print(f"\n📋 Database Statistics:")
        print(f"├── Total Records: {stats['total_listings']:,}")
        print(f"├── Cities Tracked: {stats['total_cities']}")
        print(f"└── Overall Average: ${stats.get('overall_avg_price', 0):,}")
    
    print("\n✨ Open these files in your browser to view charts:")
    if dashboard_chart:
        print(f"   🌐 {os.path.abspath(dashboard_chart)}")
    if comparison_chart:
        print(f"   🌐 {os.path.abspath(comparison_chart)}")
    if trend_chart:
        print(f"   🌐 {os.path.abspath(trend_chart)}")

if __name__ == "__main__":
    test_visualization()