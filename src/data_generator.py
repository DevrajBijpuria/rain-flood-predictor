"""Generate sample historical rainfall data"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import config from project root reliably whether this file is run
# as a script (`python src/data_generator.py`) or as a module.
try:
    from config import INDIAN_STATES, DATA_DIR
except ModuleNotFoundError:
    import sys
    from pathlib import Path

    # Add project root (one level up from the repository root) to sys.path
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from config import INDIAN_STATES, DATA_DIR

def get_season(month):
    """Get season based on month"""
    if month in [12, 1, 2]:
        return 'winter'
    elif month in [3, 4, 5]:
        return 'summer'
    elif month in [6, 7, 8, 9]:
        return 'monsoon'
    else:
        return 'post_monsoon'

def generate_sample_data(start_date='2015-01-01', end_date='2023-12-31'):
    """
    Generate sample rainfall data for Indian states
    In production, replace with real IMD data
    """
    print("Generating sample historical data...")
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    data = []
    
    for state in INDIAN_STATES:
        print(f"  Generating data for {state}...")
        np.random.seed(hash(state) % 10000)  # Different seed per state
        
        for date in dates:
            # Simulate monsoon effect
            monsoon_factor = 3.0 if date.month in [6, 7, 8, 9] else 1.0
            seasonal_factor = 1 + 0.5 * np.sin(date.month * np.pi / 6)
            
            # Generate rainfall with realistic patterns
            base_rainfall = np.random.gamma(2, 2) * monsoon_factor * seasonal_factor
            rainfall = max(0, base_rainfall + np.random.normal(0, 2))
            
            data.append({
                'date': date,
                'state': state,
                'rainfall_mm': round(rainfall, 2),
                'temperature': round(np.random.uniform(18, 38), 1),
                'humidity': round(np.random.uniform(40, 95), 1),
                'wind_speed': round(np.random.uniform(3, 30), 1)
            })
    
    df = pd.DataFrame(data)
    
    # Save to CSV
    output_path = DATA_DIR / 'historical_data.csv'
    df.to_csv(output_path, index=False)
    print(f"\n✅ Data generated and saved to: {output_path}")
    print(f"   Total records: {len(df):,}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"   States: {df['state'].nunique()}")
    
    return df

if __name__ == '__main__':
    generate_sample_data()