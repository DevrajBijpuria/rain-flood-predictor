"""Make predictions"""

import pandas as pd
from pathlib import Path
import sys
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))

from src.model import RainFloodPredictor
from config import DATA_DIR, INDIAN_STATES

def print_result(result):
    """Print prediction result in a formatted way"""
    if 'error' in result:
        print(f"\n❌ ERROR: {result['error']}\n")
        return
    
    print("\n" + "="*70)
    print("🌦️  RAIN AND FLOOD PREDICTION RESULT")
    print("="*70)
    
    print(f"\n📍 LOCATION & DATE:")
    print(f"   State: {result['state']}")
    print(f"   Date:  {result['date']}")
    
    print(f"\n🌧️  RAIN PREDICTION:")
    rain_emoji = "🌧️" if result['rain_prediction'] == 'Rain Expected' else "☀️"
    print(f"   Status:      {rain_emoji} {result['rain_prediction']}")
    print(f"   Probability: {result['rain_probability']:.2f}%")
    
    print(f"\n🌊 FLOOD RISK:")
    flood_emoji = "⚠️" if result['flood_risk'] == 'High Risk' else "✅"
    print(f"   Status:      {flood_emoji} {result['flood_risk']}")
    print(f"   Probability: {result['flood_probability']:.2f}%")
    
    print(f"\n📊 RECENT WEATHER DATA:")
    print(f"   Last 7 days rainfall:  {result['recent_7d_rainfall']:.2f} mm")
    print(f"   Last 30 days rainfall: {result['recent_30d_rainfall']:.2f} mm")
    print(f"   Average temperature:   {result['avg_temperature']:.1f}°C")
    print(f"   Average humidity:      {result['avg_humidity']:.1f}%")
    
    print("\n" + "="*70)
    
    # Interpretation
    print("\n💡 INTERPRETATION:")
    if result['rain_probability'] > 70:
        print("   ⚠️  High chance of rain - Keep umbrella ready!")
    elif result['rain_probability'] > 40:
        print("   ⚡ Moderate chance of rain - Stay prepared")
    else:
        print("   ☀️  Low chance of rain - Likely to be dry")
    
    if result['flood_probability'] > 50:
        print("   🚨 FLOOD ALERT - Take necessary precautions!")
    elif result['flood_probability'] > 25:
        print("   ⚠️  Monitor weather updates closely")
    else:
        print("   ✅ Flood risk is minimal")
    
    print("\n")

def make_prediction(state, date):
    """Make a prediction for given state and date"""
    
    # Load historical data
    data_path = DATA_DIR / 'historical_data.csv'
    if not data_path.exists():
        print("❌ No historical data found! Please run training first.")
        print("   Run: python src/train.py")
        return
    
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    
    # Load model
    predictor = RainFloodPredictor()
    try:
        predictor.load_models()
    except FileNotFoundError:
        print("❌ Models not found! Please train the model first.")
        print("   Run: python src/train.py")
        return
    
    # Make prediction
    result = predictor.predict(state, date, df)
    print_result(result)

if __name__ == '__main__':
    # Example usage
    make_prediction('Maharashtra', '2024-07-15')