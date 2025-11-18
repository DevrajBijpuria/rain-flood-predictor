"""Train the models"""

import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.model import RainFloodPredictor
from src.data_generator import generate_sample_data
from config import DATA_DIR

def train_models():
    """Train and save models"""
    
    # Check if data exists
    data_path = DATA_DIR / 'historical_data.csv'
    
    if not data_path.exists():
        print("❌ No historical data found!")
        print("📊 Generating sample data...\n")
        df = generate_sample_data()
    else:
        print("📂 Loading existing historical data...")
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        print(f"   Loaded {len(df):,} records\n")
    
    # Train model
    predictor = RainFloodPredictor()
    predictor.train(df)
    
    # Save models
    predictor.save_models()
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE - Models are ready for predictions!")
    print("="*60)

if __name__ == '__main__':
    train_models()