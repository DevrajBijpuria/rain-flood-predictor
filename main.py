"""
Main script for Rain and Flood Prediction
Simple command-line interface
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).parent))

from src.predict import make_prediction
from config import INDIAN_STATES

def print_banner():
    """Print welcome banner"""
    print("\n" + "="*70)
    print("🌦️  RAIN AND FLOOD PREDICTION SYSTEM FOR INDIA")
    print("="*70)

def get_user_input():
    """Get input from user"""
    
    print("\n📍 AVAILABLE STATES:")
    for i, state in enumerate(sorted(INDIAN_STATES), 1):
        print(f"   {i:2d}. {state}")
    
    # Get state
    while True:
        try:
            state_num = int(input("\nEnter state number (1-28): "))
            if 1 <= state_num <= len(INDIAN_STATES):
                state = sorted(INDIAN_STATES)[state_num - 1]
                break
            else:
                print("❌ Invalid number. Please choose 1-28.")
        except ValueError:
            print("❌ Please enter a valid number.")
    
    # Get date
    print(f"\n📅 PREDICTION DATE:")
    print(f"   Today: {datetime.now().date()}")
    print(f"   You can predict up to 30 days in advance")
    
    while True:
        date_input = input("\nEnter date (YYYY-MM-DD) or press Enter for tomorrow: ").strip()
        
        if not date_input:
            date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
            break
        
        try:
            pred_date = datetime.strptime(date_input, '%Y-%m-%d')
            if pred_date.date() < datetime.now().date():
                print("❌ Please enter a future date.")
            elif pred_date.date() > (datetime.now() + timedelta(days=30)).date():
                print("❌ Date too far in future. Maximum 30 days ahead.")
            else:
                date = date_input
                break
        except ValueError:
            print("❌ Invalid format. Please use YYYY-MM-DD (e.g., 2024-07-15)")
    
    return state, date

def main():
    """Main function"""
    print_banner()
    
    # Check if models are trained
    model_path = Path(__file__).parent / 'models' / 'rain_model.pkl'
    
    if not model_path.exists():
        print("\n⚠️  Models not found!")
        print("\n🔧 Training models for the first time...")
        print("   This may take a few minutes...\n")
        
        from src.train import train_models
        train_models()
        
        print("\n✅ Setup complete! Now making your prediction...\n")
    
    # Get user input
    state, date = get_user_input()
    
    # Make prediction
    print("\n🔮 Analyzing data and making prediction...")
    make_prediction(state, date)
    
    # Ask for another prediction
    while True:
        again = input("\n🔄 Make another prediction? (y/n): ").strip().lower()
        if again == 'y':
            print("\n" + "-"*70)
            state, date = get_user_input()
            make_prediction(state, date)
        elif again == 'n':
            print("\n👋 Thank you for using Rain and Flood Predictor!")
            print("="*70 + "\n")
            break
        else:
            print("❌ Please enter 'y' or 'n'")

if __name__ == '__main__':
    main()