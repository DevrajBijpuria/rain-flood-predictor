"""Configuration file"""

import os
from pathlib import Path

# Directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'models'

# Create directories
DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Indian States
INDIAN_STATES = [
    'Andhra Pradesh', 'Arunachal Pradesh', 'Assam', 'Bihar', 'Chhattisgarh',
    'Goa', 'Gujarat', 'Haryana', 'Himachal Pradesh', 'Jharkhand',
    'Karnataka', 'Kerala', 'Madhya Pradesh', 'Maharashtra', 'Manipur',
    'Meghalaya', 'Mizoram', 'Nagaland', 'Odisha', 'Punjab',
    'Rajasthan', 'Sikkim', 'Tamil Nadu', 'Telangana', 'Tripura',
    'Uttar Pradesh', 'Uttarakhand', 'West Bengal'
]

# Model Configuration
RAIN_MODEL_CONFIG = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'random_state': 42
}

FLOOD_MODEL_CONFIG = {
    'n_estimators': 100,
    'max_depth': 10,
    'random_state': 42
}

# Feature Configuration
ROLLING_WINDOWS = [7, 15, 30]
LAG_DAYS = [1, 3, 7, 14]
MONSOON_MONTHS = [6, 7, 8, 9]

# Thresholds
LIGHT_RAIN_THRESHOLD = 2.5      # mm
HEAVY_RAIN_THRESHOLD = 64.5     # mm
FLOOD_RISK_7D = 200             # mm in 7 days
FLOOD_RISK_1D = 100             # mm in 1 day