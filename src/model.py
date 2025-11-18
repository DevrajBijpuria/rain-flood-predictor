"""Rain and Flood Prediction Model"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

# Import config reliably whether run as a script or module
try:
    from config import (
        MODEL_DIR, RAIN_MODEL_CONFIG, FLOOD_MODEL_CONFIG,
        ROLLING_WINDOWS, LAG_DAYS, MONSOON_MONTHS,
        LIGHT_RAIN_THRESHOLD, HEAVY_RAIN_THRESHOLD,
        FLOOD_RISK_7D, FLOOD_RISK_1D
    )
except ModuleNotFoundError:
    import sys
    from pathlib import Path as _Path

    project_root = _Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from config import (
        MODEL_DIR, RAIN_MODEL_CONFIG, FLOOD_MODEL_CONFIG,
        ROLLING_WINDOWS, LAG_DAYS, MONSOON_MONTHS,
        LIGHT_RAIN_THRESHOLD, HEAVY_RAIN_THRESHOLD,
        FLOOD_RISK_7D, FLOOD_RISK_1D
    )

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

class RainFloodPredictor:
    """Rain and Flood Prediction Model"""
    
    def __init__(self):
        self.rain_model = None
        self.flood_model = None
        self.scaler = StandardScaler()
        self.state_encoder = LabelEncoder()
        self.season_encoder = LabelEncoder()
        self.feature_columns = None

    def _positive_class_prob(self, model, X_scaled):
        """Return probability for positive class (1) in a safe way.

        Handles cases where the classifier was trained with a single class
        (predict_proba returns a single-column array).
        """
        proba = model.predict_proba(X_scaled)[0]
        classes = list(model.classes_)

        if len(proba) == 1:
            # Only one class seen during training
            if classes[0] == 1:
                return 1.0
            else:
                return 0.0

        # Multiple classes present; find index of class '1'
        if 1 in classes:
            idx = classes.index(1)
            return proba[idx]

        # No class '1' in classes (all zeros), so probability of positive is 0
        return 0.0
    
    def engineer_features(self, df):
        """Create features from raw data"""
        df = df.copy()
        
        # Time features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['season'] = df['month'].apply(get_season)
        
        # Sort by state and date
        df = df.sort_values(['state', 'date'])
        
        # Rolling statistics
        for window in ROLLING_WINDOWS:
            df[f'rainfall_mean_{window}d'] = df.groupby('state')['rainfall_mm'].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f'rainfall_max_{window}d'] = df.groupby('state')['rainfall_mm'].transform(
                lambda x: x.rolling(window, min_periods=1).max()
            )
            df[f'rainfall_sum_{window}d'] = df.groupby('state')['rainfall_mm'].transform(
                lambda x: x.rolling(window, min_periods=1).sum()
            )
        
        # Lag features
        for lag in LAG_DAYS:
            df[f'rainfall_lag_{lag}d'] = df.groupby('state')['rainfall_mm'].shift(lag)
        
        # Monsoon indicator
        df['is_monsoon'] = df['month'].apply(lambda x: 1 if x in MONSOON_MONTHS else 0)
        
        # Target variables
        df['will_rain'] = (df['rainfall_mm'] > LIGHT_RAIN_THRESHOLD).astype(int)
        df['heavy_rain'] = (df['rainfall_mm'] > HEAVY_RAIN_THRESHOLD).astype(int)
        df['flood_risk'] = (
            (df['rainfall_sum_7d'] > FLOOD_RISK_7D) | 
            (df['rainfall_mm'] > FLOOD_RISK_1D)
        ).astype(int)
        
        return df
    
    def prepare_data(self, df, target='will_rain'):
        """Prepare data for training"""
        df = df.copy()
        
        # Encode categorical
        df['state_encoded'] = self.state_encoder.fit_transform(df['state'])
        df['season_encoded'] = self.season_encoder.fit_transform(df['season'])
        
        # Feature columns
        self.feature_columns = [
            'state_encoded', 'month', 'day_of_year', 'week_of_year',
            'season_encoded', 'is_monsoon', 'temperature', 'humidity', 'wind_speed',
            'rainfall_mean_7d', 'rainfall_mean_15d', 'rainfall_mean_30d',
            'rainfall_max_7d', 'rainfall_max_15d', 'rainfall_max_30d',
            'rainfall_sum_7d', 'rainfall_sum_15d', 'rainfall_sum_30d',
            'rainfall_lag_1d', 'rainfall_lag_3d', 'rainfall_lag_7d', 'rainfall_lag_14d'
        ]
        
        X = df[self.feature_columns]
        y = df[target]
        
        return X, y
    
    def train(self, df):
        """Train both models"""
        print("\n" + "="*60)
        print("TRAINING RAIN AND FLOOD PREDICTION MODELS")
        print("="*60)
        
        # Engineer features
        print("\n📊 Engineering features...")
        df = self.engineer_features(df)
        df = df.dropna()
        print(f"   Features created: {len(self.feature_columns) if self.feature_columns else 'pending'}")
        
        # Train Rain Model
        print("\n🌧️  Training Rain Prediction Model...")
        X_rain, y_rain = self.prepare_data(df, target='will_rain')
        X_train, X_test, y_train, y_test = train_test_split(
            X_rain, y_rain, test_size=0.2, random_state=42
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.rain_model = GradientBoostingClassifier(**RAIN_MODEL_CONFIG)
        self.rain_model.fit(X_train_scaled, y_train)
        
        y_pred = self.rain_model.predict(X_test_scaled)
        rain_accuracy = accuracy_score(y_test, y_pred)
        print(f"   Accuracy: {rain_accuracy:.2%}")
        
        # Train Flood Model
        print("\n🌊 Training Flood Prediction Model...")
        X_flood, y_flood = self.prepare_data(df, target='flood_risk')
        X_train, X_test, y_train, y_test = train_test_split(
            X_flood, y_flood, test_size=0.2, random_state=42
        )
        
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.flood_model = RandomForestClassifier(**FLOOD_MODEL_CONFIG)
        self.flood_model.fit(X_train_scaled, y_train)
        
        y_pred = self.flood_model.predict(X_test_scaled)
        flood_accuracy = accuracy_score(y_test, y_pred)
        print(f"   Accuracy: {flood_accuracy:.2%}")
        
        print("\n✅ Training completed successfully!")
        return rain_accuracy, flood_accuracy
    
    def predict(self, state, date, historical_df):
        """Make prediction"""
        # Engineer features
        historical_df = self.engineer_features(historical_df)
        
        # Get state data
        state_data = historical_df[historical_df['state'] == state].copy()
        state_data = state_data.sort_values('date')
        
        recent_data = state_data[state_data['date'] < pd.to_datetime(date)]
        
        if len(recent_data) == 0:
            return {"error": "Insufficient historical data for this state"}
        
        # Create feature vector
        pred_date = pd.to_datetime(date)
        
        last_7d = recent_data.tail(7)['rainfall_mm']
        last_15d = recent_data.tail(15)['rainfall_mm']
        last_30d = recent_data.tail(30)['rainfall_mm']
        
        # Build features
        features = {
            'state_encoded': self.state_encoder.transform([state])[0],
            'month': pred_date.month,
            'day_of_year': pred_date.timetuple().tm_yday,
            'week_of_year': pred_date.isocalendar()[1],
            'season_encoded': self.season_encoder.transform([get_season(pred_date.month)])[0],
            'is_monsoon': 1 if pred_date.month in MONSOON_MONTHS else 0,
            'temperature': recent_data.tail(1)['temperature'].values[0],
            'humidity': recent_data.tail(1)['humidity'].values[0],
            'wind_speed': recent_data.tail(1)['wind_speed'].values[0],
            'rainfall_mean_7d': last_7d.mean(),
            'rainfall_mean_15d': last_15d.mean(),
            'rainfall_mean_30d': last_30d.mean(),
            'rainfall_max_7d': last_7d.max(),
            'rainfall_max_15d': last_15d.max(),
            'rainfall_max_30d': last_30d.max(),
            'rainfall_sum_7d': last_7d.sum(),
            'rainfall_sum_15d': last_15d.sum(),
            'rainfall_sum_30d': last_30d.sum(),
            'rainfall_lag_1d': recent_data.tail(1)['rainfall_mm'].values[0],
            'rainfall_lag_3d': recent_data.tail(3)['rainfall_mm'].values[0] if len(recent_data) >= 3 else 0,
            'rainfall_lag_7d': recent_data.tail(7)['rainfall_mm'].values[0] if len(recent_data) >= 7 else 0,
            'rainfall_lag_14d': recent_data.tail(14)['rainfall_mm'].values[0] if len(recent_data) >= 14 else 0,
        }
        
        # Predict
        X_pred = pd.DataFrame([features])[self.feature_columns]
        X_pred_scaled = self.scaler.transform(X_pred)
        
        rain_pred = self.rain_model.predict(X_pred_scaled)[0]
        rain_prob = self._positive_class_prob(self.rain_model, X_pred_scaled)

        flood_pred = self.flood_model.predict(X_pred_scaled)[0]
        flood_prob = self._positive_class_prob(self.flood_model, X_pred_scaled)
        
        return {
            'state': state,
            'date': str(date),
            'rain_prediction': 'Rain Expected' if rain_pred == 1 else 'No Rain',
            'rain_probability': rain_prob * 100,
            'flood_risk': 'High Risk' if flood_pred == 1 else 'Low Risk',
            'flood_probability': flood_prob * 100,
            'recent_7d_rainfall': last_7d.sum(),
            'recent_30d_rainfall': last_30d.sum(),
            'avg_temperature': recent_data.tail(7)['temperature'].mean(),
            'avg_humidity': recent_data.tail(7)['humidity'].mean()
        }
    
    def save_models(self, path=None):
        """Save models"""
        if path is None:
            path = MODEL_DIR
        
        path = Path(path)
        
        joblib.dump(self.rain_model, path / 'rain_model.pkl')
        joblib.dump(self.flood_model, path / 'flood_model.pkl')
        joblib.dump(self.scaler, path / 'scaler.pkl')
        joblib.dump(self.state_encoder, path / 'state_encoder.pkl')
        joblib.dump(self.season_encoder, path / 'season_encoder.pkl')
        joblib.dump(self.feature_columns, path / 'feature_columns.pkl')
        
        print(f"\n💾 Models saved to: {path}")
    
    def load_models(self, path=None):
        """Load models"""
        if path is None:
            path = MODEL_DIR
        
        path = Path(path)
        
        self.rain_model = joblib.load(path / 'rain_model.pkl')
        self.flood_model = joblib.load(path / 'flood_model.pkl')
        self.scaler = joblib.load(path / 'scaler.pkl')
        self.state_encoder = joblib.load(path / 'state_encoder.pkl')
        self.season_encoder = joblib.load(path / 'season_encoder.pkl')
        self.feature_columns = joblib.load(path / 'feature_columns.pkl')
        
        print(f"✅ Models loaded from: {path}")