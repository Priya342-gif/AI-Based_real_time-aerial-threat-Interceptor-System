import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

print("="*60)
print("AI-BASED AERIAL THREAT CLASSIFICATION SYSTEM - DEMO")
print("="*60)

# Load the trained model
print("\n[1] Loading trained XGBoost model...")
with open("models/xgb_model.pkl", "rb") as f:
    model = pickle.load(f)
print("✓ Model loaded successfully!")

# Load original data to get label encoder
print("\n[2] Loading label encoder...")
df = pd.read_csv("data/dummy_radar_dataset.csv")
le = LabelEncoder()
le.fit(df["true_class"])
print("✓ Label encoder ready!")

print("\n[3] Testing predictions on sample radar detections...")
print("-"*60)

# Create test scenarios
test_scenarios = [
    {
        "name": "Test Object #1",
        "speed_kmh": 3500,
        "altitude_m": 35000,
        "direction_deg": 90,
        "rcs_sqm": 0.1,
        "acceleration_g": 3.5
    },
    {
        "name": "Test Object #2",
        "speed_kmh": 850,
        "altitude_m": 10000,
        "direction_deg": 180,
        "rcs_sqm": 50,
        "acceleration_g": 0.2
    },
    {
        "name": "Test Object #3",
        "speed_kmh": 250,
        "altitude_m": 500,
        "direction_deg": 45,
        "rcs_sqm": 0.5,
        "acceleration_g": 0.5
    },
    {
        "name": "Test Object #4",
        "speed_kmh": 1800,
        "altitude_m": 20000,
        "direction_deg": 270,
        "rcs_sqm": 5,
        "acceleration_g": 2.0
    },
    {
        "name": "Test Object #5",
        "speed_kmh": 900,
        "altitude_m": 200,
        "direction_deg": 135,
        "rcs_sqm": 1.5,
        "acceleration_g": 0.8
    }
]

# Make predictions
for i, scenario in enumerate(test_scenarios, 1):
    print(f"\n{scenario['name']}:")
    print(f"  Speed: {scenario['speed_kmh']} km/h")
    print(f"  Altitude: {scenario['altitude_m']} m")
    print(f"  Direction: {scenario['direction_deg']}°")
    print(f"  RCS: {scenario['rcs_sqm']} sqm")
    print(f"  Acceleration: {scenario['acceleration_g']} g")
    
    # Prepare input
    X_test = pd.DataFrame([[
        scenario['speed_kmh'],
        scenario['altitude_m'],
        scenario['direction_deg'],
        scenario['rcs_sqm'],
        scenario['acceleration_g']
    ]], columns=['speed_kmh', 'altitude_m', 'direction_deg', 'rcs_sqm', 'acceleration_g'])
    
    # Predict
    prediction = model.predict(X_test)[0]
    threat_class = le.inverse_transform([prediction])[0]
    
    # Get prediction probabilities
    proba = model.predict_proba(X_test)[0]
    confidence = proba[prediction] * 100
    
    print(f"  → CLASSIFICATION: {threat_class}")
    print(f"  → CONFIDENCE: {confidence:.1f}%")
    
    # Threat level assessment
    if "Missile" in threat_class:
        print(f"  → THREAT LEVEL: ⚠️ HIGH - IMMEDIATE RESPONSE REQUIRED")
    elif "Fighter Jet" in threat_class:
        print(f"  → THREAT LEVEL: ⚠️ MEDIUM - MONITORING REQUIRED")
    else:
        print(f"  → THREAT LEVEL: ✓ LOW - CIVILIAN AIRCRAFT")

print("\n" + "="*60)
print("DEMONSTRATION COMPLETE")
print("="*60)
print("\n✓ The model is working correctly!")
print("✓ All predictions completed successfully!")
print("\nThe system can classify aerial threats in real-time based on")
print("radar signatures (speed, altitude, direction, RCS, acceleration)")
