import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("PREDICTIVE MAINTENANCE - AVIATION")
print("=" * 60)
print()

def generate_synthetic_engine_data(n_engines=100, max_cycles=300):
    np.random.seed(42)
    data = []
    
    for engine_id in range(1, n_engines + 1):
        cycles = np.random.randint(50, max_cycles)
        
        initial_temp = 600 + np.random.randint(-50, 50)
        initial_pressure = 100 + np.random.randint(-10, 10)
        initial_vibration = 0.1 + np.random.uniform(0, 0.2)
        
        for cycle in range(1, cycles + 1):
            noise_temp = np.random.normal(0, 2)
            noise_pressure = np.random.normal(0, 1.5)
            noise_vibration = np.random.normal(0, 0.02)
            
            temp = initial_temp + (cycle * 0.3) + noise_temp
            pressure = initial_pressure - (cycle * 0.15) + noise_pressure
            vibration = initial_vibration + (cycle * 0.002) + noise_vibration
            
            if np.random.random() < 0.02:
                temp += np.random.uniform(30, 80)
            
            rul = cycles - cycle
            
            data.append({
                'engine_id': engine_id,
                'cycle': cycle,
                'temperature': temp,
                'pressure': pressure,
                'vibration': vibration,
                'rul': rul
            })
    
    df = pd.DataFrame(data)
    print(f"Generated data for {n_engines} engines")
    print(f"Total records: {len(df)}")
    return df

df = generate_synthetic_engine_data()

print("\n[1] Dataset Overview:")
print("-" * 40)
print(df.head())
print("\nDataset Info:")
print(df.info())

print("\n[2] Statistical Summary:")
print(df[['temperature', 'pressure', 'vibration', 'rul']].describe())

print("\n[3] Feature Engineering:")
df['temp_pressure_ratio'] = df['temperature'] / df['pressure']
df['temp_vibration_product'] = df['temperature'] * df['vibration']
df['pressure_change'] = df['pressure'].diff().fillna(0)

features = ['temperature', 'pressure', 'vibration', 
            'temp_pressure_ratio', 'temp_vibration_product', 'pressure_change']
X = df[features]
y = df['rul']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n[4] Training Random Forest Model...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n[5] Model Performance:")
print("-" * 40)
print(f"Mean Absolute Error: {mae:.2f} cycles")
print(f"Root Mean Squared Error: {rmse:.2f} cycles")
print(f"R2 Score: {r2:.4f}")
print(f"Accuracy: {r2 * 100:.2f}%")

print("\n[6] Feature Importance:")
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance)

print("\n[7] Predictions vs Actual:")
sample_indices = np.random.choice(len(y_test), 10, replace=False)
for idx in sample_indices:
    print(f"  Actual: {y_test.iloc[idx]:.0f} cycles, Predicted: {y_pred[idx]:.0f} cycles")

print("\n[8] Maintenance Recommendation System:")

def get_maintenance_recommendation(rul):
    if rul > 150:
        return "OK - Normal operation", "🟢"
    elif rul > 100:
        return "SCHEDULED - Routine check recommended", "🟡"
    elif rul > 50:
        return "MONITOR - Increase inspection frequency", "🟠"
    else:
        return "ACTION REQUIRED - Immediate maintenance needed", "🔴"

sample_engines = df.groupby('engine_id').last().sample(5)
for engine_id, row in sample_engines.iterrows():
    rul = row['rul']
    status, icon = get_maintenance_recommendation(rul)
    print(f"  Engine {engine_id}: RUL={rul:.0f} cycles - {icon} {status}")

print("\n[9] Engine Health Summary:")
df['health_status'] = df['rul'].apply(
    lambda x: 'Healthy' if x > 150 else 'Warning' if x > 80 else 'Critical'
)
health_counts = df.groupby('engine_id')['health_status'].last().value_counts()
for status, count in health_counts.items():
    print(f"  {status}: {count} engines")

print("\n" + "=" * 60)
print("PREDICTIVE MAINTENANCE SYSTEM READY")
print("=" * 60)

plt.figure(figsize=(14, 10))

plt.subplot(2, 3, 1)
plt.hist(df['rul'], bins=30, color='blue', alpha=0.7)
plt.xlabel('Remaining Useful Life (cycles)')
plt.ylabel('Frequency')
plt.title('RUL Distribution')

plt.subplot(2, 3, 2)
plt.scatter(df['temperature'], df['rul'], alpha=0.3)
plt.xlabel('Temperature')
plt.ylabel('RUL')
plt.title('Temperature vs RUL')

plt.subplot(2, 3, 3)
plt.scatter(df['vibration'], df['rul'], alpha=0.3)
plt.xlabel('Vibration')
plt.ylabel('RUL')
plt.title('Vibration vs RUL')

plt.subplot(2, 3, 4)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([0, 300], [0, 300], 'r--')
plt.xlabel('Actual RUL')
plt.ylabel('Predicted RUL')
plt.title('Actual vs Predicted RUL')

plt.subplot(2, 3, 5)
plt.barh(feature_importance['Feature'], feature_importance['Importance'])
plt.xlabel('Importance')
plt.title('Feature Importance')

plt.subplot(2, 3, 6)
engine_rul = df.groupby('engine_id')['rul'].last().value_counts().sort_index()
engine_rul.head(20).plot(kind='bar')
plt.xlabel('Engine ID')
plt.ylabel('Final RUL')
plt.title('Current RUL by Engine')

plt.tight_layout()
plt.show()