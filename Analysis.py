import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Import Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

#  1. SETUP & DATA LOADING
print("Loading data...")
index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = ['s_{}'.format(i) for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# Load Data
df = pd.read_csv('train_FD001.txt', sep='\s+', header=None, names=col_names)

#  2. DATA PREPROCESSING
print("Feature Engineering...")


# Calculate RUL (Remaining Useful Life)
def add_rul(df):
    # Get the last cycle for each unit
    max_cycle = df.groupby('unit_nr')['time_cycles'].max().reset_index()
    max_cycle.columns = ['unit_nr', 'max_life']
    df = pd.merge(df, max_cycle, on='unit_nr', how='left')
    df['RUL'] = df['max_life'] - df['time_cycles']
    df.drop(columns=['max_life'], inplace=True)
    return df


df = add_rul(df)

# Define Features (X) and Target (y)
features = sensor_names
X = df[features]
y = df['RUL']

# 3. TRAIN-VALIDATION SPLIT (The "Professional" Way)


print("Splitting data by Engine Unit...")
units = df['unit_nr'].unique()
train_units = units[:80]  # First 80 engines
val_units = units[80:]  # Last 20 engines

# Create the masks
train_mask = df['unit_nr'].isin(train_units)
val_mask = df['unit_nr'].isin(val_units)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]

print(f"Training on {len(train_units)} engines. Validating on {len(val_units)} engines.")

# 4. MODEL BENCHMARKING

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
best_model = None
best_rmse = float('inf')

print("\n--- Model Training & Evaluation ---")

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)


    y_pred = model.predict(X_val)


    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)

    results[name] = rmse
    print(f"  -> {name} RMSE: {rmse:.2f} | R2 Score: {r2:.4f}")

    # Check if this is the best model so far
    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_model_name = name

print("\n--- RESULTS ---")
sorted_results = sorted(results.items(), key=lambda x: x[1])
for rank, (name, score) in enumerate(sorted_results, 1):
    print(f"{rank}. {name}: RMSE = {score:.2f}")

# --- 5. SAVE THE WINNER ---
print(f"\n The best model is: {best_model_name}")
joblib.dump(best_model, 'rul_model.pkl')
print(f"Saved {best_model_name} to 'rul_model.pkl'")