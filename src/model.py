import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import tf_keras as keras
from tf_keras.models import Sequential
from tf_keras.layers import Dense, BatchNormalization
from tf_keras.optimizers import Adam

# Resolve paths
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.abspath(os.path.join(base_dir, "..", "data", "ztf_E_features.csv"))

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Run data_loader.py first to generate {data_path}!")

df = pd.read_csv(data_path)

# Normalize column names by replacing hyphens with underscores
df.columns = df.columns.str.replace('-', '_')

# Define target feature columns
feature_cols = ['mag_mean', 'mag_std', 'mag_min', 'mag_max', 'n_detections']

# Extract values safely
X = df[feature_cols].values
print(f"[✓] Successfully loaded data from {data_path}")
print(f"[✓] Extracted features shape: {X.shape}")

# Fit scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("[✓] Fitted StandardScaler on features")

# Build the Lightweight Autoencoder model
model = Sequential([
    Dense(8, activation='relu', input_shape=(5,), name='enc_dense1'),
    BatchNormalization(name='enc_bn'),
    Dense(2, activation='relu', name='bottleneck'),
    Dense(8, activation='relu', name='dec_dense1'),
    Dense(5, activation='linear', name='output_reconstruction')
], name='Lightweight_Autoencoder')

# Compile model
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
print("[✓] Built and compiled Lightweight_Autoencoder model")
model.summary()

# Train model
print("[+] Training autoencoder model...")
history = model.fit(
    X_scaled, X_scaled,
    epochs=100,
    batch_size=8,
    verbose=1
)
print("[✓] Training completed!")

# Ensure output directories exist
data_dir = os.path.dirname(data_path)
os.makedirs(data_dir, exist_ok=True)

# Save paths
model_h5_path = os.path.join(data_dir, "autoencoder_model.h5")
model_keras_path = os.path.join(data_dir, "autoencoder_model.keras")
scaler_path = os.path.join(data_dir, "scaler.pkl")

# Save model and scaler
model.save(model_h5_path)
model.save(model_keras_path)
joblib.dump(scaler, scaler_path)

print(f"[✓] Model saved in H5 format to: {model_h5_path}")
print(f"[✓] Model saved in Keras format to: {model_keras_path}")
print(f"[✓] Scaler saved to: {scaler_path}")