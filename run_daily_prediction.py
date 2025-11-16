'''
# run_daily_prediction.py
Loads Data: Reads the entire spx_exogenous_features_merged.csv file (which now includes today's new data).

Binarizes Data: This is the most important step. You will copy/paste your binarization functions (e.g., binarize_pct_change_zero, binarize_median) from your thesis script.

It applies these functions to the full dataset to calculate medians or percent changes correctly.

It then isolates the very last row (today's binarized data).

Loads Model: It loads your pre-trained quantum_model_spx_exogenous.joblib. (You must also copy the QuantumModel class and the @qml.qnode circuit definition into this script so Python knows how to load the model).

Runs Prediction: It runs quantum_model.predict_proba() on that single binarized row.

Runs Q-SHAP+: It runs the lightweight Q-SHAP+ loop (from your Step 9) only for that single row to get the 5 feature importance values.

Saves Result: It saves the prediction and the 5 Q-SHAP+ values to a new, simple file (e.g., daily_prediction_log.csv).

'''

import os
import numpy as np
import pandas as pd
import joblib
import warnings
import pennylane as qml
from pennylane import numpy as pnp # Use Pennylane's numpy

warnings.filterwarnings('ignore')

print("Starting daily prediction run...")

# === 1. DEFINE PATHS AND CONFIG (Copied from your script) ===
PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULT_DIR = os.path.join(PROJECT_DIR, "results")
MODEL_PATH = os.path.join(PROJECT_DIR, "models")

ACTIVE_DATASET = "spx_exogenous"
MASTER_FILE = os.path.join(DATA_DIR, "spx_exogenous_features_merged.csv")
PREDICTION_LOG_FILE = os.path.join(RESULT_DIR, "daily_tracker_log.csv")

QUANTUM_MODEL_FILE = os.path.join(MODEL_PATH, f"quantum_model_{ACTIVE_DATASET}.joblib")
FEATURES = ["Gold_Close", "DXY", "Sunspot", "Kp", "Quake_Count"]

# Config for binarization (Must match your main script!)
BINARIZATION_CONFIG = {
    0: ("pct_change_zero", {}), # Gold_Close
    1: ("pct_change_zero", {}), # DXY
    2: ("median", {}),          # Sunspot
    3: ("threshold", {"threshold": 3, "operator": ">="}), # Kp
    4: ("threshold", {"threshold": 30, "operator": ">="}),# Quake_Count
}

# === 2. COPY HELPER FUNCTIONS (Copied from your script) ===

# --- Binarization Functions ---
def binarize_median(series):
    return (series >= series.median()).astype(int)

def binarize_threshold(series, threshold, operator=">="):
    if operator == ">=": return (series >= threshold).astype(int)
    # ... (add other operators if you use them) ...
    return (series >= threshold).astype(int)

def binarize_pct_change_zero(series):
    pct_change = series.pct_change()
    return (pct_change >= 0).astype(int)

# --- Quantum Model Class and Circuit (Copied from your script) ---
class QuantumModel:
    def __init__(self, weights, quantum_circuit=None):
        self.weights = weights
        self.quantum_circuit = quantum_circuit
    def predict_proba(self, X):
        if self.quantum_circuit is None:
            raise RuntimeError("Quantum circuit not attached.")
        probs = []
        for xi in X: # Simplified for single row or list of rows
            expval = self.quantum_circuit(xi, self.weights)
            p1 = (1 - expval) / 2
            probs.append([1 - p1, p1])
        return pnp.array(probs)
    def __getstate__(self):
        state = self.__dict__.copy()
        state['quantum_circuit'] = None
        return state
    def __setstate__(self, state):
        self.__dict__.update(state)

n_qubits = len(FEATURES) + 1
dev = qml.device("lightning.qubit", wires=n_qubits, shots=None)

@qml.qnode(dev)
def quantum_circuit(x, weights):
    for i in range(len(FEATURES)):
        qml.RY(pnp.pi / 2 * x[i], wires=i)
    for i in range(len(FEATURES)):
        qml.CRY(weights[i], wires=[i, n_qubits - 1])
    return qml.expval(qml.PauliZ(n_qubits - 1))

# === 3. MAIN PREDICTION LOGIC ===
def run_prediction():
    # --- Load Data ---
    print(f"Loading data from {MASTER_FILE}...")
    try:
        df = pd.read_csv(MASTER_FILE, index_col="Date")
        if len(df) < 2:
            print("Not enough data to run (need at least 2 rows for pct_change).")
            return
        
        # Get the full data for binarization (needed for median/pct_change)
        full_features_df = df[FEATURES]
        today_date = df.index[-1]
        print(f"Latest data is for: {today_date}")
        
    except Exception as e:
        print(f"ERROR: Could not read {MASTER_FILE}. {e}")
        return

    # --- Binarize Data ---
    print("Binarizing latest data row...")
    binarized_features = {}
    for idx, feature_name in enumerate(FEATURES):
        strategy, params = BINARIZATION_CONFIG[idx]
        
        # Binarization is applied to the WHOLE series
        # Then we take the LAST value
        if strategy == "median":
            bin_series = binarize_median(full_features_df[feature_name])
        elif strategy == "threshold":
            bin_series = binarize_threshold(full_features_df[feature_name], **params)
        elif strategy == "pct_change_zero":
            bin_series = binarize_pct_change_zero(full_features_df[feature_name])
        else:
            print(f"Unknown strategy {strategy}, skipping {feature_name}")
            bin_series = pd.Series([0] * len(full_features_df), index=full_features_df.index)
            
        # Get the binarized value for "today"
        binarized_features[feature_name] = bin_series.iloc[-1]

    # This is the single binarized profile for today
    profile = np.array([binarized_features[f] for f in FEATURES])
    print(f"Binarized Profile: {profile}")

    # --- Load Model ---
    print(f"Loading quantum model from {QUANTUM_MODEL_FILE}...")
    try:
        quantum_model = joblib.load(QUANTUM_MODEL_FILE)
        quantum_model.quantum_circuit = quantum_circuit # Re-attach circuit
    except Exception as e:
        print(f"ERROR: Could not load model. {e}")
        return
        
    # --- Run Q-SHAP+ (Causal, Quantum) for today ---
    print("Running Q-SHAP+ for today's profile...")
    qshap_values = []
    for j in range(len(FEATURES)):
        p_high, p_low = profile.copy(), profile.copy()
        p_high[j], p_low[j] = 1, 0
        
        # Note: predict_proba expects a list of profiles
        prob_high = quantum_model.predict_proba([p_high])[0, 1]
        prob_low = quantum_model.predict_proba([p_low])[0, 1]
        qshap_values.append(prob_high - prob_low)
        
    qshap_values = np.array(qshap_values)
    
    # --- Get Final Prediction ---
    prediction_proba = quantum_model.predict_proba([profile])[0, 1]
    prediction_label = 1 if prediction_proba > 0.5 else 0
    
    print(f"Prediction (Prob): {prediction_proba:.4f}")
    print(f"Prediction (Label): {prediction_label}")
    print(f"Q-SHAP+ Importances: {qshap_values}")

    # --- Save to Log File ---
    log_entry = {
        "Date": [today_date],
        "Prediction_Prob": [prediction_proba],
        "Prediction_Label": [prediction_label]
    }
    for i, feature in enumerate(FEATURES):
        log_entry[f"QSHAP_{feature}"] = [qshap_values[i]]

    log_df = pd.DataFrame(log_entry)

    try:
        # Check if log file exists
        if os.path.exists(PREDICTION_LOG_FILE):
            log_df.to_csv(PREDICTION_LOG_FILE, mode='a', header=False, index=False)
            print(f"Appended prediction to {PREDICTION_LOG_FILE}")
        else:
            log_df.to_csv(PREDICTION_LOG_FILE, index=False)
            print(f"Created new log file at {PREDICTION_LOG_FILE}")
            
    except Exception as e:
        print(f"ERROR: Could not write to log file. {e}")

if __name__ == "__main__":
    run_prediction()