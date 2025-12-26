import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File paths
RAW_DATA_PATH = RAW_DATA_DIR / "patients.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "patients_processed.csv"
MODEL_PATH = MODELS_DIR / "disease_predictor.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
ENCODER_PATH = MODELS_DIR / "encoder.pkl"

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_TYPE = "random_forest"  # Options: random_forest, logistic, xgboost

# Feature columns
NUMERICAL_FEATURES = ['Age', 'Cost', 'Length_of_Stay']
CATEGORICAL_FEATURES = ['Gender', 'Condition']
TARGET_COLUMN = 'Readmission'

# Preprocessing
ENCODING_METHOD = 'onehot'  # Options: onehot, label
SCALING_METHOD = 'standard'  # Options: standard, minmax