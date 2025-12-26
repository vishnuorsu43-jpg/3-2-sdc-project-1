import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
import joblib
from .config import *

def preprocess_data(df):
    """
    Preprocess the dataset: encode categorical variables and scale numerical features.
    
    Args:
        df (pandas.DataFrame): Raw dataframe
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, preprocessor)
    """
    # Make a copy to avoid modifying original data
    df = df.copy()
    
    # Convert target to binary
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({'Yes': 1, 'No': 0})
    
    # Separate features and target
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    
    # Handle categorical variables
    if ENCODING_METHOD == 'onehot':
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = encoder.fit_transform(X[CATEGORICAL_FEATURES])
        encoded_df = pd.DataFrame(
            encoded_features,
            columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        )
        X = pd.concat([X.drop(CATEGORICAL_FEATURES, axis=1), encoded_df], axis=1)
    else:  # label encoding
        encoder = LabelEncoder()
        for col in CATEGORICAL_FEATURES:
            X[col] = encoder.fit_transform(X[col])
    
    # Scale numerical features
    if SCALING_METHOD == 'standard':
        scaler = StandardScaler()
    else:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    
    X[NUMERICAL_FEATURES] = scaler.fit_transform(X[NUMERICAL_FEATURES])
    
    # Save preprocessor objects
    joblib.dump(encoder, ENCODER_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print("Preprocessing completed:")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Target distribution (train): {np.bincount(y_train)}")
    print(f"Target distribution (test): {np.bincount(y_test)}")
    
    return X_train, X_test, y_train, y_test, encoder, scaler

def save_processed_data(X_train, X_test, y_train, y_test):
    """
    Save processed data to CSV files.
    
    Args:
        X_train, X_test, y_train, y_test: Processed data splits
    """
    # Save processed data
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)
    
    print(f"Processed data saved to {PROCESSED_DATA_DIR}")