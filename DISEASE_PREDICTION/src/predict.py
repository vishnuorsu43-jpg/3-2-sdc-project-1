import pandas as pd
import numpy as np
import joblib
from .config import *

def load_artifacts():
    """
    Load trained model and preprocessing artifacts.
    
    Returns:
        tuple: (model, scaler, encoder)
    """
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        print("Model and preprocessing artifacts loaded successfully.")
        return model, scaler, encoder
    except FileNotFoundError as e:
        print(f"Error loading artifacts: {e}")
        print("Please train the model first using train.py")
        return None, None, None

def preprocess_new_data(df, scaler, encoder):
    """
    Preprocess new data using saved scaler and encoder.
    
    Args:
        df (pandas.DataFrame): New data
        scaler: Fitted scaler
        encoder: Fitted encoder
    
    Returns:
        pandas.DataFrame: Preprocessed data
    """
    df = df.copy()
    
    # Encode categorical variables
    if ENCODING_METHOD == 'onehot':
        encoded_features = encoder.transform(df[CATEGORICAL_FEATURES])
        encoded_df = pd.DataFrame(
            encoded_features,
            columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        )
        df = pd.concat([df.drop(CATEGORICAL_FEATURES, axis=1), encoded_df], axis=1)
    else:
        for col in CATEGORICAL_FEATURES:
            # Handle unseen categories
            df[col] = df[col].apply(lambda x: x if x in encoder.classes_ else 'Unknown')
            encoder.classes_ = np.append(encoder.classes_, 'Unknown')
            df[col] = encoder.transform(df[col])
    
    # Scale numerical features
    df[NUMERICAL_FEATURES] = scaler.transform(df[NUMERICAL_FEATURES])
    
    return df

def predict_single_patient(patient_data, model, scaler, encoder):
    """
    Make prediction for a single patient.
    
    Args:
        patient_data (dict): Patient information
        model: Trained model
        scaler: Fitted scaler
        encoder: Fitted encoder
    
    Returns:
        tuple: (prediction, probability)
    """
    # Convert to DataFrame
    df = pd.DataFrame([patient_data])
    
    # Preprocess
    processed_df = preprocess_new_data(df, scaler, encoder)
    
    # Predict
    prediction = model.predict(processed_df)[0]
    probability = model.predict_proba(processed_df)[0][1] if hasattr(model, 'predict_proba') else None
    
    result = {
        'prediction': 'Readmission (Yes)' if prediction == 1 else 'No Readmission (No)',
        'probability': probability,
        'prediction_numeric': prediction
    }
    
    return result

def predict_batch(file_path, model, scaler, encoder):
    """
    Make predictions for a batch of patients from a CSV file.
    
    Args:
        file_path (str): Path to CSV file
        model: Trained model
        scaler: Fitted scaler
        encoder: Fitted encoder
    
    Returns:
        pandas.DataFrame: Predictions with probabilities
    """
    # Load data
    df = pd.read_csv(file_path)
    
    # Preprocess
    processed_df = preprocess_new_data(df, scaler, encoder)
    
    # Predict
    predictions = model.predict(processed_df)
    probabilities = model.predict_proba(processed_df)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Create results dataframe
    results = df.copy()
    results['Prediction'] = ['Yes' if p == 1 else 'No' for p in predictions]
    if probabilities is not None:
        results['Probability'] = probabilities
    
    return results