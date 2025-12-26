import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data, explore_data
from src.preprocess import preprocess_data, save_processed_data
from src.train import train_model
from src.evaluate import evaluate_model, feature_importance
from src.predict import load_artifacts, predict_single_patient
import pandas as pd

def main():
    """
    Main pipeline for training and evaluating the disease prediction model.
    """
    print("=" * 60)
    print("DISEASE PREDICTION MODEL PIPELINE")
    print("=" * 60)
    
    # Step 1: Load data
    print("\n1. Loading data...")
    df = load_data()
    explore_data(df)
    
    # Step 2: Preprocess data
    print("\n2. Preprocessing data...")
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess_data(df)
    save_processed_data(X_train, X_test, y_train, y_test)
    
    # Step 3: Train model
    print("\n3. Training model...")
    model = train_model(X_train, y_train)
    
    # Step 4: Evaluate model
    print("\n4. Evaluating model...")
    metrics = evaluate_model(model, X_test, y_test)
    
    # Step 5: Feature importance
    print("\n5. Analyzing feature importance...")
    feature_importance(model, X_train.columns.tolist())
    
    # Step 6: Example prediction
    print("\n6. Example prediction...")
    model, scaler, encoder = load_artifacts()
    
    if model and scaler and encoder:
        # Example patient
        example_patient = {
            'Patient_ID': 100,
            'Age': 55,
            'Gender': 'Male',
            'Condition': 'Heart Disease',
            'Cost': 15000,
            'Length_of_Stay': 6
        }
        
        result = predict_single_patient(example_patient, model, scaler, encoder)
        print(f"\nExample Patient Prediction:")
        print(f"Patient Info: {example_patient}")
        print(f"Prediction: {result['prediction']}")
        if result['probability']:
            print(f"Probability: {result['probability']:.3f}")
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()