import pytest
import pandas as pd
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model

def test_data_loading():
    """Test if data loads correctly."""
    df = load_data()
    assert df is not None
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    expected_columns = ['Patient_ID', 'Age', 'Gender', 'Condition', 'Cost', 
                       'Length_of_Stay', 'Readmission']
    for col in expected_columns:
        assert col in df.columns

def test_preprocessing():
    """Test if preprocessing works correctly."""
    df = load_data()
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess_data(df)
    
    assert X_train.shape[0] == y_train.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert len(X_train.columns) == len(X_test.columns)
    assert set(y_train.unique()).issubset({0, 1})

def test_model_training():
    """Test if model can be trained."""
    df = load_data()
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess_data(df)
    model = train_model(X_train, y_train)
    
    assert model is not None
    assert hasattr(model, 'predict')
    assert hasattr(model, 'fit')

def test_model_prediction():
    """Test if model can make predictions."""
    df = load_data()
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess_data(df)
    model = train_model(X_train, y_train)
    
    y_pred = model.predict(X_test)
    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})

def test_evaluation_metrics():
    """Test if evaluation metrics are calculated."""
    df = load_data()
    X_train, X_test, y_train, y_test, encoder, scaler = preprocess_data(df)
    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    
    assert 'accuracy' in metrics
    assert 'precision' in metrics
    assert 'recall' in metrics
    assert 'f1' in metrics
    
    # Metrics should be between 0 and 1
    for metric_name, value in metrics.items():
        if metric_name != 'roc_auc':
            assert 0 <= value <= 1

def test_data_integrity():
    """Test for data integrity and consistency."""
    df = load_data()
    
    # Check for missing values
    assert df.isnull().sum().sum() == 0
    
    # Check data types
    assert df['Age'].dtype in [np.int64, np.float64]
    assert df['Cost'].dtype in [np.int64, np.float64]
    assert df['Length_of_Stay'].dtype in [np.int64, np.float64]
    
    # Check categorical values
    assert set(df['Gender'].unique()).issubset({'Male', 'Female'})
    assert set(df['Readmission'].unique()).issubset({'Yes', 'No'})

if __name__ == "__main__":
    # Run tests
    test_data_loading()
    print("✓ test_data_loading passed")
    
    test_preprocessing()
    print("✓ test_preprocessing passed")
    
    test_model_training()
    print("✓ test_model_training passed")
    
    test_model_prediction()
    print("✓ test_model_prediction passed")
    
    test_evaluation_metrics()
    print("✓ test_evaluation_metrics passed")
    
    test_data_integrity()
    print("✓ test_data_integrity passed")
    
    print("\nAll tests passed! ✅")