import pandas as pd
from pathlib import Path
from .config import RAW_DATA_PATH

def load_data(file_path=None):
    """
    Load the dataset from CSV file.
    
    Args:
        file_path (str or Path): Path to the CSV file. If None, uses default from config.
    
    Returns:
        pandas.DataFrame: Loaded dataset
    """
    if file_path is None:
        file_path = RAW_DATA_PATH
    
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully from {file_path}")
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        raise
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise

def explore_data(df):
    """
    Perform basic data exploration.
    
    Args:
        df (pandas.DataFrame): Input dataframe
    
    Returns:
        dict: Dictionary with exploration metrics
    """
    exploration = {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'unique_values': {col: df[col].nunique() for col in df.columns},
        'description': df.describe().to_dict()
    }
    
    print("Data Exploration:")
    print(f"Shape: {exploration['shape']}")
    print("\nMissing values:")
    for col, missing in exploration['missing_values'].items():
        if missing > 0:
            print(f"  {col}: {missing}")
    
    print("\nUnique values:")
    for col, unique in exploration['unique_values'].items():
        print(f"  {col}: {unique}")
    
    return exploration