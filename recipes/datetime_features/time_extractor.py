import pandas as pd
import numpy as np

def parse_and_extract_base(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    """
    Parses a column to datetime and extracts basic features:
    year, month, day, hour, day_of_week, and is_weekend.
    """
    df_clean = df.copy()
    if datetime_col not in df_clean.columns:
        return df_clean
        
    # Ensure it is parsed to datetime
    df_clean[datetime_col] = pd.to_datetime(df_clean[datetime_col])
    
    # Extract baseline time components
    df_clean[f"{datetime_col}_year"] = df_clean[datetime_col].dt.year
    df_clean[f"{datetime_col}_month"] = df_clean[datetime_col].dt.month
    df_clean[f"{datetime_col}_day"] = df_clean[datetime_col].dt.day
    df_clean[f"{datetime_col}_hour"] = df_clean[datetime_col].dt.hour
    df_clean[f"{datetime_col}_dayofweek"] = df_clean[datetime_col].dt.dayofweek
    
    # Weekend flag (Saturday = 5, Sunday = 6)
    df_clean[f"{datetime_col}_is_weekend"] = (df_clean[datetime_col].dt.dayofweek >= 5).astype(int)
    
    return df_clean

def encode_cyclical_time(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    """
    Encodes cyclical time components (like hour, month, day of week) using sine and cosine.
    
    This solves the boundary issue (e.g., hour 23 and hour 0 are close, but numerically 
    furthest apart. Sine/Cosine mapping maps them to a circle).
    
    Parameters:
    - col: column name (must be integer values)
    - max_val: maximum value for the cycle (e.g., 24 for hour, 12 for month, 7 for dayofweek)
    """
    df_clean = df.copy()
    if col not in df_clean.columns:
        return df_clean
        
    df_clean[f"{col}_sin"] = np.sin(2 * np.pi * df_clean[col] / max_val)
    df_clean[f"{col}_cos"] = np.cos(2 * np.pi * df_clean[col] / max_val)
    
    return df_clean
