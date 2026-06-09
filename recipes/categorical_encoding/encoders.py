import pandas as pd
import numpy as np

def one_hot_encode(df: pd.DataFrame, columns: list, drop_first: bool = True) -> pd.DataFrame:
    """
    Applies one-hot encoding to specified categorical columns.
    Uses drop_first=True to avoid the multi-collinearity (dummy variable trap).
    """
    return pd.get_dummies(df, columns=columns, drop_first=drop_first, dtype=int)

def frequency_encode(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Applies frequency encoding (value count ratio) to categorical columns.
    Useful for high-cardinality features where one-hot encoding would blow up the dimensions.
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        freq = df_clean[col].value_counts(normalize=True)
        df_clean[f"{col}_freq"] = df_clean[col].map(freq)
    return df_clean

def target_encode_with_smoothing(
    df: pd.DataFrame, 
    col: str, 
    target_col: str, 
    m_smoothing: float = 10.0
) -> pd.DataFrame:
    """
    Applies target encoding to a categorical column using smoothing.
    
    Formula: S = (n * mean_group + m * mean_global) / (n + m)
    Where:
    - n is the number of samples in the category
    - mean_group is the mean of the target for the category
    - m is the smoothing weight
    - mean_global is the overall mean of the target
    
    This prevents overfitting and handles low-frequency categories gracefully.
    """
    df_clean = df.copy()
    if col not in df_clean.columns or target_col not in df_clean.columns:
        return df_clean
        
    global_mean = df_clean[target_col].mean()
    
    # Calculate statistics per category group
    stats = df_clean.groupby(col)[target_col].agg(['count', 'mean'])
    counts = stats['count']
    means = stats['mean']
    
    # Apply smoothing formula
    smooth = (counts * means + m_smoothing * global_mean) / (counts + m_smoothing)
    
    # Map the smoothed values back to the dataframe
    df_clean[f"{col}_target_encoded"] = df_clean[col].map(smooth).fillna(global_mean)
    return df_clean
