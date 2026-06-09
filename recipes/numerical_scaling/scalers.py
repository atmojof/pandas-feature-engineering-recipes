import pandas as pd
import numpy as np

def standard_scaler(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Standardizes numerical columns to have mean=0 and std=1 (Z-score).
    Implemented in pure Pandas/NumPy to demonstrate deep library mechanics.
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        mean = df_clean[col].mean()
        std = df_clean[col].std()
        # Prevent division by zero
        if std == 0:
            df_clean[f"{col}_standardized"] = 0.0
        else:
            df_clean[f"{col}_standardized"] = (df_clean[col] - mean) / std
    return df_clean

def min_max_scaler(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Scales numerical columns to a fixed range [0, 1].
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        col_min = df_clean[col].min()
        col_max = df_clean[col].max()
        # Prevent division by zero
        if col_max - col_min == 0:
            df_clean[f"{col}_minmax"] = 0.0
        else:
            df_clean[f"{col}_minmax"] = (df_clean[col] - col_min) / (col_max - col_min)
    return df_clean

def log_transform(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Applies log(x + 1) transformation to handle highly right-skewed features.
    Adding 1 (log1p) prevents negative infinity issues for 0 values.
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        df_clean[f"{col}_log"] = np.log1p(df_clean[col])
    return df_clean

def clip_outliers_iqr(df: pd.DataFrame, columns: list, threshold: float = 1.5) -> pd.DataFrame:
    """
    Detects outliers using Interquartile Range (IQR) and clips (caps) them to upper and lower bounds.
    This is highly preferred over deleting rows as it preserves dataset volume.
    """
    df_clean = df.copy()
    for col in columns:
        if col not in df_clean.columns:
            continue
        q25 = df_clean[col].quantile(0.25)
        q75 = df_clean[col].quantile(0.75)
        iqr = q75 - q25
        lower_bound = q25 - (threshold * iqr)
        upper_bound = q75 + (threshold * iqr)
        
        # Clip/Cap values outside the bounds
        df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
    return df_clean
